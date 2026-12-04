"""Muon fp32_master: the fix for bf16 Muon weight decay being a no-op.

Without it, Muon on a bf16 model applies `p.mul_(1 - lr*wd)` (0.9998 at lr 0.02, wd 0.01)
and the update directly to the bf16 weights: the decay rounds back to 1.0 for every element,
and late updates fall below the bf16 spacing of the (undecayed, grown) weights.
These tests pin the bug, the fix's fp32-reference trajectory, resume on live parameters,
dtype preservation across save/load, legacy loading, and legacy-path bit-identity.
"""
from __future__ import annotations

import copy

import pytest
import torch

from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training.muon import (
    Muon,
    _batched_newton_schulz,
    _select_ns_dtype,
    build_hybrid_optimizer,
    newton_schulz_orthogonalize,
)

LR, WD = 0.02, 0.01


def _steps(opt, params, grads):
    for g in grads:
        for p, gg in zip(params, g):
            p.grad = gg.to(p.dtype)
        opt.step()
        opt.zero_grad()


def test_the_bug_bf16_muon_weight_decay_is_a_noop():
    torch.manual_seed(0)
    p = (torch.randn(64, 64) * 0.02).bfloat16()
    before = p.clone()
    opt = Muon([p], lr=LR, weight_decay=WD, fp32_master=False)
    _steps(opt, [p], [[torch.zeros(64, 64)] for _ in range(50)])
    assert torch.equal(p, before), "bf16 Muon weight decay now moves weights — reconsider fp32_master"


def test_fp32_master_applies_weight_decay():
    torch.manual_seed(0)
    p = (torch.randn(64, 64) * 0.02).bfloat16()
    opt = Muon([p], lr=LR, weight_decay=WD, fp32_master=True)
    before = p.float().norm().item()
    _steps(opt, [p], [[torch.zeros(64, 64)] for _ in range(500)])
    ratio = p.float().norm().item() / before
    assert ratio == pytest.approx((1 - LR * WD) ** 500, rel=5e-3)
    assert opt.state[p]["master"].dtype == torch.float32
    assert opt.state[p]["momentum_buffer"].dtype == torch.float32


def test_fp32_master_tracks_fp32_reference():
    torch.manual_seed(1)
    init = (torch.randn(48, 96) * 0.02).bfloat16()
    grads = [[(torch.randn(48, 96) * 1e-2).bfloat16().float()] for _ in range(30)]
    ref_p = init.float()  # true fp32 Muon, same (bf16-representable) inputs
    ref = Muon([ref_p], lr=LR, weight_decay=WD)
    _steps(ref, [ref_p], grads)
    p = init.clone()
    opt = Muon([p], lr=LR, weight_decay=WD, fp32_master=True)
    _steps(opt, [p], grads)
    master = opt.state[p]["master"]
    assert (master - ref_p).abs().max().item() < 1e-6
    assert torch.equal(p, master.bfloat16())
    # and the legacy bf16 path is measurably off the reference
    q = init.clone()
    legacy = Muon([q], lr=LR, weight_decay=WD)
    _steps(legacy, [q], grads)
    assert (q.float() - ref_p).abs().max().item() > 100 * (master - ref_p).abs().max().item()


def _tiny() -> KotodamaModel:
    torch.manual_seed(0)
    return KotodamaModel(KotodamaModelConfig(
        hidden_size=64, num_layers=2, num_attention_heads=2, num_kv_heads=1, head_dim=32,
        intermediate_size=128, vocab_size=256, max_position_embeddings=128,
        attn_res=True, attn_res_boundaries=[0, 1], attn_impl="sdpa",
    )).to(torch.bfloat16)


def test_resume_on_real_model_preserves_fp32_and_is_exact():
    model = _tiny()
    muon, adamw = build_hybrid_optimizer(model, muon_fp32_master=True)
    ids = torch.randint(0, 256, (2, 16))
    for _ in range(3):
        model(ids, labels=ids)["loss"].backward()
        muon.step(); adamw.step(); muon.zero_grad(); adamw.zero_grad()
    sd = copy.deepcopy(muon.state_dict())
    muon2, _ = build_hybrid_optimizer(model, muon_fp32_master=True)
    muon2.load_state_dict(sd)  # writes masters into live nn.Parameters (no_grad path)
    for p, s in muon2.state.items():
        assert s["master"].dtype == torch.float32 and s["momentum_buffer"].dtype == torch.float32
        assert torch.equal(s["master"], muon.state[p]["master"])
        assert torch.equal(p, s["master"].to(p.dtype))


def test_legacy_bf16_state_loads_into_fp32_master():
    model = _tiny()
    legacy, _ = build_hybrid_optimizer(model)
    ids = torch.randint(0, 256, (2, 16))
    model(ids, labels=ids)["loss"].backward()
    legacy.step(); legacy.zero_grad()
    fixed, _ = build_hybrid_optimizer(model, muon_fp32_master=True)
    fixed.load_state_dict(copy.deepcopy(legacy.state_dict()))
    for p, s in fixed.state.items():
        assert s["momentum_buffer"].dtype == torch.float32
        assert torch.equal(s["master"], p.detach().float())


def test_layout_mismatch_refused():
    a = Muon([torch.zeros(4, 4, dtype=torch.bfloat16)], fp32_master=True)
    b = Muon([torch.zeros(4, 4), torch.zeros(4, 4)], fp32_master=True)
    with pytest.raises(ValueError):
        a.load_state_dict(b.state_dict())


def test_legacy_path_unchanged_bitwise():
    torch.manual_seed(3)
    init = (torch.randn(32, 64) * 0.02).bfloat16()
    grads = [[torch.randn(32, 64) * 1e-2] for _ in range(10)]
    p1, p2 = init.clone(), init.clone()
    o1 = Muon([p1], lr=LR, weight_decay=WD)
    o2 = Muon([p2], lr=LR, weight_decay=WD, fp32_master=False)
    _steps(o1, [p1], grads); _steps(o2, [p2], grads)
    assert torch.equal(p1, p2)


def test_select_ns_dtype_safety_across_presets_and_devices():
    """polar_express avoids fp16; CPU and MPS safely fall back to fp32."""
    cpu = torch.device("cpu")
    mps = torch.device("mps")
    cuda = torch.device("cuda")

    for preset in (None, "original", "gram_ns", "polar_express"):
        assert _select_ns_dtype(cpu, preset) == torch.float32
        assert _select_ns_dtype(mps, preset) == torch.float32

    # Explicit fp16 on CPU falls back to fp32; explicit bf16 on CPU is honored
    assert _select_ns_dtype(cpu, "original", compute_dtype=torch.float16) == torch.float32
    assert _select_ns_dtype(cpu, "polar_express", compute_dtype=torch.bfloat16) == torch.bfloat16

    # On CUDA: original/gram_ns keep fp16, while polar_express NEVER uses fp16
    assert _select_ns_dtype(cuda, "original") == torch.float16
    assert _select_ns_dtype(cuda, "gram_ns") == torch.float16
    assert _select_ns_dtype(cuda, "polar_express") in (torch.bfloat16, torch.float32)


@pytest.mark.parametrize("preset", ["original", "gram_ns", "polar_express"])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16])
def test_newton_schulz_and_muon_cpu_bf16_stability(preset, input_dtype):
    """Single, batched NS, and Muon.step stay finite and well-conditioned across
    all presets (including polar_express) on CPU/bf16 and ill-conditioned inputs."""
    torch.manual_seed(17)
    # Mix full-rank and near-rank-1 ill-conditioned matrices
    u = torch.randn(48, 1)
    v = torch.randn(1, 64)
    M_ill = (u @ v + 1e-4 * torch.randn(48, 64)).to(input_dtype)
    out = newton_schulz_orthogonalize(M_ill, num_iterations=5, ns_coefficients=preset)
    assert out.dtype == input_dtype
    assert torch.isfinite(out).all()
    svals = torch.linalg.svdvals(out.float())
    assert svals.max().item() < 2.0

    # Explicit bf16 compute_dtype for polar_express never overflows
    if preset == "polar_express":
        out_bf16 = newton_schulz_orthogonalize(
            M_ill, num_iterations=5, ns_coefficients=preset, compute_dtype=torch.bfloat16
        )
        assert out_bf16.dtype == input_dtype
        assert torch.isfinite(out_bf16).all()

    # Batched NS matches single NS
    batch = torch.stack([M_ill, torch.randn(48, 64).to(input_dtype)], dim=0)
    out_b = _batched_newton_schulz(batch, num_iterations=5, ns_coefficients=preset)
    assert out_b.dtype == input_dtype
    assert torch.isfinite(out_b).all()
    torch.testing.assert_close(out_b[0].float(), out.float(), atol=1e-4, rtol=1e-4)

    # Full Muon optimizer step with this preset
    p = (torch.randn(32, 48) * 0.02).to(input_dtype)
    opt = Muon([p], lr=LR, weight_decay=WD, ns_coefficients=preset, fp32_master=(input_dtype == torch.bfloat16))
    p.grad = (torch.randn(32, 48) * 1e-2).to(input_dtype)
    opt.step()
    assert torch.isfinite(p.float()).all()

    # If MPS is available, verify MPS path stays finite too
    if torch.backends.mps.is_available():
        M_mps = M_ill.to("mps")
        out_mps = newton_schulz_orthogonalize(M_mps, num_iterations=5, ns_coefficients=preset)
        assert out_mps.device.type == "mps"
        assert torch.isfinite(out_mps.cpu()).all()
