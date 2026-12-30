"""Init schemes: determinism, shapes, norms, intended structure; 'standard' is a no-op."""

from __future__ import annotations

import math

import pytest
import torch

from kotodama.model.init_schemes import SCHEMES, apply_init_scheme, depth_gain
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.presets import SHAPES


def _model(seed: int = 0) -> KotodamaModel:
    torch.manual_seed(seed)
    cfg = KotodamaModelConfig(**SHAPES["smoke"])
    return KotodamaModel(cfg)


def _state(m: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def test_standard_is_noop():
    m = _model(); before = _state(m)
    apply_init_scheme(m, "standard")
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        apply_init_scheme(_model(), "nope")


@pytest.mark.parametrize("scheme", [s for s in SCHEMES if s != "standard"])
def test_deterministic_and_shape_preserving(scheme):
    a, b = _model(3), _model(3)
    torch.manual_seed(11); apply_init_scheme(a, scheme)
    torch.manual_seed(11); apply_init_scheme(b, scheme)
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    ref = _model(3).state_dict()
    assert all(sa[k].shape == ref[k].shape and sa[k].dtype == ref[k].dtype for k in sa)
    assert all(torch.isfinite(v).all() for v in sa.values())


@pytest.mark.parametrize("scheme", ["mimetic", "orthogonal"])
def test_frobenius_norm_matches_standard(scheme):
    m = _model(); torch.manual_seed(5); apply_init_scheme(m, scheme)
    L = len(m.layers)
    for layer in m.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w = getattr(layer.attn, name).weight
            scale = 1 / math.sqrt(2 * L) if name == "o_proj" else 1.0
            assert w.norm().item() == pytest.approx(0.02 * scale * math.sqrt(w.numel()), rel=1e-3)


def test_orthogonal_rows_are_orthogonal():
    m = _model(); torch.manual_seed(1); apply_init_scheme(m, "orthogonal")
    w = m.layers[0].attn.q_proj.weight.float()            # (nh*hd) x d
    g = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
    g = g / g.diag().mean()
    assert torch.allclose(g, torch.eye(g.shape[0]), atol=1e-3)


def test_mimetic_qk_has_identity_component():
    m = _model(); torch.manual_seed(2); apply_init_scheme(m, "mimetic")
    at = m.layers[0].attn
    hd, d = at.head_dim, at.q_proj.in_features
    wq = at.q_proj.weight.float()[:hd]; wk = at.k_proj.weight.float()[:hd]
    p = wq.T @ wk                                        # d x d: x·(W_Qᵀ W_K)·x
    diag_mean = p.diag().mean().item(); off_rms = (p - torch.diag(p.diag())).pow(2).mean().sqrt().item()
    assert diag_mean > 0 and diag_mean > 3 * off_rms     # identity-dominated (attend to matching content)
    # standard init has no such structure
    s = _model(); ws, ks = s.layers[0].attn.q_proj.weight.float()[:hd], s.layers[0].attn.k_proj.weight.float()[:hd]
    ps = ws.T @ ks
    assert abs(ps.diag().mean().item()) < 3 * (ps - torch.diag(ps.diag())).pow(2).mean().sqrt().item()


def test_mimetic_vo_negative_identity():
    m = _model(); torch.manual_seed(4); apply_init_scheme(m, "mimetic")
    at = m.layers[0].attn
    hd, group = at.head_dim, at.num_heads // at.num_kv_heads
    wv = at.v_proj.weight.float()[:hd]
    wo = sum(at.o_proj.weight.float()[:, j * hd:(j + 1) * hd] for j in range(group))
    p = wo @ wv
    assert p.diag().mean().item() < 0


def test_depth_graded_gains():
    assert depth_gain(0, 28) == 1.0 and depth_gain(27, 28) == 1.0
    assert depth_gain(14, 28) == pytest.approx(1.5)
    assert 1.0 < depth_gain(8, 28) < 1.5 and 1.0 < depth_gain(21, 28) < 1.5
    m = _model(); before = [l.attn.q_norm.weight.clone() for l in m.layers]
    apply_init_scheme(m, "depth_graded")
    L = len(m.layers)
    for i, (l, b) in enumerate(zip(m.layers, before)):
        g = l.attn.q_norm.weight / b
        assert torch.allclose(g, torch.full_like(g, math.sqrt(depth_gain(i, L))), atol=1e-2)


def test_small_attn_out():
    m = _model(); before = m.layers[1].attn.o_proj.weight.clone()
    apply_init_scheme(m, "small_attn_out")
    assert torch.allclose(m.layers[1].attn.o_proj.weight, before * 0.1)


def _looped(start: int, span: int, passes: int = 2) -> KotodamaModel:
    cfg = KotodamaModelConfig(hidden_size=32, num_layers=28, num_attention_heads=4, num_kv_heads=2,
                              head_dim=8, intermediate_size=96, vocab_size=128, max_position_embeddings=64,
                              use_liger=False, attn_impl="sdpa", loop_start=start, loop_len=span, loop_times=passes)
    return KotodamaModel(cfg)


@pytest.mark.parametrize("passes", [2, 3])
def test_small_attn_out_scales_each_shared_weight_once(passes):
    m = _looped(10, 4, passes)
    assert m.layers[10].attn is m.layers[14].attn
    before = [layer.attn.o_proj.weight.clone() for layer in m.layers]
    apply_init_scheme(m, "small_attn_out")
    for layer, weight in zip(m.layers, before, strict=True):
        assert torch.equal(layer.attn.o_proj.weight, weight * .1)


def test_depth_graded_checks_all_shared_targets_before_mutating_any_layer():
    m = _looped(10, 4)
    assert m.layers[10].attn is m.layers[14].attn
    assert depth_gain(10, 28) != depth_gain(14, 28)
    before = _state(m)
    with pytest.raises(ValueError, match="depth_graded.*shared"):
        apply_init_scheme(m, "depth_graded")
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())


def test_depth_graded_allows_shared_plateau_at_single_gain():
    m = _looped(12, 2, 3)
    assert m.layers[12].attn is m.layers[14].attn is m.layers[16].attn
    apply_init_scheme(m, "depth_graded")
    for i, layer in enumerate(m.layers):
        product = layer.attn.q_norm.weight * layer.attn.k_norm.weight
        assert torch.allclose(product, torch.full_like(product, depth_gain(i, 28)))
