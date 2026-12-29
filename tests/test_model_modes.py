"""The model's non-default modes on CPU: SDPA attention, the PyTorch loss, KV continuation, config refusals.

Gates: a packed batch (cu_seqlens) on the SDPA path keeps every document to itself, whether or not flash-attn is
importable, while a CUDA layer with a varlen kernel still gets the packed call and no dense mask. The PyTorch loss
(use_liger=False) takes its z-loss in fp32 over the positions that cross-entropy scores (labels != -100), so an
ignored position gets no gradient. AttnRes boundaries must start at layer 0 (every preset's do)."""

from __future__ import annotations

import pytest
import torch

import kotodama.model.llama as L
from kotodama import presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

TINY = dict(hidden_size=64, num_layers=4, num_attention_heads=4, num_kv_heads=2, head_dim=16, intermediate_size=128,
            vocab_size=256, attn_impl="sdpa", use_liger=False)
ATTN_RES = dict(attn_res=True, attn_res_boundaries=[0, 2])


def _model(seed: int = 0, **kw) -> KotodamaModel:
    """A tiny model whose routing queries are non-zero, so AttnRes routing is not uniform."""
    torch.manual_seed(seed)
    m = KotodamaModel(KotodamaModelConfig(**{**TINY, **kw}))
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("res_query"):
                p.normal_(0, 0.5)
    return m.eval()


def _ids(*shape: int) -> torch.Tensor:
    return torch.randint(0, 256, shape, generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("fa2_importable", [False, True])
@pytest.mark.parametrize("impl", ["sdpa", "auto"])
@pytest.mark.parametrize("attn_res", [False, True])
def test_packed_documents_do_not_attend_across_boundaries(monkeypatch, attn_res: bool, impl: str,
                                                          fa2_importable: bool) -> None:
    monkeypatch.setattr(L, "_FA2_VARLEN_AVAILABLE", fa2_importable)
    m = _model(**(ATTN_RES if attn_res else {}), attn_impl=impl)
    la, lb = 7, 9
    a, b = _ids(1, la), _ids(1, la + lb)[:, la:]
    packed = torch.cat([a, b], 1)
    cu = torch.tensor([0, la, la + lb], dtype=torch.int32)
    pos = torch.cat([torch.arange(la), torch.arange(lb)])[None]
    with torch.no_grad():
        alone = m(b, position_ids=torch.arange(lb)[None])["logits"][0]
        out = m(packed, cu_seqlens=cu, max_seqlen=lb, position_ids=pos)["logits"][0, la:]
    torch.testing.assert_close(out, alone, rtol=0, atol=1e-5)


def test_varlen_kernel_choice_and_packed_mask(monkeypatch) -> None:
    """A CUDA fa4 layer (op loaded) or fa2/auto/flex layer (FA2 importable) runs the packed call on its varlen kernel,
    so the model builds no dense mask; an SDPA layer, or any layer on CPU, reads the mask."""
    monkeypatch.setattr(L, "_FA2_VARLEN_AVAILABLE", True)
    monkeypatch.setattr(L, "_fa4_varlen_op", object())
    m = _model()
    attn = m.layers[0].attn
    for impl, cuda_kernel in (("fa4", "fa4"), ("fa2", "fa2"), ("auto", "fa2"), ("flex", "fa2"), ("sdpa", None)):
        for layer in m.layers:
            layer.attn._attn_impl = impl
        assert attn.varlen_kernel(is_cuda=True) == cuda_kernel, impl
        assert attn.varlen_kernel(is_cuda=False) is None, impl
        assert m._sdpa_reads_packed(is_cuda=True) is (cuda_kernel is None), impl
        assert m._sdpa_reads_packed(is_cuda=False) is True, impl
    monkeypatch.setattr(L, "_fa4_varlen_op", None)
    for layer in m.layers:
        layer.attn._attn_impl = "fa4"
    assert attn.varlen_kernel(is_cuda=True) is None
    m.layers[1].attn._attn_impl = "sdpa"   # one SDPA layer is enough for the model to build the mask
    monkeypatch.setattr(L, "_fa4_varlen_op", object())
    assert m._sdpa_reads_packed(is_cuda=True) is True


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pytorch_z_loss_skips_ignored_labels_in_fp32(dtype: torch.dtype) -> None:
    m = _model(z_loss_weight=1e-2).to(dtype).train()
    ids = _ids(2, 12)
    labels = ids.clone()
    labels[0, :7] = -100   # e.g. a prompt: positions 0..5 of row 0 predict ignored labels
    out = m(ids, labels=labels)
    logits = out["logits"]
    logits.retain_grad()
    shift = logits[:, :-1].float()
    valid = labels[:, 1:] != -100
    want = 1e-2 * torch.logsumexp(shift, dim=-1)[valid].square().mean()
    assert out["z_loss"].dtype == torch.float32
    torch.testing.assert_close(out["z_loss"], want, rtol=1e-6, atol=0)
    out["loss"].backward()
    assert torch.count_nonzero(logits.grad[0, :6]) == 0   # ignored positions: no CE and no z-loss gradient
    assert torch.count_nonzero(logits.grad[0, 6:-1]) > 0


@pytest.mark.parametrize("bounds", [[2], [1, 3], []])
def test_boundaries_must_start_at_layer_0(bounds: list[int]) -> None:
    with pytest.raises(ValueError, match="must start at layer 0"):
        KotodamaModelConfig(**TINY, attn_res=True, attn_res_boundaries=bounds)


def test_valid_boundaries_and_every_preset_construct() -> None:
    KotodamaModelConfig(**TINY, attn_res=True, attn_res_boundaries=[2, 0])   # unordered, starts at 0
    KotodamaModelConfig(**TINY, attn_res=False, attn_res_boundaries=[2])     # no AttnRes: the list is unused
    for name in presets.DEFAULT_BOUNDARIES:
        KotodamaModelConfig(**presets.model_config(name))
    for name in presets.BOUNDARIES:
        assert min(presets.parse_boundaries(name)) == 0
