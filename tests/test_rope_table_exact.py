"""rope_table_exact: RoPE tables computed in fp64 stay exact in fp32 through the bf16 cast; the default is unchanged."""

from __future__ import annotations

import pytest
import torch

from kotodama import presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig, precompute_rope_frequencies


def _model(**kw) -> KotodamaModel:
    return KotodamaModel(KotodamaModelConfig(**presets.shape("smoke"), attn_impl="sdpa", use_liger=False, **kw))


def test_the_exact_table_survives_the_bf16_cast():
    torch.manual_seed(0)
    m = _model(rope_fp32=True, rope_table_exact=True)
    c = m.config
    ref_cos, ref_sin = precompute_rope_frequencies(c.head_dim, c.max_position_embeddings, c.rope_theta, exact=True)
    m = m.to(torch.bfloat16)
    assert m.rope_cos.dtype == torch.float32
    assert torch.equal(m.rope_cos, ref_cos) and torch.equal(m.rope_sin, ref_sin)


def test_the_default_rope_fp32_table_is_unchanged():
    """rope_fp32 alone keeps today's behaviour: fp32-typed tables holding bf16-rounded values after the cast."""
    torch.manual_seed(0)
    m = _model(rope_fp32=True).to(torch.bfloat16)
    c = m.config
    fp32_cos, _ = precompute_rope_frequencies(c.head_dim, c.max_position_embeddings, c.rope_theta)
    assert m.rope_cos.dtype == torch.float32 and torch.equal(m.rope_cos, fp32_cos.bfloat16().float())


def test_the_default_precompute_is_unchanged():
    cos, sin = precompute_rope_frequencies(128, 4096, 500000.0)
    freqs = 1.0 / (500000.0 ** (torch.arange(0, 128, 2).float() / 128))
    ang = torch.outer(torch.arange(4096).float(), freqs)
    assert torch.equal(cos, torch.cat([torch.cos(ang)] * 2, -1)) and torch.equal(sin, torch.cat([torch.sin(ang)] * 2, -1))


def test_exact_needs_rope_fp32():
    with pytest.raises(ValueError, match="rope_table_exact needs rope_fp32"):
        KotodamaModelConfig(**presets.shape("smoke"), rope_table_exact=True)
