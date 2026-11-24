"""Latent feedback (KotodamaModelConfig.latent_feedback): a zero fusion is the plain model; passes stay causal; the
zero-initialised fusion still trains; strands each feed back only their own state."""

from __future__ import annotations

import pytest
import torch

from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

TINY = dict(hidden_size=64, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=32, intermediate_size=128,
            vocab_size=97, max_position_embeddings=64, attn_impl="sdpa", use_liger=False, attn_res=True,
            attn_res_boundaries=[0, 2, 4])


def _pair(seed: int = 0, **extra) -> tuple[KotodamaModel, KotodamaModel]:
    torch.manual_seed(seed)
    plain = KotodamaModel(KotodamaModelConfig(**TINY)).eval()
    torch.manual_seed(seed)
    fb = KotodamaModel(KotodamaModelConfig(**TINY, latent_feedback=True, **extra)).eval()
    return plain, fb


def test_zero_fusion_is_the_plain_model() -> None:
    plain, fb = _pair()
    ids = torch.randint(0, 97, (2, 20))
    ref = plain(ids)["logits"]
    assert torch.equal(fb(ids)["logits"], ref)
    assert torch.equal(fb(ids, feedback_passes=2)["logits"], ref)
    assert torch.equal(fb(ids, feedback_passes=3)["logits"], ref)


def test_feedback_changes_output_and_stays_causal() -> None:
    _, fb = _pair(1)
    with torch.no_grad():
        fb.feedback_fusion.weight.normal_(0, 0.5)
    ids = torch.randint(0, 97, (1, 20))
    one, two = fb(ids)["logits"], fb(ids, feedback_passes=2)["logits"]
    assert torch.equal(one[:, 0], two[:, 0])                      # position 0 has no previous state
    assert not torch.allclose(one[:, 1:], two[:, 1:])
    for p in (5, 12):
        ids2 = ids.clone()
        ids2[0, p] = (ids2[0, p] + 1) % 97
        out = fb(ids2, feedback_passes=3)["logits"]
        base = fb(ids, feedback_passes=3)["logits"]
        assert torch.allclose(out[:, :p], base[:, :p], atol=1e-6), "a later token leaked into an earlier position"
        assert not torch.allclose(out[:, p:], base[:, p:])


def test_zero_init_fusion_gets_a_gradient_only_on_multi_pass() -> None:
    _, fb = _pair(2)
    fb.train()
    ids = torch.randint(0, 97, (2, 16))
    fb(ids, labels=ids)["loss"].backward()
    assert fb.feedback_fusion.weight.grad is None or fb.feedback_fusion.weight.grad.abs().max() == 0
    fb.zero_grad()
    fb(ids, labels=ids, feedback_passes=2)["loss"].backward()
    assert fb.feedback_fusion.weight.grad.abs().max() > 0


def test_document_start_gets_no_feedback() -> None:
    _, fb = _pair(3)
    with torch.no_grad():
        fb.feedback_fusion.weight.normal_(0, 0.5)
    ids = torch.randint(0, 97, (1, 12))
    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]])
    x0 = fb.embed_tokens(ids)
    seen = []
    orig = fb._forward_attn_res

    def spy(x, *a, **k):
        seen.append(x.detach().clone())
        return orig(x, *a, **k)

    fb._forward_attn_res = spy
    fb(ids, position_ids=pos, feedback_passes=2)
    fed = seen[1] - x0
    assert torch.equal(fed[0, 0], torch.zeros_like(fed[0, 0])) and torch.equal(fed[0, 6], torch.zeros_like(fed[0, 6]))
    assert fed[0, 7].abs().max() > 0


def test_strands_feed_back_only_their_own_state() -> None:
    """In a strand batch with the links cut, each strand's two-pass output equals running it alone."""
    _, fb = _pair(4, strand_k=2, strand_link_layers=[2])
    with torch.no_grad():
        fb.feedback_fusion.weight.normal_(0, 0.5)
        fb.strand_embed.zero_()
    fb.strand_cut = True
    ids = torch.randint(0, 97, (2, 10))
    ticks = torch.arange(10).repeat(2, 1)
    both = fb(ids, strand_ticks=ticks, feedback_passes=2)["logits"]
    for r in range(2):
        alone = fb(ids[r:r + 1], feedback_passes=2)["logits"]
        torch.testing.assert_close(both[r:r + 1], alone, atol=1e-5, rtol=1e-5)


def test_config_needs_attn_res() -> None:
    with pytest.raises(ValueError):
        KotodamaModelConfig(**{**TINY, "attn_res": False}, latent_feedback=True)
