"""Strands on a looped model: the selves split where the loop starts and merge where it ends (the band is the loop).

Checks: with the links cut, the deltas at zero and the strand embedding at zero, every strand row is the plain looped
model; a private delta on a core layer is attached once and acts in both passes; each pass has its own link; the merge
at the loop's end returns the plain model for identical strands; and the tick rule holds through both passes.
"""

from __future__ import annotations

import pytest
import torch

from kotodama.model import strands as st
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

K = 3
T = 24
# 2 prelude + a 3-layer core run twice (positions 2-7) + 2 coda = 10 effective positions, 7 unique layers
TINY_LOOP = dict(hidden_size=64, num_layers=10, num_attention_heads=2, num_kv_heads=1, head_dim=32,
                 intermediate_size=128, vocab_size=97, max_position_embeddings=64, attn_impl="sdpa",
                 use_liger=False, attn_res=True, attn_res_boundaries=[0, 2, 5, 8],
                 loop_start=2, loop_len=3, loop_times=2)
# the band is the loop: selves apart over both passes [2, 8), merge where the loop ends. One link per pass, mid-pass
# (3 reads into 4, same pass; 6 reads into 7, same pass), as the real sites sit mid-pass.
BAND = dict(strand_k=K, strand_link_layers=[3, 6], strand_team=True, strand_band_start=2, strand_merge_layer=8,
            strand_delta_rank=4)
PARTNERS = ["one", "all"]          # the one-partner link and the joint link (the graft and tsumugi use "all")


def _pair(seed: int = 0, partners: str = "all") -> tuple[KotodamaModel, KotodamaModel]:
    torch.manual_seed(seed)
    plain = KotodamaModel(KotodamaModelConfig(**TINY_LOOP)).eval()
    torch.manual_seed(seed)
    m = KotodamaModel(KotodamaModelConfig(**TINY_LOOP, **BAND, strand_link_partners=partners)).eval()
    return plain, m


def _arm(model: KotodamaModel, write: float = 0.3) -> None:
    for link in model.strand_links.values():
        link.r_ema.fill_(1.0)
        with torch.no_grad():
            link.alpha.fill_(torch.atanh(torch.tensor(write)).item())


def _episode(seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """One episode of K strands: a shared 6-token trunk (tick -1), then branches with post-like ticks."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, TINY_LOOP["vocab_size"], (K, T), generator=g)
    ticks = torch.empty(K, T, dtype=torch.long)
    trunk = torch.randint(0, TINY_LOOP["vocab_size"], (6,), generator=g)
    for k in range(K):
        ids[k, :6] = trunk
        ticks[k, :6] = -1
        for j in range(6, T):
            ticks[k, j] = k + K * ((j - 6) // 3)
    return ids, ticks


@pytest.mark.parametrize("partners", PARTNERS)
def test_shared_weights_match_the_plain_looped_model(partners: str) -> None:
    plain, m = _pair(partners=partners)
    mp = dict(m.named_parameters())
    for name, p in plain.named_parameters():
        assert torch.equal(p, mp[name]), name


@pytest.mark.parametrize("partners", PARTNERS)
def test_cut_links_zero_deltas_zero_embedding_is_the_plain_looped_model(partners: str) -> None:
    plain, m = _pair(partners=partners)
    with torch.no_grad():
        m.strand_embed.zero_()
    ids, ticks = _episode()
    _arm(m)
    m.strand_cut = True
    ref = plain(ids)["logits"]
    assert torch.allclose(m(ids, strand_ticks=ticks)["logits"], ref, atol=1e-5)
    m.strand_cut = False
    assert not torch.allclose(m(ids, strand_ticks=ticks)["logits"], ref, atol=1e-5)   # the links are live


def test_core_delta_is_attached_once_and_acts_in_both_passes() -> None:
    _, m = _pair()
    targets = len(m.config.strand_delta_targets.split(","))
    assert len(m._strand_delta_linears) == 3 * targets                # 3 core layers, not 6 positions
    up = m.layers[2].ffn.up_proj
    assert m.layers[5].ffn.up_proj is up and isinstance(up, st._StrandLinear)
    with torch.no_grad():                                             # a non-zero delta on core layer 2's up map
        up.strand_delta.B.normal_(0, 0.5)
    deltas = []

    def hook(mod: torch.nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        deltas.append((out - torch.nn.functional.linear(inp[0], mod.weight, mod.bias)).abs().max().item())

    h = up.register_forward_hook(hook)
    try:
        ids, ticks = _episode()
        m(ids, strand_ticks=ticks)
    finally:
        h.remove()
    assert len(deltas) == 2                                           # one call per pass
    assert all(d > 1e-4 for d in deltas)                              # and the delta acts in each


@pytest.mark.parametrize("partners", PARTNERS)
def test_each_pass_has_its_own_link(partners: str) -> None:
    _, m = _pair(partners=partners)
    assert set(m.strand_links.keys()) == {"3", "6"}
    assert m.strand_links["3"] is not m.strand_links["6"]
    m.train()
    _arm(m)
    ids, ticks = _episode()
    m(ids, labels=ids, strand_ticks=ticks)["loss"].backward()
    for key in ("3", "6"):
        assert m.strand_links[key].o.weight.grad.abs().max().item() > 0, key


def test_merge_at_the_loop_end_of_identical_strands_is_the_plain_model() -> None:
    """Identical strands: same tokens, strand embedding at zero, deltas at zero, and the links write nothing (their
    r_ema is unmeasured in eval), so every row is the plain model and the merge of K equal rows returns it."""
    plain, m = _pair()
    with torch.no_grad():
        m.strand_embed.zero_()
    ids = torch.randint(0, TINY_LOOP["vocab_size"], (2, T))
    x = ids.repeat_interleave(K, 0)
    ticks = torch.zeros_like(x)
    ticks[:, :6] = -1
    out = m(x, strand_ticks=ticks, strand_merge_mid=True, return_hidden=True)
    ref = plain(ids, return_hidden=True)["hidden"]
    assert out["merge_w"].shape == (2, T, K)
    assert torch.allclose(out["hidden"], ref, atol=1e-5)


@pytest.mark.parametrize("partners", PARTNERS)
@pytest.mark.parametrize("seed", [0, 1])
def test_tick_rule_holds_through_both_passes(seed: int, partners: str) -> None:
    """A token change reaches only the logits that may see it under the tick rule, through both passes' links; and it
    does reach some partner (the links are live)."""
    _, m = _pair(seed, partners)
    _arm(m)
    ids, ticks = _episode(seed + 5)
    base = m(ids, strand_ticks=ticks)["logits"]
    g = torch.Generator().manual_seed(seed)
    live = False
    for _ in range(12):
        r = int(torch.randint(0, K, (1,), generator=g))
        p = int(torch.randint(0, T, (1,), generator=g))
        ids2 = ids.clone()
        ids2[r, p] = (ids2[r, p] + 1) % TINY_LOOP["vocab_size"]
        out = m(ids2, strand_ticks=ticks)["logits"]
        t_src = ticks[r, p]
        for k in range(K):
            for q in range(T):
                sees = q >= p if k == r else bool(t_src < ticks[k, q] or (t_src == ticks[k, q] and p <= q))
                changed = not torch.allclose(out[k, q], base[k, q], atol=1e-6, rtol=0)
                if not sees:
                    assert not changed, f"strand {k} pos {q} saw strand {r} pos {p}"
                elif k != r and changed:
                    live = True
    assert live, "no cross-strand influence: the links are not live"
