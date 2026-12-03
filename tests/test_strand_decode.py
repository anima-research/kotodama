"""Cached strand decoding (kotodama.model.strand_decode) against the uncached strand forward, in float64 on CPU.

A tiny looped diamond (prelude, a core run twice as the band, joint links in both passes, private deltas with an
extra delta and a grown strand, role vectors, the mid-stack merge, a coda) with every strand part armed (non-zero
deltas, source vectors, trunk marker, null key, merge weights). The decoder fed an episode slot by slot (prefill,
single tokens, mixed chunks, rows advancing at different times) must give the forward's hidden states at every
(row, column), and in merged mode its merge weights; under every runtime switch (cut, hearing, value switches, deltas
off, merge present and mix).

float64, because the comparison is exact math: a prefill equals the forward bit for bit, and a step-by-step decode differs
only in summation order (~1e-14 here; ~3e-5 in float32, the same with the links cut)."""

from __future__ import annotations

import pytest
import torch

from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.model.strand_decode import PAD_TICK, StrandDecoder, advance_mask

K = 3
T = 14
TOL = 1e-10
# 2 prelude + a 3-layer core run twice (positions 2-7, the band) + 2 coda = 10 effective positions
TINY_LOOP = dict(hidden_size=64, num_layers=10, num_attention_heads=2, num_kv_heads=1, head_dim=32,
                 intermediate_size=128, vocab_size=97, max_position_embeddings=64, attn_impl="sdpa",
                 use_liger=False, attn_res=True, attn_res_boundaries=[0, 2, 5, 8],
                 loop_start=2, loop_len=3, loop_times=2)
BAND = dict(strand_k=K, strand_link_layers=[3, 6], strand_team=True, strand_band_start=2, strand_merge_layer=8,
            strand_delta_rank=4, strand_link_partners="all", strand_role_bias=True, strand_delta_extra_rank=2,
            strand_k_grown=1)


def _model(seed: int = 0, **over) -> KotodamaModel:
    torch.manual_seed(seed)
    m = KotodamaModel(KotodamaModelConfig(**{**TINY_LOOP, **BAND, **over})).double().eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if any(s in name for s in ("strand_delta", "src_k", "trunk_k", "null_k", "strand_merge.down",
                                       "strand_role", "strand_embed", "gate.weight")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        for link in m.strand_links.values():
            link.r_ema.fill_(1.0)
            link.alpha.fill_(torch.atanh(torch.tensor(0.4)).item())
    return m


def _episode(b: int = 1, seed: int = 1, tick_kind: str = "zero") -> tuple[torch.Tensor, torch.Tensor]:
    """b episodes of K rows of T tokens: a shared 5-token trunk (tick -1 unless "zero"), then each row's own text.
    tick_kind "zero": every tick 0 (the merged council's layout); "rounds": the trunk at -1, then rounds of 3 tokens,
    round r at tick r in every row (a debate: each turn its own tick); "posts": interleaved posts (row k owns ticks
    k, k + K, ...)."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, TINY_LOOP["vocab_size"], (b * K, T), generator=g)
    ticks = torch.zeros(b * K, T, dtype=torch.long)
    for e in range(b):
        trunk = torch.randint(0, TINY_LOOP["vocab_size"], (5,), generator=g)
        for k_ in range(K):
            r = e * K + k_
            ids[r, :5] = trunk
            if tick_kind == "zero":
                continue
            ticks[r, :5] = -1
            for j in range(5, T):
                ticks[r, j] = (j - 5) // 3 if tick_kind == "rounds" else k_ + K * ((j - 5) // 3)
    return ids, ticks


def _same_rows(ids: torch.Tensor, ticks: torch.Tensor, b: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Every row of an episode holds its first row's text (merged mode)."""
    return (ids.view(b, K, -1)[:, :1].expand(b, K, ids.shape[1]).reshape(b * K, -1).clone(),
            ticks.view(b, K, -1)[:, :1].expand(b, K, ticks.shape[1]).reshape(b * K, -1).clone())


def _reference(m: KotodamaModel, ids: torch.Tensor, ticks: torch.Tensor, valid: torch.Tensor | None = None,
               merged: bool = False) -> dict:
    with torch.no_grad():
        return m(ids, strand_ticks=ticks, strand_valid=valid, return_hidden=True, strand_merge_mid=merged)


def _feed_chunks(dec: StrandDecoder, ids: torch.Tensor, ticks: torch.Tensor, sizes: list[int]):
    hs, ws, s = [], [], 0
    for n in sizes:
        out = dec.feed(ids[:, s:s + n], ticks[:, s:s + n])
        hs.append(out.hidden)
        if out.merge_w is not None:
            ws.append(out.merge_w)
        s += n
    assert s == ids.shape[1]
    return torch.cat(hs, 1), (torch.cat(ws, 1) if ws else None)


CHUNKINGS = {"prefill": [T], "tokens": [1] * T, "mixed": [5, 1, 3, 1, 4]}


@pytest.mark.parametrize("chunks", sorted(CHUNKINGS))
@pytest.mark.parametrize("tick_kind", ["zero", "rounds"])
def test_rows_mode_matches_the_forward(chunks: str, tick_kind: str) -> None:
    m = _model()
    ids, ticks = _episode(b=2, tick_kind=tick_kind)
    ref = _reference(m, ids, ticks)["hidden"]
    h, w = _feed_chunks(StrandDecoder(m, 2, "rows"), ids, ticks, CHUNKINGS[chunks])
    assert w is None
    assert (h - ref).abs().max().item() < TOL


@pytest.mark.parametrize("chunks", sorted(CHUNKINGS))
def test_merged_mode_matches_the_forward_and_its_merge_weights(chunks: str) -> None:
    m = _model()
    ids, ticks = _same_rows(*_episode(b=2), b=2)
    ref = _reference(m, ids, ticks, merged=True)
    h, w = _feed_chunks(StrandDecoder(m, 2, "merged"), ids, ticks, CHUNKINGS[chunks])
    assert h.shape == ref["hidden"].shape == (2, T, TINY_LOOP["hidden_size"])
    assert (h - ref["hidden"]).abs().max().item() < TOL
    assert (w - ref["merge_w"]).abs().max().item() < TOL


def _switch(m: KotodamaModel, kind: str) -> None:
    if kind == "cut":
        m.strand_cut = True
    elif kind == "hear":
        hear = torch.ones(K, K)
        hear[0, 1] = hear[2, 0] = 0.0
        m.strand_hear = hear
    elif kind == "value_off":
        for link in m.strand_links.values():
            link.value_off = [1]
    elif kind == "value_mask":
        vm = torch.ones(K, K)
        vm[1, 2] = 0.0
        for link in m.strand_links.values():
            link.value_mask = vm
    elif kind == "delta_off":
        m.strand_delta_off = True
    elif kind == "present":
        m.strand_merge.present = [0, 2]
    elif kind == "mix":
        m.strand_merge.mix = [0.2, 0.0, 0.8]


@pytest.mark.parametrize("kind", ["cut", "hear", "value_off", "value_mask", "delta_off", "present", "mix"])
def test_runtime_switches_hold_in_both_modes(kind: str) -> None:
    m = _model()
    _switch(m, kind)
    ids, ticks = _episode(tick_kind="rounds")
    h, _ = _feed_chunks(StrandDecoder(m, 1, "rows"), ids, ticks, CHUNKINGS["mixed"])
    assert (h - _reference(m, ids, ticks)["hidden"]).abs().max().item() < TOL
    ids_m, ticks_m = _same_rows(*_episode())
    ref = _reference(m, ids_m, ticks_m, merged=True)
    h, w = _feed_chunks(StrandDecoder(m, 1, "merged"), ids_m, ticks_m, CHUNKINGS["tokens"])
    assert (h - ref["hidden"]).abs().max().item() < TOL
    assert (w - ref["merge_w"]).abs().max().item() < TOL


def _replay(m: KotodamaModel, ids: torch.Tensor, ticks: torch.Tensor, lengths: list[int],
            coupled: bool) -> dict[tuple[int, int], torch.Tensor]:
    """Feed each row's first lengths[r] tokens one slot per step, rows advancing per advance_mask (a row that waits
    holds an invalid slot). Returns {(row, column): hidden}."""
    n_rows = ids.shape[0]
    dec = StrandDecoder(m, n_rows // K, "rows")
    pos = [0] * n_rows
    got: dict[tuple[int, int], torch.Tensor] = {}
    while any(p < n for p, n in zip(pos, lengths)):
        active = torch.tensor([p < n for p, n in zip(pos, lengths)])
        nt = torch.tensor([int(ticks[r, min(pos[r], lengths[r] - 1)]) for r in range(n_rows)])
        nc = torch.tensor(pos)
        go = advance_mask(nt, nc, active, K, coupled)
        assert bool(go.any())
        step_ids = torch.tensor([[int(ids[r, pos[r]]) if go[r] else 0] for r in range(n_rows)])
        step_ticks = torch.tensor([[int(ticks[r, pos[r]]) if go[r] else 0] for r in range(n_rows)])
        out = dec.feed(step_ids, step_ticks, go[:, None])
        for r in range(n_rows):
            if go[r]:
                got[(r, pos[r])] = out.hidden[r, 0]
                pos[r] += 1
    return got


@pytest.mark.parametrize("tick_kind", ["zero", "rounds", "posts"])
def test_rows_advancing_at_different_times_match_the_forward(tick_kind: str) -> None:
    """Rows of different lengths (right-padded in the reference), fed one slot per step in (tick, column) order: every
    real token's state equals the forward's on the final episode."""
    m = _model()
    ids, ticks = _episode(b=2, tick_kind=tick_kind)
    lengths = [T, T - 3, T - 1, T - 2, T, T - 4]
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for r, n in enumerate(lengths):
        valid[r, :n] = True
    ref_ticks = torch.where(valid, ticks, torch.full_like(ticks, PAD_TICK))
    ref = _reference(m, ids, ref_ticks, valid)["hidden"]
    got = _replay(m, ids, ticks, lengths, coupled=True)
    assert len(got) == sum(lengths)
    worst = max((h - ref[r, c]).abs().max().item() for (r, c), h in got.items())
    assert worst < TOL


def test_cut_rows_advance_freely_and_still_match() -> None:
    m = _model()
    m.strand_cut = True
    ids, ticks = _episode(tick_kind="posts")
    lengths = [T, T - 5, T - 2]
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for r, n in enumerate(lengths):
        valid[r, :n] = True
    ref = _reference(m, ids, torch.where(valid, ticks, torch.full_like(ticks, PAD_TICK)), valid)["hidden"]
    got = _replay(m, ids, ticks, lengths, coupled=False)
    assert max((h - ref[r, c]).abs().max().item() for (r, c), h in got.items()) < TOL


def test_advance_mask_orders_by_tick_then_column() -> None:
    nt = torch.tensor([0, 0, 1, 2, 2, 2])
    nc = torch.tensor([7, 5, 0, 3, 3, 4])
    act = torch.tensor([True, True, True, True, True, False])
    assert advance_mask(nt, nc, act, 3, coupled=True).tolist() == [False, True, False, True, True, False]
    assert advance_mask(nt, nc, act, 3, coupled=False).tolist() == act.tolist()


def test_capacity_grows_without_changing_results() -> None:
    m = _model()
    ids, ticks = _episode(tick_kind="rounds")
    ref = _reference(m, ids, ticks)["hidden"]
    dec = StrandDecoder(m, 1, "rows", capacity=2)
    h, _ = _feed_chunks(dec, ids, ticks, CHUNKINGS["tokens"])
    assert dec.capacity >= T
    assert (h - ref).abs().max().item() < TOL


def test_refusals() -> None:
    with pytest.raises(NotImplementedError, match="joint link"):
        StrandDecoder(_model(strand_link_partners="one", strand_k_grown=0), 1)
    with pytest.raises(NotImplementedError, match="feedback"):
        StrandDecoder(_model(strand_band_feedback=True), 1)
    m = _model()
    m.train()
    with pytest.raises(ValueError, match="eval"):
        StrandDecoder(m, 1)
    with pytest.raises(ValueError, match="merged mode"):
        StrandDecoder(_model(strand_merge_layer=0, strand_team=False), 1, "merged")
    dec = StrandDecoder(_model(), 1, "merged")
    ids, ticks = _episode()
    with pytest.raises(ValueError, match="same slots"):
        dec.feed(ids, ticks)


def test_merge_mix_per_position_equals_a_fixed_mix_when_constant() -> None:
    """A hand mix given per position (the decoder's merge_mix), constant over positions, is the forward with that
    fixed strand_merge.mix; zero outside present and normalised."""
    m = _model()
    ids, ticks = _same_rows(*_episode())
    m.strand_merge.mix = [0.5, 0.0, 1.5]
    ref = _reference(m, ids, ticks, merged=True)
    m.strand_merge.mix = None
    dec = StrandDecoder(m, 1, "merged")
    hs, ws = [], []
    for s, n in ((0, 6), (6, 1), (7, T - 7)):
        mix = torch.tensor([1.0, 0.0, 3.0], dtype=torch.float64).expand(1, n, K)
        out = dec.feed(ids[:, s:s + n], ticks[:, s:s + n], merge_mix=mix)
        hs.append(out.hidden); ws.append(out.merge_w)
    assert (torch.cat(hs, 1) - ref["hidden"]).abs().max().item() < TOL
    assert (torch.cat(ws, 1) - ref["merge_w"]).abs().max().item() < 1e-6
    m.strand_merge.present = [0, 1]
    with pytest.raises(ValueError, match="positive weight"):
        StrandDecoder(m, 1, "merged").feed(ids, ticks, merge_mix=torch.tensor([0.0, 0.0, 1.0]).expand(1, T, K))
    with pytest.raises(ValueError, match="merged mode"):
        StrandDecoder(m, 1, "rows").feed(ids, ticks, merge_mix=torch.ones(1, T, K))


def test_reset_empties_the_decoder_for_the_next_episode() -> None:
    m = _model()
    ids, ticks = _episode(tick_kind="rounds")
    dec = StrandDecoder(m, 1, "rows", capacity=T)
    first, _ = _feed_chunks(dec, ids, ticks, CHUNKINGS["mixed"])
    dec.reset()
    ids2, ticks2 = _episode(seed=5, tick_kind="rounds")
    again, _ = _feed_chunks(dec, ids2, ticks2, CHUNKINGS["tokens"])
    fresh, _ = _feed_chunks(StrandDecoder(m, 1, "rows", capacity=T), ids2, ticks2, CHUNKINGS["tokens"])
    assert torch.equal(again, fresh) and not torch.equal(first, again)


def test_step_off_cuda_is_feed() -> None:
    m = _model()
    ids, ticks = _episode(tick_kind="rounds")
    a, b = StrandDecoder(m, 1, "rows"), StrandDecoder(m, 1, "rows")
    a.feed(ids[:, :5], ticks[:, :5]); b.feed(ids[:, :5], ticks[:, :5])
    for j in range(5, T):
        assert torch.equal(a.step(ids[:, j:j + 1], ticks[:, j:j + 1]).hidden,
                           b.feed(ids[:, j:j + 1], ticks[:, j:j + 1]).hidden)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("arm", ["rows_live", "rows_cut", "rows_hear", "merged", "merged_mix"])
def test_cuda_graph_steps_equal_eager_steps_and_survive_reset(arm: str) -> None:
    """Graph replays compute what eager feeds compute (same kernels, same buffers), across a reset and a second
    episode on the same graph."""
    m = _model().float().cuda()
    if arm == "rows_cut":
        m.strand_cut = True
    if arm == "rows_hear":
        hear = torch.ones(K, K, device="cuda")
        hear[0, 1] = 0.0
        m.strand_hear = hear
    merged = arm.startswith("merged")
    mode = "merged" if merged else "rows"
    graph_dec = StrandDecoder(m, 1, mode, capacity=T + 2)
    for seed in (1, 7):
        ids, ticks = _episode(seed=seed, tick_kind="zero" if merged else "rounds")
        if merged:
            ids, ticks = _same_rows(ids, ticks)
        ids, ticks = ids.cuda(), ticks.cuda()
        eager = StrandDecoder(m, 1, mode, capacity=T + 2)
        graph_dec.reset()
        for dec in (eager, graph_dec):
            dec.feed(ids[:, :5], ticks[:, :5])
        for j in range(5, T):
            mix = torch.rand(1, 1, K, device="cuda") + 0.1 if arm == "merged_mix" else None
            e = eager.feed(ids[:, j:j + 1], ticks[:, j:j + 1], merge_mix=mix)
            g = graph_dec.step(ids[:, j:j + 1], ticks[:, j:j + 1], merge_mix=mix)
            assert (g.hidden - e.hidden).abs().max().item() < 1e-5
            if merged:
                assert (g.merge_w - e.merge_w).abs().max().item() < 1e-6
    assert graph_dec._graph is not None
