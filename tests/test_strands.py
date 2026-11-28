"""Strands (kotodama.model.strands): link-off parity with the plain model, causality in ticks and positions (the
teacher-forced pass equals producing the episode tick by tick), gradients, and the flex path against the reference."""

from __future__ import annotations

import pytest
import torch

from kotodama.model import strands as st
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

K = 3
T = 24
TINY = dict(hidden_size=64, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=32, intermediate_size=128,
            vocab_size=97, max_position_embeddings=64, attn_impl="sdpa", use_liger=False, attn_res=True,
            attn_res_boundaries=[0, 2, 4])


def _models(seed: int = 0, links: tuple[int, ...] = (1, 3, 5)) -> tuple[KotodamaModel, KotodamaModel]:
    torch.manual_seed(seed)
    plain = KotodamaModel(KotodamaModelConfig(**TINY)).eval()
    torch.manual_seed(seed)
    strands = KotodamaModel(KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=list(links))).eval()
    return plain, strands


def _episode(b: int = 2, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """b episodes of K strands: a shared 6-token trunk (tick -1), then branches with post-like ticks."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, TINY["vocab_size"], (b * K, T), generator=g)
    ticks = torch.empty(b * K, T, dtype=torch.long)
    for e in range(b):
        trunk = torch.randint(0, TINY["vocab_size"], (6,), generator=g)
        for k in range(K):
            r = e * K + k
            ids[r, :6] = trunk
            ticks[r, :6] = -1
            # posts of 3 tokens each, rank interleaved across strands (strand k owns ranks k, k+K, ...)
            for j in range(6, T):
                ticks[r, j] = k + K * ((j - 6) // 3)
    return ids, ticks


def _arm(model: KotodamaModel, write: float = 0.3) -> None:
    """Give every link a non-zero write (as after some training): r_ema measured, alpha set."""
    for link in model.strand_links.values():
        link.r_ema.fill_(1.0)
        with torch.no_grad():
            link.alpha.fill_(torch.atanh(torch.tensor(write)).item())


def test_shared_weights_identical_and_plain_call_matches() -> None:
    plain, strands = _models()
    sp = dict(strands.named_parameters())
    for name, p in plain.named_parameters():
        assert torch.equal(p, sp[name]), name
    ids, _ = _episode()
    assert torch.equal(plain(ids)["logits"], strands(ids)["logits"])


def test_unmeasured_or_cut_link_is_the_plain_model_plus_strand_embedding() -> None:
    plain, strands = _models()
    with torch.no_grad():
        strands.strand_embed.zero_()
    ids, ticks = _episode()
    ref = plain(ids)["logits"]
    assert torch.equal(strands(ids, strand_ticks=ticks)["logits"], ref)   # r_ema unmeasured: writes are 0
    _arm(strands)
    strands.strand_cut = True
    assert torch.equal(strands(ids, strand_ticks=ticks)["logits"], ref)
    strands.strand_cut = False
    assert not torch.allclose(strands(ids, strand_ticks=ticks)["logits"], ref)


def _logits(model: KotodamaModel, ids: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
    return model(ids, strand_ticks=ticks)["logits"]


@pytest.mark.parametrize("seed", [0, 1])
def test_causal_in_ticks_and_positions(seed: int) -> None:
    """Changing a token must not change any logit that, under the tick rule, cannot see it; and does change some
    logits that can (so the link is live)."""
    _, model = _models(seed)
    _arm(model)
    ids, ticks = _episode(b=1, seed=seed + 5)
    base = _logits(model, ids, ticks)
    g = torch.Generator().manual_seed(seed)
    checked_live = False
    for _ in range(12):
        r = int(torch.randint(0, K, (1,), generator=g))
        p = int(torch.randint(0, T, (1,), generator=g))
        ids2 = ids.clone()
        ids2[r, p] = (ids2[r, p] + 1) % TINY["vocab_size"]
        out = _logits(model, ids2, ticks)
        t_src = ticks[r, p]
        for k in range(K):
            for q in range(T):
                if k == r:
                    sees = q >= p                                   # own stream: ordinary causality
                else:
                    t_q = ticks[k, q]
                    sees = bool(t_src < t_q or (t_src == t_q and p <= q))
                changed = not torch.allclose(out[k, q], base[k, q], atol=1e-6, rtol=0)
                if not sees:
                    assert not changed, f"strand {k} pos {q} (tick {int(ticks[k, q])}) saw strand {r} pos {p} " \
                                        f"(tick {int(t_src)})"
                elif k != r and changed:
                    checked_live = True
    assert checked_live, "no cross-strand influence at all: the link is not live"


def test_link_gradients_and_zero_write_start() -> None:
    _, model = _models()
    model.train()
    ids, ticks = _episode()
    for link in model.strand_links.values():
        with torch.no_grad():
            link.alpha.zero_()
    out = model(ids, labels=ids, strand_ticks=ticks)
    out["loss"].backward()
    link = model.strand_links["3"]
    assert link.r_ema.item() > 0                                     # measured on the first training call
    assert link.alpha.grad is not None and link.alpha.grad.abs().item() > 0
    for name in ("q", "k", "v", "o"):                                # alpha = 0: the write is exactly zero
        assert getattr(link, name).weight.grad.abs().max().item() == 0.0
    model.zero_grad()
    for link in model.strand_links.values():
        link.floor = 0.05                                            # the floor lifts a closed link
    model(ids, labels=ids, strand_ticks=ticks)["loss"].backward()
    assert model.strand_links["3"].o.weight.grad.abs().max().item() > 0
    assert model.strand_embed.grad is not None


def test_link_reads_partner_timing() -> None:
    """The link's output depends on the partner's ticks beyond the mask: re-timing one strand's branch posts (same
    order, larger gaps, so the same tokens stay visible) changes what the other strands read."""
    torch.manual_seed(4)
    link = st.StrandLink(64, 2, 32)
    link.r_ema.fill_(1.0)
    _, ticks = _episode(b=1)
    state = torch.randn(K, T, 64)
    valid = torch.ones_like(ticks, dtype=torch.bool)
    stretched = ticks.clone()
    # strand 1's ticks k + K*j become k + K*j*... only for ranks it owns; keep the order relative to others by scaling
    # every branch tick by 2 in every strand (the visibility relation t' < t is unchanged)
    stretched = torch.where(stretched >= 0, stretched * 2, stretched)
    with torch.no_grad():
        ref = link(state, ticks, valid, K, 1, impl="sdpa")
        got = link(state, stretched, valid, K, 1, impl="sdpa")
        assert torch.equal(st.allowed_mask(ticks, st.roll_strands(ticks, K, 1), valid),
                           st.allowed_mask(stretched, st.roll_strands(stretched, K, 1), valid))
    assert not torch.allclose(got, ref, atol=1e-6)


def test_partner_offsets_rotate() -> None:
    assert st.partner_offsets(6, 4) == [1, 2, 3, 1, 2, 3]
    assert st.partner_offsets(3, 2) == [1, 1, 1]
    with pytest.raises(ValueError):
        st.partner_offsets(2, 1)


def test_flex_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    monkeypatch.setattr(st, "_FLEX", (flex_attention, create_block_mask))   # eager flex on CPU
    torch.manual_seed(3)
    link = st.StrandLink(64, 2, 32)
    link.r_ema.fill_(1.0)
    with torch.no_grad():
        link.trunk_k.normal_(0, 1.0)
        link.null_k.normal_(0, 1.0)
    _, ticks = _episode(b=2)
    valid = torch.ones_like(ticks, dtype=torch.bool)
    valid[1, -3:] = False
    state = torch.randn(2 * K, T, 64)
    with torch.no_grad():                                                   # flex has no CPU backward
        ref = link(state, ticks, valid, K, 2, impl="sdpa")
        got = link(state, ticks, valid, K, 2, impl="flex")
    torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-4)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        KotodamaModelConfig(**TINY, strand_k=1, strand_link_layers=[1])
    with pytest.raises(ValueError):
        KotodamaModelConfig(**TINY, strand_k=3, strand_link_layers=[9])
    with pytest.raises(ValueError):
        KotodamaModelConfig(**{**TINY, "attn_res": False}, strand_k=3, strand_link_layers=[1])



def _link_inputs(dev: str = "cpu"):
    from kotodama.model import strands as st

    torch.manual_seed(0)
    link = st.StrandLink(64, 2, 16).to(device=dev, dtype=torch.bfloat16)
    n, T = 4, 8
    part = torch.randn(n, T, 64, device=dev).to(torch.bfloat16)
    ticks = torch.arange(T, device=dev).repeat(n, 1)
    valid = torch.ones(n, T, dtype=torch.bool, device=dev)
    return st, link, part, ticks, valid


def test_link_write_keeps_the_residual_dtype():
    """The write comes back in the partial's dtype even when the state it reads is fp32 (CUDA autocast runs the
    committed blocks' sum in fp32): an fp32 write would promote the partial, and every later layer and route with it."""
    st, link, part, ticks, valid = _link_inputs()
    stack = torch.randn(3, *part.shape)                       # fp32, as autocast's sum leaves the state
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = st.link_write(link, stack, part, ticks, valid, 2, 1)
    assert out.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (CPU autocast keeps sum in bf16)")
def test_link_write_keeps_the_residual_dtype_under_cuda_autocast():
    st, link, part, ticks, valid = _link_inputs("cuda")
    stack = torch.randn(3, *part.shape, device="cuda").to(torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = st.link_write(link, stack, part, ticks, valid, 2, 1, block_mask=None)
    assert out.dtype == torch.bfloat16


def _role_team_model(seed: int = 0, role: bool = True, team: bool = True) -> KotodamaModel:
    torch.manual_seed(seed)
    return KotodamaModel(KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5],
                                             strand_role_bias=role, strand_team=team)).eval()


def test_role_bias_and_merge_leave_other_weights_unchanged() -> None:
    _, base = _models()
    rt = _role_team_model()
    rp = dict(rt.named_parameters())
    for name, p in base.named_parameters():
        assert torch.equal(p, rp[name]), name
    assert rt.strand_role.shape == (3, K, TINY["hidden_size"])


def test_role_bias_zero_is_a_no_op_and_acts_with_links_cut() -> None:
    _, base = _models()
    rt = _role_team_model(team=False)
    ids, ticks = _episode()
    base.strand_cut = rt.strand_cut = True
    with torch.no_grad():
        rt.strand_role.zero_()
    assert torch.equal(base(ids, strand_ticks=ticks)["logits"], rt(ids, strand_ticks=ticks)["logits"])
    with torch.no_grad():
        rt.strand_role.normal_(std=0.5)
    out = rt(ids, strand_ticks=ticks)["logits"]
    assert not torch.allclose(out, base(ids, strand_ticks=ticks)["logits"])
    # identical input in every strand: with the links cut, only the embedding and the role tell strands apart
    same = ids.view(2, K, T)[:, :1].expand(2, K, T).reshape(2 * K, T)
    o = rt(same, strand_ticks=ticks)["logits"].view(2, K, T, -1)
    assert not torch.allclose(o[:, 0], o[:, 1])


def test_merge_is_the_mean_at_init_and_a_convex_combination() -> None:
    m = st.StrandMerge(16, K)
    h = torch.randn(2 * K, 5, 16)
    merged, w = m(h)
    assert merged.shape == (2, 5, 16) and w.shape == (2, 5, K)
    assert torch.allclose(merged, h.view(2, K, 5, 16).mean(1), atol=1e-6)
    with torch.no_grad():
        m.down.weight.normal_(std=5.0)
    merged, w = m(h)
    assert torch.allclose(w.sum(-1), torch.ones(2, 5))
    assert float(w.min()) >= 0.1 / K - 1e-6                       # label smoothing floor
    same = h.view(2, K, 5, 16)[:, :1].expand(2, K, 5, 16).reshape(2 * K, 5, 16)
    assert torch.allclose(m(same)[0], same.view(2, K, 5, 16)[:, 0], atol=1e-5)


def test_team_loss_gradients_reach_roles_merge_and_links() -> None:
    rt = _role_team_model().train()
    _arm(rt)
    ids, ticks = _episode()
    h = rt(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
    merged, _ = rt.strand_merge(h)
    logits = torch.nn.functional.linear(merged, rt.get_lm_head_weight())
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                             ids.view(2, K, T)[:, 0, 1:].reshape(-1))
    loss.backward()
    assert rt.strand_role.grad is not None and float(rt.strand_role.grad.abs().sum()) > 0
    assert rt.strand_merge.down.weight.grad is not None and float(rt.strand_merge.down.weight.grad.abs().sum()) > 0
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in rt.strand_links.parameters())


def _delta_model(rank: int = 4, seed: int = 0) -> KotodamaModel:
    torch.manual_seed(seed)
    return KotodamaModel(KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5],
                                             strand_delta_rank=rank)).eval()


def test_strand_deltas_at_zero_change_nothing_and_leave_names() -> None:
    _, base = _models()
    dm = _delta_model()
    dp = dict(dm.named_parameters())
    for name, p in base.named_parameters():
        assert torch.equal(p, dp[name]), name                       # same names, same init
    extra = sorted(n for n in dp if n not in dict(base.named_parameters()))
    assert extra and all(".strand_delta." in n for n in extra)
    assert len(extra) == 2 * 4 * TINY["num_layers"]                 # A and B on o, gate, up, down per layer
    for lin in dm._strand_delta_linears:                             # A starts the same in every strand
        assert torch.equal(lin.strand_delta.A[0], lin.strand_delta.A[1])
    ids, ticks = _episode()
    base.strand_cut = dm.strand_cut = True
    assert torch.equal(base(ids, strand_ticks=ticks)["logits"], dm(ids, strand_ticks=ticks)["logits"])
    assert torch.equal(base(ids)["logits"], dm(ids)["logits"])


def test_strand_deltas_act_per_strand_and_only_in_strand_batches() -> None:
    _, base = _models()
    dm = _delta_model()
    with torch.no_grad():
        for lin in dm._strand_delta_linears:
            lin.strand_delta.B.normal_(std=0.2)
    ids, ticks = _episode()
    dm.strand_cut = True
    same = ids.view(2, K, T)[:, :1].expand(2, K, T).reshape(2 * K, T)
    o = dm(same, strand_ticks=ticks)["logits"].view(2, K, T, -1)
    assert not torch.allclose(o[:, 0], o[:, 1])
    assert torch.equal(dm(ids)["logits"], base(ids)["logits"])          # plain call: the shared weights only
    # strand k's rows use delta k: zeroing delta 1 changes only strand 1's rows
    with torch.no_grad():
        for lin in dm._strand_delta_linears:
            lin.strand_delta.B[1].zero_()
    o2 = dm(same, strand_ticks=ticks)["logits"].view(2, K, T, -1)
    assert torch.equal(o2[:, 0], o[:, 0]) and not torch.allclose(o2[:, 1], o[:, 1])


def test_strand_delta_off_runs_the_strand_batch_without_deltas() -> None:
    dm = _delta_model()
    with torch.no_grad():
        for lin in dm._strand_delta_linears:
            lin.strand_delta.B.normal_(std=0.2)
    ids, ticks = _episode()
    dm.strand_cut = True
    live = dm(ids, strand_ticks=ticks)["logits"]
    dm.strand_delta_off = True
    off = dm(ids, strand_ticks=ticks)["logits"]
    dm.strand_delta_off = False
    with torch.no_grad():
        for lin in dm._strand_delta_linears:
            lin.strand_delta.B.zero_()
    zeroed = dm(ids, strand_ticks=ticks)["logits"]
    assert not torch.allclose(live, off)
    assert torch.equal(off, zeroed)


def test_strand_delta_muon_joint_equals_per_strand_when_strands_agree() -> None:
    from kotodama.training.muon import StrandDeltaMuon
    torch.manual_seed(0)
    g = torch.randn(1, 8, 64)
    for shape_g in (g, g.transpose(1, 2)):                          # rank on rows (A) and on columns (B)
        same = shape_g.expand(K, -1, -1).clone()
        opt = StrandDeltaMuon([torch.nn.Parameter(torch.zeros_like(same))], joint=True)
        j = opt.orthogonalize(same, True, 5)
        s = opt.orthogonalize(same, False, 5)
        assert torch.allclose(j, s, atol=1e-4), float((j - s).abs().max())
        # a small difference between strands: the joint step gives it full size, the per-strand step does not
        diff = same.clone()
        diff[1] += 1e-3 * torch.randn_like(diff[1])
        j2, s2 = opt.orthogonalize(diff, True, 5), opt.orthogonalize(diff, False, 5)
        jd = float((j2[1] - j2[0]).norm() / j2[0].norm())
        sd = float((s2[1] - s2[0]).norm() / s2[0].norm())
        assert jd > 10 * sd, (jd, sd)
        # step size per strand is the per-strand one in both modes (Frobenius √r)
        assert torch.allclose(j2.flatten(1).norm(dim=1), s2.flatten(1).norm(dim=1), rtol=1e-3)
    # mutually orthogonal strands: joint and per-strand agree
    q = torch.linalg.qr(torch.randn(64, 32))[0].T                   # 32 orthonormal rows
    orth = q.view(K + 1, 8, 64)[:K].clone()                          # K strands, rows orthogonal across strands
    opt = StrandDeltaMuon([torch.nn.Parameter(torch.zeros_like(orth))], joint=True)
    assert torch.allclose(opt.orthogonalize(orth, True, 5), opt.orthogonalize(orth, False, 5), atol=2e-2)


def test_strand_delta_muon_step_moves_master_and_param() -> None:
    from kotodama.training.muon import StrandDeltaMuon
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.zeros(K, 4, 32, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p)
    opt = StrandDeltaMuon([p], lr=0.01, joint=True)
    opt.step()
    assert float(p.float().abs().sum()) > 0
    assert opt.state[p]["master"].dtype == torch.float32


def test_diff_link_writes_zero_for_identical_strands_and_reads_differences() -> None:
    torch.manual_seed(0)
    m = KotodamaModel(KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5],
                                          strand_link_mode="diff")).eval()
    _arm(m)
    ids, ticks = _episode()
    same = ids.view(2, K, T)[:, :1].expand(2, K, T).reshape(2 * K, T)
    with torch.no_grad():
        m.strand_embed.zero_()                                   # nothing tells strands apart
    live = m(same, strand_ticks=ticks)["logits"]
    m.strand_cut = True
    cut = m(same, strand_ticks=ticks)["logits"]
    assert torch.allclose(live, cut, atol=1e-5)                  # partner - self = 0: the link writes nothing
    m.strand_cut = False
    with torch.no_grad():
        m.strand_embed.normal_(std=0.5)
    live2 = m(same, strand_ticks=ticks)["logits"]
    m.strand_cut = True
    assert not torch.allclose(live2, m(same, strand_ticks=ticks)["logits"])


# ── the diamond: strands in a middle band, merged mid-stack ──────────────────────────────────────────────────────
DIAMOND = dict(strand_k=K, strand_link_layers=[2, 3], strand_team=True, strand_band_start=2, strand_merge_layer=4)


def test_diamond_config_validation() -> None:
    with pytest.raises(ValueError, match="band"):
        KotodamaModelConfig(**TINY, **{**DIAMOND, "strand_link_layers": [1, 3]})
    with pytest.raises(ValueError, match="strand_team"):
        KotodamaModelConfig(**TINY, **{**DIAMOND, "strand_team": False})
    with pytest.raises(ValueError, match="need strand_k"):
        KotodamaModelConfig(**TINY, strand_merge_layer=4)
    with pytest.raises(ValueError, match="block start"):
        KotodamaModel(KotodamaModelConfig(**TINY, **{**DIAMOND, "strand_merge_layer": 3, "strand_link_layers": [2]}))


def test_diamond_deltas_sit_on_band_layers_only() -> None:
    m = KotodamaModel(KotodamaModelConfig(**TINY, **DIAMOND, strand_delta_rank=4))
    with_delta = {i for i, layer in enumerate(m.layers) if any(hasattr(x, "strand_delta") for x in layer.modules())}
    assert with_delta == {2, 3}


def test_diamond_merge_of_identical_strands_is_the_plain_model() -> None:
    torch.manual_seed(0)
    plain = KotodamaModel(KotodamaModelConfig(**TINY)).eval()
    torch.manual_seed(0)
    m = KotodamaModel(KotodamaModelConfig(**TINY, **DIAMOND, strand_delta_rank=4)).eval()
    with torch.no_grad():
        m.strand_embed.zero_()
    ids = torch.randint(0, TINY["vocab_size"], (2, T))
    x = ids.repeat_interleave(K, 0)
    ticks = torch.zeros_like(x)
    ticks[:, :6] = -1
    out = m(x, strand_ticks=ticks, strand_merge_mid=True, return_hidden=True)
    ref = plain(ids, return_hidden=True)["hidden"]
    assert out["hidden"].shape == ref.shape and out["merge_w"].shape == (2, T, K)
    assert torch.allclose(out["hidden"], ref, atol=1e-5)
    # without the merge, each strand runs the whole stack and equals the plain model too
    per = m(x, strand_ticks=ticks, return_hidden=True)["hidden"]
    assert per.shape == (2 * K, T, TINY["hidden_size"])
    assert torch.allclose(per, ref.repeat_interleave(K, 0), atol=1e-5)


def test_diamond_strand_embedding_enters_at_the_band() -> None:
    m = KotodamaModel(KotodamaModelConfig(**TINY, **DIAMOND)).eval()
    ids = torch.randint(0, TINY["vocab_size"], (1, T)).repeat_interleave(K, 0)
    ticks = torch.zeros_like(ids)
    m.strand_cut = True
    a = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
    assert not torch.allclose(a[0], a[1])           # strands differ (their embeddings, from the band on)
    with torch.no_grad():
        m.strand_embed.zero_()
    b = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
    assert torch.allclose(b[0], b[1], atol=1e-6)


def test_diamond_loss_on_merged_output_reaches_merge_links_and_band_deltas() -> None:
    m = KotodamaModel(KotodamaModelConfig(**TINY, **DIAMOND, strand_delta_rank=4)).train()
    _arm(m)
    ids = torch.randint(0, TINY["vocab_size"], (2, T)).repeat_interleave(K, 0)
    ticks = torch.zeros_like(ids)
    ticks[:, :6] = -1
    out = m(ids, labels=ids, strand_ticks=ticks, strand_merge_mid=True)
    assert out["logits"].shape[0] == 2
    assert out["merge_w"].shape == (2, T, K) and out["merge_w"].requires_grad
    assert m._last_strand_merge_w is None          # no reference to this forward's graph stays on the module
    out["loss"].backward()
    assert m.strand_merge.down.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.strand_links.parameters())
    assert all(lin.strand_delta.B.grad is not None and lin.strand_delta.B.grad.abs().sum() > 0
               for lin in m._strand_delta_linears)


def test_strand_hear_mask_host_hears_others_and_nobody_hears_host() -> None:
    _, m = _models()
    _arm(m)
    ids, ticks = _episode(b=1)
    hear = torch.zeros(K, K)
    hear[0, 1:] = 1.0                                     # host: strand 0 hears 1..K-1; nobody hears anyone else
    m.strand_hear = hear
    base = m(ids, strand_ticks=ticks)["logits"]
    # change a partner's branch text: only the host (who hears it) and the partner itself may change
    ids2 = ids.clone()
    ids2[1, 6:] = (ids2[1, 6:] + 1) % TINY["vocab_size"]
    out = m(ids2, strand_ticks=ticks)["logits"]
    changed = [not torch.allclose(out[r], base[r]) for r in range(K)]
    assert changed[0] and changed[1] and not any(changed[2:])
    # change the host's branch text: nobody else hears it
    ids3 = ids.clone()
    ids3[0, 6:] = (ids3[0, 6:] + 1) % TINY["vocab_size"]
    out3 = m(ids3, strand_ticks=ticks)["logits"]
    assert all(torch.allclose(out3[r], base[r]) for r in range(1, K))
    # the all-ones mask is the same as no mask
    m.strand_hear = torch.ones(K, K)
    full = m(ids, strand_ticks=ticks)["logits"]
    m.strand_hear = None
    assert torch.allclose(full, m(ids, strand_ticks=ticks)["logits"])


def test_diamond_band_embedding_scaled_to_the_state_keeps_its_share() -> None:
    """With "state" the band-start embedding's effect survives a much larger residual state; with "abs" it fades."""
    def effect(scale: str, grow: float) -> float:
        torch.manual_seed(0)
        m = KotodamaModel(KotodamaModelConfig(**TINY, **DIAMOND, strand_band_embed_scale=scale)).eval()
        m.strand_cut = True
        with torch.no_grad():
            m.embed_tokens.weight.mul_(grow)
        ids = torch.randint(0, TINY["vocab_size"], (1, T)).repeat_interleave(K, 0)
        ticks = torch.zeros_like(ids)
        a = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
        with torch.no_grad():
            m.strand_embed.copy_(m.strand_embed.roll(-1, 0))
        b = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
        return float((a - b).norm() / a.norm())
    assert effect("state", 100.0) > 0.3 * effect("state", 1.0)
    assert effect("abs", 100.0) < 0.3 * effect("abs", 1.0)
    with pytest.raises(ValueError):
        KotodamaModelConfig(**TINY, **DIAMOND, strand_band_embed_scale="bogus")
