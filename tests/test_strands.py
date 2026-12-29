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


def test_strand_delta_muon_resume_keeps_fp32_state_and_matches_the_uninterrupted_run() -> None:
    import copy

    from kotodama.training.muon import StrandDeltaMuon
    torch.manual_seed(0)
    grads = [torch.randn(K, 4, 32) for _ in range(6)]

    def run(opt, p, gs):
        for g in gs:
            p.grad = g.to(p.dtype)
            opt.step()

    p_ref = torch.nn.Parameter(torch.zeros(K, 4, 32, dtype=torch.bfloat16))
    ref = StrandDeltaMuon([p_ref], lr=0.01, weight_decay=0.01, joint=True)
    run(ref, p_ref, grads)
    p = torch.nn.Parameter(torch.zeros(K, 4, 32, dtype=torch.bfloat16))
    first = StrandDeltaMuon([p], lr=0.01, weight_decay=0.01, joint=True)
    run(first, p, grads[:3])
    saved = copy.deepcopy(first.state_dict())
    resumed = StrandDeltaMuon([p], lr=0.01, weight_decay=0.01, joint=True)
    resumed.load_state_dict(saved)
    st = resumed.state[p]
    assert st["master"].dtype == torch.float32 and st["momentum_buffer"].dtype == torch.float32
    assert torch.equal(st["master"], first.state[p]["master"])
    run(resumed, p, grads[3:])
    assert torch.equal(resumed.state[p]["master"], ref.state[p_ref]["master"])
    assert torch.equal(p, p_ref)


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


# ── adding strands: the partner table, the merge's present mask, the grow ───────────────────────────────────────
PAD_TICK = 2**30


def _trained_like(cfg: KotodamaModelConfig, seed: int = 0) -> KotodamaModel:
    """A strand model with every strand part away from its init (links armed, deltas, roles and merge non-zero)."""
    torch.manual_seed(seed)
    m = KotodamaModel(cfg).eval()
    _arm(m)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for lin in m._strand_delta_linears:
            lin.strand_delta.B.copy_(torch.randn(lin.strand_delta.B.shape, generator=g) * 0.05)
        if cfg.strand_role_bias:
            m.strand_role.copy_(torch.randn(m.strand_role.shape, generator=g) * 0.1)
        if cfg.strand_team:
            m.strand_merge.down.weight.copy_(torch.randn(m.strand_merge.down.weight.shape, generator=g) * 0.5)
    return m


def _grown(m: KotodamaModel, new_partners: list[list[int]], n_new: int = 1) -> KotodamaModel:
    import dataclasses
    cfg, state = st.grow_strands(dataclasses.asdict(m.config), m.state_dict(), new_partners, n_new=n_new)
    g = KotodamaModel(KotodamaModelConfig(**cfg)).eval()
    g.load_state_dict(state)          # strict: every tensor has its place
    return g


def _with_blank(ids: torch.Tensor, ticks: torch.Tensor, k: int, n_new: int = 1):
    """Episodes of K strands -> episodes of K + n_new, the new strands' rows blank (no valid token)."""
    b, t = ids.shape[0] // k, ids.shape[1]
    ids2 = torch.cat([ids.view(b, k, t), ids.new_zeros(b, n_new, t)], 1).reshape(-1, t)
    ticks2 = torch.cat([ticks.view(b, k, t), ticks.new_full((b, n_new, t), PAD_TICK)], 1).reshape(-1, t)
    valid = torch.cat([torch.ones(b, k, t, dtype=torch.bool), torch.zeros(b, n_new, t, dtype=torch.bool)], 1)
    return ids2, ticks2, valid.reshape(-1, t)


def _old_rows(h: torch.Tensor, k: int, n_new: int = 1) -> torch.Tensor:
    return h.view(-1, k + n_new, *h.shape[1:])[:, :k].reshape(-1, *h.shape[1:])


def test_explicit_default_partner_table_is_the_offsets() -> None:
    _, m = _models()
    _arm(m)
    cfg = KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5],
                              strand_partners=st.default_partner_table(3, K))
    t = KotodamaModel(cfg).eval()
    t.load_state_dict(m.state_dict())
    ids, ticks = _episode()
    assert torch.equal(m(ids, strand_ticks=ticks)["logits"], t(ids, strand_ticks=ticks)["logits"])
    x = torch.randn(2 * K, 5)
    for off in (1, 2):
        assert torch.equal(st.roll_strands(x, K, off), st.gather_strands(x, K, tuple((j + off) % K for j in range(K))))


def test_partner_table_validation_and_minus_one_hears_nobody() -> None:
    with pytest.raises(ValueError, match="other than"):
        KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5], strand_partners=[[0, 2, 0]] * 3)
    with pytest.raises(ValueError, match="rows"):
        KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5], strand_partners=[[1, 2, 0]])
    with pytest.raises(ValueError, match="need strand_k"):
        KotodamaModelConfig(**TINY, strand_k_grown=1)
    table = [[-1, 2, 0], [-1, 2, 0], [-1, 2, 0]]       # strand 0 hears nobody
    cfg = KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5], strand_partners=table)
    m = KotodamaModel(cfg).eval()
    _arm(m)
    ids, ticks = _episode(b=1)
    live = m(ids, strand_ticks=ticks)["logits"]
    m.strand_cut = True
    cut = m(ids, strand_ticks=ticks)["logits"]
    assert torch.equal(live[0], cut[0]) and not torch.allclose(live[1], cut[1])


def test_merge_over_present_strands_is_the_smaller_merge() -> None:
    torch.manual_seed(0)
    big = st.StrandMerge(16, 5)
    small = st.StrandMerge(16, 3)
    with torch.no_grad():
        big.down.weight.normal_()
        p = [0, 2, 3]
        small.up.weight.copy_(torch.cat([big.up.weight[:, j * 16:(j + 1) * 16] for j in p], 1))
        small.down.weight.copy_(big.down.weight[p])
    h = torch.randn(2 * 5, 7, 16)
    merged, w = big(h, present=p)
    ref, w_ref = small(h.view(2, 5, 7, 16)[:, p].reshape(-1, 7, 16))
    assert torch.equal(merged, ref) and torch.equal(w[..., p], w_ref)
    assert torch.equal(w[..., [1, 4]], torch.zeros_like(w[..., [1, 4]]))
    assert torch.equal(big.combine(w, h, present=p), merged)
    big.present = p
    assert torch.equal(big(h)[0], merged)
    assert torch.equal(big(h, present=list(range(5)))[0], st.StrandMerge.forward(big, h, present=list(range(5)))[0])


def test_building_a_strands_model_leaves_the_global_rngs_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The strand parts' init seeds the CPU generator inside a fork: no CUDA reseed (which would fix every later GPU
    sample), and the strand init the same on every build."""
    calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: calls.append(seed))
    torch.manual_seed(7)
    a = KotodamaModel(KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5]))
    torch.manual_seed(8)
    b = KotodamaModel(KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5]))
    assert calls == [7, 8], calls                               # only the test's own seeds reached CUDA
    assert torch.equal(a.strand_embed, b.strand_embed)          # the strand parts' own stream
    assert all(torch.equal(x, y) for x, y in zip(a.strand_links.parameters(), b.strand_links.parameters()))
    assert not torch.equal(a.embed_tokens.weight, b.embed_tokens.weight)   # the trunk follows the caller's seed


def test_merge_mix_fixes_the_weights() -> None:
    torch.manual_seed(0)
    m = st.StrandMerge(16, 4)
    with torch.no_grad():
        m.down.weight.normal_()
    h = torch.randn(2 * 4, 5, 16)
    m.mix = [2.0, 0.0, 2.0, 0.0]                               # normalised: half self 0, half self 2, everywhere
    merged, w = m(h)
    assert torch.equal(w, torch.tensor([.5, 0., .5, 0.]).expand(2, 5, 4))
    hk = h.view(2, 4, 5, 16)
    assert torch.allclose(merged, .5 * hk[:, 0] + .5 * hk[:, 2])
    assert torch.equal(m.combine(w, h), merged)
    m.mix = torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 3.]])   # one mix per episode
    merged, _ = m(h)
    assert torch.equal(merged[0], hk[0, 0]) and torch.equal(merged[1], hk[1, 3])
    m.present = [0, 3]                                          # a mix inside the present strands is fine
    assert torch.equal(m(h)[0], merged)
    m.mix = [1., 1., 0., 0.]
    with pytest.raises(ValueError, match="not present"):
        m(h)
    m.present = None
    for bad in ([1., -1., 0., 0.], [0., 0., 0., 0.], [1., 1.], [[1., 0., 0., 0.]] * 3, [float("nan"), 1., 0., 0.]):
        m.mix = bad
        with pytest.raises(ValueError):
            m(h)
    m.mix = None                                                # back to the learned weights
    assert not torch.equal(m(h)[1][0, 0], torch.full((4,), .25))


def test_one_hot_mix_merges_into_that_self() -> None:
    """With the band ending at the merge, a mix all on self j gives exactly self j run on its own row."""
    cfg = KotodamaModelConfig(**TINY, **DIAMOND, strand_delta_rank=4)
    m = _trained_like(cfg)
    ids, ticks = _episode()
    sep = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"].view(-1, K, T, TINY["hidden_size"])
    for j in range(K):
        m.strand_merge.mix = [float(i == j) for i in range(K)]
        o = m(ids, strand_ticks=ticks, strand_merge_mid=True, return_hidden=True)
        assert torch.allclose(o["hidden"], sep[:, j], atol=1e-5), f"self {j}: {(o['hidden'] - sep[:, j]).abs().max()}"
        assert torch.equal(o["merge_w"][..., j], torch.ones_like(o["merge_w"][..., j]))
    m.strand_merge.mix = [1.0, 1.0, 0.0]
    half = m(ids, strand_ticks=ticks, strand_merge_mid=True, return_hidden=True)["hidden"]
    assert not torch.allclose(half, sep[:, 0]) and not torch.allclose(half, sep[:, 1])


@pytest.mark.parametrize("diamond", [False, True])
def test_grown_model_leaves_the_old_strands_bit_identical(diamond: bool) -> None:
    extra = dict(DIAMOND) if diamond else dict(strand_k=K, strand_link_layers=[1, 3, 5])
    cfg = KotodamaModelConfig(**TINY, **extra, strand_role_bias=True, strand_delta_rank=4)
    m = _trained_like(cfg)
    n_sites = len(cfg.strand_link_layers)
    g = _grown(m, [[n % K] for n in range(n_sites)])       # the newcomer reads old strands; nobody reads it
    assert g.config.strand_k == K + 1 and g.config.strand_k_grown == 1
    assert g.config.strand_partners[0][:K] == st.default_partner_table(n_sites, K)[0]
    ids, ticks = _episode()
    ids2, ticks2, valid2 = _with_blank(ids, ticks, K)
    for cut in (False, True):
        m.strand_cut = g.strand_cut = cut
        a = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
        b = g(ids2, strand_ticks=ticks2, strand_valid=valid2, return_hidden=True)["hidden"]
        assert torch.equal(a, _old_rows(b, K)), f"cut={cut}: max |diff| {(a - _old_rows(b, K)).abs().max()}"
    if diamond:
        m.strand_cut = g.strand_cut = False
        g.strand_merge.present = list(range(K))
        a = m(ids, strand_ticks=ticks, strand_merge_mid=True, return_hidden=True)
        b = g(ids2, strand_ticks=ticks2, strand_valid=valid2, strand_merge_mid=True, return_hidden=True)
        assert torch.equal(a["hidden"], b["hidden"])
        assert torch.equal(a["merge_w"], b["merge_w"][..., :K]) and torch.equal(b["merge_w"][..., K], 0 * b["merge_w"][..., K])


def test_newcomer_hears_its_partners_and_trains_in_its_own_tensors() -> None:
    cfg = KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5], strand_role_bias=True,
                              strand_delta_rank=4)
    m = _trained_like(cfg)
    g = _grown(m, [[0], [1], [2]])
    names = {n for n, _ in g.named_parameters()}
    assert {"strand_embed_grow", "strand_role_grow"} <= names
    assert all(lin.strand_delta.A_grow.shape[0] == 1 and lin.strand_delta.A.shape[0] == K for lin in g._strand_delta_linears)
    ids, ticks = _episode(b=1)
    ids2, ticks2, _ = _with_blank(ids, ticks, K)
    ids2[K] = ids[0]                                        # the newcomer gets real text
    ticks2[K] = ticks[0]
    base = g(ids2, strand_ticks=ticks2, return_hidden=True)["hidden"]
    other = ids2.clone()
    other[0, 6:] = (other[0, 6:] + 1) % TINY["vocab_size"]  # strand 0 (whom it reads at site 0) says something else
    moved = g(other, strand_ticks=ticks2, return_hidden=True)["hidden"]
    assert not torch.allclose(base[K], moved[K])             # the newcomer hears it
    own = ids2.clone()
    own[K, 6:] = (own[K, 6:] + 3) % TINY["vocab_size"]       # the newcomer's own text changes: nobody else hears it
    out = g(own, strand_ticks=ticks2, return_hidden=True)["hidden"]
    assert torch.equal(out[:K], base[:K])
    g.train()
    loss = g(ids2, strand_ticks=ticks2, return_hidden=True)["hidden"][K].pow(2).mean()
    loss.backward()
    assert g.strand_embed_grow.grad.abs().sum() > 0 and g.strand_role_grow.grad.abs().sum() > 0
    assert all(lin.strand_delta.B_grow.grad.abs().sum() > 0 for lin in g._strand_delta_linears)


def test_grow_twice_folds_the_first_grow_into_the_base() -> None:
    cfg = KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5], strand_role_bias=True,
                              strand_delta_rank=4)
    m = _trained_like(cfg)
    g1 = _grown(m, [[0], [1], [2]])
    g2 = _grown(g1, [[3], [K], [0]])
    assert g2.config.strand_k == K + 2 and g2.config.strand_k_grown == 1
    assert g2.strand_embed.shape[0] == K + 1 and torch.equal(g2.strand_embed[:K], m.strand_embed)
    assert torch.equal(g2.strand_embed[K], g1.strand_embed_grow[0])
    ids, ticks = _episode(b=1)
    ids2, ticks2, valid2 = _with_blank(ids, ticks, K, n_new=2)
    a = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
    b = g2(ids2, strand_ticks=ticks2, strand_valid=valid2, return_hidden=True)["hidden"]
    assert torch.equal(a, _old_rows(b, K, n_new=2))


def test_extra_delta_starts_as_a_no_op_and_trains_on_its_own() -> None:
    """A second per-strand delta beside a trained first one: bit-identical at load (B = 0), and its own tensors take
    the gradient (a late phase can train it with the first delta frozen)."""
    cfg = KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5], strand_delta_rank=4)
    m = _trained_like(cfg)
    import dataclasses
    x = KotodamaModel(dataclasses.replace(cfg, strand_delta_extra_rank=8)).eval()
    missing, unexpected = x.load_state_dict(m.state_dict(), strict=False)
    assert not unexpected and missing and all(".strand_delta_extra." in k for k in missing)
    _arm(x)
    ids, ticks = _episode()
    for cut in (False, True):
        m.strand_cut = x.strand_cut = cut
        assert torch.equal(m(ids, strand_ticks=ticks)["logits"], x(ids, strand_ticks=ticks)["logits"])
    x.train()
    for n, p in x.named_parameters():
        p.requires_grad_(".strand_delta_extra." in n)
    x(ids, labels=ids, strand_ticks=ticks)["loss"].backward()
    assert all(lin.strand_delta_extra.B.grad.abs().sum() > 0 for lin in x._strand_delta_linears)
    assert all(lin.strand_delta.B.grad is None for lin in x._strand_delta_linears)
    with pytest.raises(ValueError, match="strand_delta_rank"):
        KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5], strand_delta_extra_rank=4)


# ── band feedback: latent feedback that stays inside the strand band ────────────────────────────────────────────────
def _band_fb_model(seed: int = 0) -> KotodamaModel:
    torch.manual_seed(seed)
    return KotodamaModel(KotodamaModelConfig(**TINY, **DIAMOND, strand_delta_rank=4, strand_band_feedback=True)).eval()


def test_band_feedback_at_zero_is_bit_identical_and_validated() -> None:
    torch.manual_seed(0)
    ref = KotodamaModel(KotodamaModelConfig(**TINY, **DIAMOND, strand_delta_rank=4)).eval()
    m = _band_fb_model()
    m.load_state_dict(ref.state_dict(), strict=False)
    _arm(ref); _arm(m)
    ids, ticks = _episode()
    for mid in (False, True):
        a = ref(ids, strand_ticks=ticks, strand_merge_mid=mid, return_hidden=True)["hidden"]
        b = m(ids, strand_ticks=ticks, strand_merge_mid=mid, feedback_passes=2, return_hidden=True)["hidden"]
        assert torch.equal(a, b)
    assert m._band_end_state is None
    plain = torch.randint(0, TINY["vocab_size"], (2, T))
    assert torch.equal(ref(plain)["logits"], m(plain, feedback_passes=2)["logits"])   # plain: one pass
    with pytest.raises(ValueError, match="diamond"):
        KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5], strand_band_feedback=True)


def test_band_feedback_stays_in_the_band_and_in_the_strand() -> None:
    """With the fusion live: pass 2 changes nothing below the band; each strand's input reads its own band end only;
    and position t reads t-1 (position 0 is untouched)."""
    m = _band_fb_model()
    _arm(m)
    m.strand_cut = True                                       # links cut: strands couple only through feedback
    with torch.no_grad():
        m.band_feedback_fusion.weight.normal_(std=0.05)
    ids, ticks = _episode(b=1)
    cap: dict[str, torch.Tensor] = {}
    h = m.layers[1].attn.o_proj.register_forward_hook(lambda mod, inp, out: cap.__setitem__("below", out))
    one = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
    below1 = cap["below"].clone()
    two = m(ids, strand_ticks=ticks, feedback_passes=2, return_hidden=True)["hidden"]
    below2 = cap["below"].clone()
    h.remove()
    assert torch.equal(below1, below2)                        # layers below the band: identical on both passes
    assert not torch.allclose(one, two)                       # the band reads its carried state
    assert torch.equal(one[:, 0], two[:, 0])                  # position 0 has no t-1
    # a strand's pass-2 output depends on its own text only (links cut): change strand 1's text, others stay put
    ids2 = ids.clone()
    ids2[1, 8:] = (ids2[1, 8:] + 1) % TINY["vocab_size"]
    three = m(ids2, strand_ticks=ticks, feedback_passes=2, return_hidden=True)["hidden"]
    assert all(torch.equal(three[r], two[r]) for r in range(K) if r != 1)


def test_band_feedback_trains_the_fusion_with_the_mid_merge() -> None:
    m = _band_fb_model().train()
    _arm(m)
    with torch.no_grad():
        m.band_feedback_fusion.weight.normal_(std=0.02)
    ids, ticks = _episode()
    out = m(ids, labels=ids, strand_ticks=ticks, strand_merge_mid=True, feedback_passes=2)
    out["loss"].backward()
    assert m.band_feedback_fusion.weight.grad is not None and m.band_feedback_fusion.weight.grad.abs().sum() > 0
    assert m._band_end_state is None and m._last_strand_merge_w is None


# ── the joint link: every reader attends over all K-1 partners in one softmax ──

def _joint_models(seed: int = 0) -> KotodamaModel:
    torch.manual_seed(seed)
    return KotodamaModel(KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5],
                                             strand_link_partners="all")).eval()


def _joint_link(seed: int = 3) -> "st.StrandLink":
    torch.manual_seed(seed)
    link = st.StrandLink(64, 2, 32, partners="all", k=K).eval()   # eval: r_ema stays as set
    link.r_ema.fill_(1.0)
    with torch.no_grad():
        link.trunk_k.normal_(0, 1.0)
        link.null_k.normal_(0, 1.0)
        link.src_k.normal_(0, 1.0)
    return link


def test_joint_link_config_validation_and_default_unchanged() -> None:
    with pytest.raises(ValueError, match="strand_link_partners"):
        KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1], strand_link_partners="some")
    with pytest.raises(ValueError, match="no strand_partners"):
        KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1], strand_link_partners="all",
                            strand_partners=[[1, 2, 0]])
    with pytest.raises(ValueError, match="no strand_partners"):
        KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1], strand_link_partners="all",
                            strand_link_mode="diff")
    _, m = _models()
    torch.manual_seed(0)
    one = KotodamaModel(KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5],
                                            strand_link_partners="one")).eval()
    one.load_state_dict(m.state_dict())
    _arm(m), _arm(one)
    ids, ticks = _episode()
    assert torch.equal(m(ids, strand_ticks=ticks)["logits"], one(ids, strand_ticks=ticks)["logits"])
    assert not any(n.endswith("src_k") for n in m.state_dict())


@pytest.mark.parametrize("off", [1, 2])
def test_joint_link_hearing_one_source_is_the_one_partner_link(off: int) -> None:
    """With src_k at zero and each reader hearing only the partner at ``off``, the joint link is the one-partner link."""
    joint = _joint_link()
    with torch.no_grad():
        joint.src_k.zero_()
    one = st.StrandLink(64, 2, 32).eval()
    one.load_state_dict({n: v for n, v in joint.state_dict().items() if n != "src_k"})
    hear = torch.zeros(K, K)
    for j in range(K):
        hear[j, (j + off) % K] = 1.0
    joint.hear = hear
    _, ticks = _episode(b=2)
    valid = torch.ones_like(ticks, dtype=torch.bool)
    valid[1, -3:] = False
    state = torch.randn(2 * K, T, 64, dtype=torch.float64)       # float64: the two sums differ only in rounding
    joint.double(), one.double()
    with torch.no_grad():
        torch.testing.assert_close(joint(state, ticks, valid, K, 0, impl="sdpa"),
                                   one(state, ticks, valid, K, off, impl="sdpa"), atol=1e-12, rtol=1e-10)


def test_joint_link_blank_partners_and_cut_write_zero() -> None:
    link = _joint_link()
    _, ticks = _episode(b=1)
    valid = torch.ones_like(ticks, dtype=torch.bool)
    valid[1:] = False                                     # strand 0's partners are blank: only the null slot is left
    with torch.no_grad():
        out = link(torch.randn(K, T, 64), ticks, valid, K, 0, impl="sdpa")
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    m = _joint_models()
    _arm(m)
    ids, ticks = _episode()
    live = m(ids, strand_ticks=ticks)["logits"]
    m.strand_cut = True
    cut = m(ids, strand_ticks=ticks)["logits"]
    m.strand_cut = False
    assert not torch.allclose(live, cut)
    with torch.no_grad():
        for link_ in m.strand_links.values():
            link_.alpha.zero_()
    assert torch.equal(m(ids, strand_ticks=ticks)["logits"], cut)


@pytest.mark.parametrize("seed", [0, 1])
def test_joint_link_causal_in_ticks_and_positions(seed: int) -> None:
    m = _joint_models(seed)
    _arm(m)
    with torch.no_grad():
        for link in m.strand_links.values():
            link.src_k.normal_(0, 1.0)
    ids, ticks = _episode(b=1, seed=seed + 5)
    base = _logits(m, ids, ticks)
    g = torch.Generator().manual_seed(seed)
    live_from: set[tuple[int, int]] = set()
    for _ in range(16):
        r = int(torch.randint(0, K, (1,), generator=g))
        p = int(torch.randint(0, T, (1,), generator=g))
        ids2 = ids.clone()
        ids2[r, p] = (ids2[r, p] + 1) % TINY["vocab_size"]
        out = _logits(m, ids2, ticks)
        t_src = ticks[r, p]
        for k in range(K):
            for q in range(T):
                sees = q >= p if k == r else bool(t_src < ticks[k, q] or (t_src == ticks[k, q] and p <= q))
                changed = not torch.allclose(out[k, q], base[k, q], atol=1e-6, rtol=0)
                if not sees:
                    assert not changed, f"strand {k} pos {q} saw strand {r} pos {p}"
                elif k != r and changed:
                    live_from.add((k, r))
    assert len(live_from) >= 4, f"cross-strand influence only for {sorted(live_from)}: not every partner is read"


def test_joint_link_hearing_masks_one_source_per_reader() -> None:
    """Every (reader, source) pair at one link: with that pair masked, changing the source's states leaves the reader's
    write alone while every other reader of it moves. A key mask that leaked across partner blocks fails here."""
    link = _joint_link()
    _, ticks = _episode(b=2)
    valid = torch.ones_like(ticks, dtype=torch.bool)
    state = torch.randn(2 * K, T, 64)
    for r in range(K):
        for s in range(K):
            if r == s:
                continue
            state2 = state.clone()
            state2[s::K, 6:] += torch.randn(2, T - 6, 64)
            hear = torch.ones(K, K)
            hear[r, s] = 0.0
            link.hear = hear
            with torch.no_grad():
                a, b = link(state, ticks, valid, K, 0), link(state2, ticks, valid, K, 0)
            for j in range(K):
                if j == r:
                    assert torch.equal(a[j::K], b[j::K]), f"reader {r} heard masked source {s}"
                elif j != s:
                    assert not torch.allclose(a[j::K], b[j::K]), f"reader {j} does not hear source {s}"
    link.hear = None


def test_joint_link_model_hearing_nobody_hears_a_source() -> None:
    m = _joint_models()
    _arm(m)
    ids, ticks = _episode(b=1)
    for s in range(K):
        ids2 = ids.clone()
        ids2[s, 6:] = (ids2[s, 6:] + 1) % TINY["vocab_size"]
        hear = torch.ones(K, K)
        hear[:, s] = 0.0
        m.strand_hear = hear
        a, b = m(ids, strand_ticks=ticks)["logits"], m(ids2, strand_ticks=ticks)["logits"]
        assert all(torch.equal(a[r], b[r]) for r in range(K) if r != s), f"someone heard masked source {s}"
        m.strand_hear = None
        a, b = m(ids, strand_ticks=ticks)["logits"], m(ids2, strand_ticks=ticks)["logits"]
        assert all(not torch.allclose(a[r], b[r]) for r in range(K) if r != s)
    m.strand_hear = torch.ones(K, K)
    full = m(ids, strand_ticks=ticks)["logits"]
    m.strand_hear = None
    assert torch.equal(full, m(ids, strand_ticks=ticks)["logits"])


def test_joint_link_gradients_reach_src_k_and_every_map() -> None:
    m = _joint_models()
    m.train()
    ids, ticks = _episode()
    m(ids, labels=ids, strand_ticks=ticks)["loss"].backward()
    link = m.strand_links["3"]
    for name, p in (("src_k", link.src_k), ("q", link.q.weight), ("k", link.k.weight), ("v", link.v.weight),
                    ("o", link.o.weight), ("gate", link.gate.weight), ("alpha", link.alpha)):
        assert p.grad is not None and p.grad.abs().max().item() > 0, name


def test_joint_link_flex_matches_sdpa(monkeypatch: pytest.MonkeyPatch) -> None:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    monkeypatch.setattr(st, "_FLEX", (flex_attention, create_block_mask))   # eager flex on CPU
    link = _joint_link()
    _, ticks = _episode(b=2)
    valid = torch.ones_like(ticks, dtype=torch.bool)
    valid[1, -3:] = False
    valid[5, 4:9] = False
    state = torch.randn(2 * K, T, 64)
    hear = torch.ones(K, K)
    hear[2, 0] = 0.0
    for h in (None, hear):
        link.hear = h
        with torch.no_grad():
            ref = link(state, ticks, valid, K, 0, impl="sdpa")
            got = link(state, ticks, valid, K, 0, impl="flex")
            shared = link(state, ticks, valid, K, 0, impl="flex", block_mask=st.joint_block_mask(ticks, valid, K, h))
        torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(shared, ref, atol=2e-5, rtol=2e-4)


def test_joint_link_grow_leaves_the_old_strands_unchanged() -> None:
    cfg = KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5], strand_link_partners="all",
                              strand_role_bias=True, strand_delta_rank=4)
    m = _trained_like(cfg)
    with torch.no_grad():
        for link in m.strand_links.values():
            link.src_k.normal_(0, 1.0)
    g = _grown(m, [[0]] * 3)
    assert g.config.strand_partners is None and g.strand_links["1"].src_k.shape[0] == K + 1
    assert torch.equal(g.strand_links["1"].src_k[:K], m.strand_links["1"].src_k)
    ids, ticks = _episode()
    ids2, ticks2, valid2 = _with_blank(ids, ticks, K)
    a = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
    b = g(ids2, strand_ticks=ticks2, strand_valid=valid2, return_hidden=True)["hidden"]
    # the blank newcomer's keys are masked out; the old readers' softmax only gains -inf entries
    torch.testing.assert_close(_old_rows(b, K), a, atol=1e-5, rtol=1e-5)


def test_joint_link_value_zero_keeps_weights_and_removes_one_source_term() -> None:
    link = _joint_link()
    link.record_mass = True
    _, ticks = _episode(b=2)
    valid = torch.ones_like(ticks, dtype=torch.bool)
    state = torch.randn(2 * K, T, 64)
    with torch.no_grad():
        full = link(state, ticks, valid, K, 0)
        mass = link.last_mass
        tot = mass["by_source"].sum(-1) + mass["null"]
        torch.testing.assert_close(tot, torch.ones_like(tot))
        own = torch.arange(2 * K) % K
        assert torch.equal(mass["by_source"][torch.arange(2 * K), :, :, own], torch.zeros(2 * K, 2, T))
        for s in range(K):
            link.value_off = [s]
            off_s = link(state, ticks, valid, K, 0)
            assert torch.equal(link.last_mass["by_source"], mass["by_source"])   # weights bit-identical
            link.value_off = [j for j in range(K) if j != s]
            only_s = link(state, ticks, valid, K, 0)
            torch.testing.assert_close(off_s + only_s, full, atol=1e-6, rtol=1e-5)  # the write is linear in values
            assert not torch.allclose(off_s, full)
        link.value_off = list(range(K))
        assert torch.equal(link(state, ticks, valid, K, 0), torch.zeros_like(full))
        link.value_off, link.record_mass = None, False
        torch.testing.assert_close(link(state, ticks, valid, K, 0, impl="sdpa"), full, atol=1e-6, rtol=1e-5)


def test_joint_link_hook_sees_the_reader_state_first() -> None:
    m = _joint_models()
    _arm(m)
    seen: list[torch.Tensor] = []
    h = m.strand_links["3"].register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
    ids, ticks = _episode()
    m(ids, strand_ticks=ticks)
    h.remove()
    assert len(seen) == 1 and seen[0].shape == (2 * K, T, TINY["hidden_size"])


def test_joint_link_value_mask_removes_one_readers_direct_read_only() -> None:
    """value_mask[r, s] = 0 zeroes source s's values for reader r alone: r's write changes, every other reader's write
    and every attention weight stay bit-identical, and r's write is linear in its direct reads."""
    link = _joint_link()
    link.record_mass = True
    _, ticks = _episode(b=2)
    valid = torch.ones_like(ticks, dtype=torch.bool)
    state = torch.randn(2 * K, T, 64)
    with torch.no_grad():
        full = link(state, ticks, valid, K, 0)
        mass = link.last_mass["by_source"]
        for r in range(K):
            for s in range(K):
                if r == s:
                    continue
                vm = torch.ones(K, K)
                vm[r, s] = 0.0
                link.value_mask = vm
                out = link(state, ticks, valid, K, 0)
                assert torch.equal(link.last_mass["by_source"], mass)
                for j in range(K):
                    same = torch.equal(out[j::K], full[j::K])
                    assert same == (j != r), f"reader {j}, mask ({r}, {s})"
                only = torch.zeros(K, K)
                only[r, s] = 1.0
                link.value_mask = only
                direct = link(state, ticks, valid, K, 0)
                torch.testing.assert_close(out[r::K] + direct[r::K], full[r::K], atol=1e-6, rtol=1e-5)
        link.value_mask = None


def test_strand_500m_shape_and_cuts_scale_strand_250m() -> None:
    """strand-500m is ~522M tied, and its config's AttnRes cuts are strand-250m's scaled by depth (40/32, rounded),
    so the band start and the merge (8 and 24 at 32 layers) still sit on cuts at 10 and 30."""
    from pathlib import Path

    import yaml

    from kotodama import presets
    from kotodama.model.llama import KotodamaModelConfig

    n = KotodamaModelConfig(**presets.shape("strand-500m")).param_count()
    assert 0.50e9 < n < 0.54e9
    root = Path(__file__).resolve().parents[1] / "configs"
    cuts = {}
    for name in ("strand-250m", "strand-500m"):
        cfg = yaml.safe_load((root / f"{name}.yaml").read_text())
        assert cfg["model_size"] == name
        cuts[name] = [int(x) for x in str(cfg["attn_res_boundaries"]).split(",")]
    small_layers = presets.shape("strand-250m")["num_layers"]
    big_layers = presets.shape("strand-500m")["num_layers"]
    assert cuts["strand-500m"] == [int(c * big_layers / small_layers + 0.5) for c in cuts["strand-250m"]]
    assert {10, 30} <= set(cuts["strand-500m"])
