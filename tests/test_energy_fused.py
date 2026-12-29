"""Fused energy routing (--attn_res_energy_impl fused / fused_block, kotodama.model.energy_fused). CPU: the impl
option, the dispatch (a CPU or unsupported call falls back to the PyTorch op, so a CPU model gives the same output
either way), the per-block terms' math. GPU with Triton: the fused op and the per-block batched op against the
PyTorch op computed in fp64, judged against the bf16 PyTorch op's own error, at σ = 0 and σ ≠ 0, with the damped step
(its step size η carrying gradient), and through torch.compile; a fused_block model against a fused one, with every
training site on the batched path."""

from __future__ import annotations

import pytest
import torch

from kotodama.model import energy_fused as ef
from kotodama.model import energy_route as er
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training import train

BASE = dict(hidden_size=64, num_layers=7, num_attention_heads=4, num_kv_heads=2, head_dim=16,
            intermediate_size=128, vocab_size=199, max_position_embeddings=96, attn_impl="sdpa",
            attn_res=True, attn_res_boundaries=[0, 2, 5], use_liger=False,
            loop_start=1, loop_len=2, loop_times=2, attn_res_energy_steps=2, attn_res_energy_rank=8)


def _model(impl: str, damped: bool = False) -> KotodamaModel:
    torch.manual_seed(20261119)
    m = KotodamaModel(KotodamaModelConfig(**BASE, attn_res_energy_impl=impl, attn_res_energy_damped=damped))
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("res_query") or name.endswith("res_energy_sigma"):
                p.copy_(torch.randn(p.shape, generator=g) * (0.5 if "sigma" in name else 1.0))
    return m


def test_impl_defaults_to_torch_and_is_validated():
    assert KotodamaModelConfig().attn_res_energy_impl == "torch"
    with pytest.raises(ValueError, match="attn_res_energy_impl"):
        KotodamaModelConfig(**BASE, attn_res_energy_impl="triton")


def test_flag_reaches_the_config():
    import sys

    old = sys.argv
    try:
        sys.argv = ["train.py", "--model_size", "proxy"]
        assert train.parse_args().attn_res_energy_impl == "torch"
        sys.argv = ["train.py", "--model_size", "proxy", "--attn_res_energy_impl", "fused"]
        assert train.parse_args().attn_res_energy_impl == "fused"
        sys.argv = ["train.py", "--model_size", "proxy", "--attn_res_energy_impl", "fused_block"]
        assert train.parse_args().attn_res_energy_impl == "fused_block"
    finally:
        sys.argv = old


def test_energy_for_carries_the_impl_and_the_damped_flag():
    for damped in (False, True):
        m = _model("fused", damped)
        U, sigma, steps, impl, cache, flag = m._energy_for(m.layers[2], "attn")
        assert impl == "fused" and steps == 2 and U.shape == (64, 8) and sigma.shape == (8,) and cache is None
        assert flag is damped


def test_cpu_call_falls_back_to_the_torch_op():
    g = torch.Generator().manual_seed(0)
    c, p = torch.randn(3, 2, 8, 64, generator=g), torch.randn(2, 8, 64, generator=g)
    qw, nw = torch.randn(64, generator=g), 1 + 0.1 * torch.randn(64, generator=g)
    U, sigma = torch.randn(64, 8, generator=g) / 8, torch.randn(8, generator=g)
    assert not ef.fused_supported(c, p, U, 2)
    for damped in (False, True):
        assert torch.equal(ef.route_energy_split_fused(c, p, qw, nw, 1e-5, U, sigma, 2, damped),
                           er.route_energy_split(c, p, qw, nw, 1e-5, U, sigma, 2, damped))


@pytest.mark.parametrize("damped", [False, True])
@pytest.mark.parametrize("impl", ["fused", "fused_block"])
def test_cpu_model_is_the_same_with_either_impl(impl, damped):
    ids = torch.randint(3, 199, (2, 24), generator=torch.Generator().manual_seed(3))
    a, b = _model("torch", damped).eval(), _model(impl, damped).eval()
    with torch.no_grad():
        assert torch.equal(a(ids)["logits"], b(ids)["logits"])
    a.train(), b.train()
    assert torch.equal(a(ids, labels=ids)["loss"], b(ids, labels=ids)["loss"])


def test_block_terms_match_autograd_of_the_projection():
    """energy_block_terms (CPU math path): every site's ρ x [nw ⊙ U | qw] and the gradients of a loss on them, against
    fp64 autograd of the same expression on the same bf16 projection; a site whose output is unused gets no
    gradient."""
    g = torch.Generator().manual_seed(11)
    n, BT, D, R, Q = 3, 32, 128, 16, 3
    x = (torch.randn(n, BT, D, generator=g) * 1.3).bfloat16().requires_grad_()
    U = (torch.randn(D, R, generator=g) / D ** 0.5).requires_grad_()
    nws = [(1 + 0.1 * torch.randn(D, generator=g)).requires_grad_() for _ in range(Q)]
    qws = [(0.05 * torch.randn(D, generator=g)).requires_grad_() for _ in range(Q)]
    ups = [torch.randn(n, BT, R + 1, generator=g), None, torch.randn(n, BT, R + 1, generator=g)]
    outs, _dacc = ef.energy_block_terms(x, nws, qws, U, 1e-6)
    sum((o * u).sum() for o, u in zip(outs, ups) if u is not None).backward()
    xr, Ur = x.detach().double().requires_grad_(), U.detach().double().requires_grad_()
    nwr = [w.detach().double().requires_grad_() for w in nws]
    qwr = [w.detach().double().requires_grad_() for w in qws]
    rho = torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + 1e-6)
    loss = 0
    for j in range(Q):
        W = torch.cat([nwr[j][:, None] * Ur, qwr[j][:, None]], 1)
        W = W + (W.detach().bfloat16().double() - W.detach())      # the op's bf16 projection, straight-through
        y = rho * (xr @ W)
        torch.testing.assert_close(outs[j].double(), y.detach(), rtol=1e-5, atol=1e-5)
        if ups[j] is not None:
            loss = loss + (y * ups[j].double()).sum()
    loss.backward()
    assert nws[1].grad is None or nws[1].grad.abs().max() == 0
    for got, want in [(x.grad, xr.grad), (U.grad, Ur.grad), (nws[0].grad, nwr[0].grad), (qws[2].grad, qwr[2].grad)]:
        assert _rel(got, want) < 1e-2, _rel(got, want)


def _gpu_ok() -> bool:
    return torch.cuda.is_available() and ef.AVAILABLE


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


# A damped parity case must route measurably differently from the unit step, well above the parity tolerance floor
# (2e-3): otherwise a fused kernel that ran the unit step would pass it.
DAMPING_GUARD = 2e-2


def _split_inputs(n: int, sigma_scale: float, B: int, T: int, seed: int, D: int = 256, r: int = 32,
                  sigma_sign: float = 0.0) -> tuple[list[torch.Tensor], torch.Tensor]:
    """fp64 CPU inputs of route_energy_split rounded to bf16 values ([committed, partial, qw, nw, U, σ]) and dh.
    sigma_sign 0: σ = sigma_scale · randn; -1: σ = -sigma_scale · |randn| (every σ_j negative)."""
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    sig = rn(r) * sigma_scale if sigma_sign == 0 else sigma_sign * sigma_scale * rn(r).abs()
    vals = [rn(n, B, T, D), rn(B, T, D), rn(D) * (0.3 / D ** 0.5), 1 + 0.1 * rn(D), rn(D, r) * D ** -0.5, sig]
    return [v.to(torch.bfloat16).double() for v in vals], rn(B, T, D)


def _unit_vs_damped(vals: list[torch.Tensor], steps: int = 2) -> float:
    """The relative difference of the fp64 unit-step and damped routes on route_energy_split inputs."""
    args = (*vals[:4], 1e-5, vals[4], vals[5], steps)
    return _rel(er.route_energy_split(*args), er.route_energy_split(*args, damped=True))


@pytest.mark.skipif(not _gpu_ok(), reason="needs CUDA + Triton")
@pytest.mark.parametrize("damped", [False, True])
@pytest.mark.parametrize("n,sigma_scale,B,T", [(1, 0.0, 2, 128), (3, 0.0, 2, 128), (3, 0.3, 2, 128), (5, 0.3, 2, 128),
                                               # BT = 6912 and 26624: token counts whose BT // n_chunks is not a
                                               # multiple of the dx kernel's BLOCK_T (an out-of-bounds read before)
                                               (3, 0.3, 256, 27), (3, 0.3, 16, 1664),
                                               # BT = 8384 = 64 x 131: 88 chunks of 96 tokens, the last one 32 tokens
                                               # long (its other BLOCK_T steps are masked out)
                                               (3, 0.3, 64, 131)])
def test_fused_matches_the_torch_op_within_its_own_error(n, sigma_scale, B, T, damped):
    dev = torch.device("cuda")
    vals64, dh = _split_inputs(n, sigma_scale, B, T, seed=100 * n + int(10 * sigma_scale))
    if damped and sigma_scale > 0:             # a negative sigma damps the step: the damped route is not the unit one
        assert _unit_vs_damped(vals64) > DAMPING_GUARD
    bf = [v.to(dev, torch.bfloat16) for v in vals64]
    dh = dh.to(dev)

    def run(fn, leaves, grad):
        xs = [t.detach().clone().requires_grad_() for t in leaves]
        h = fn(xs[0], xs[1], xs[2], xs[3], 1e-5, xs[4], xs[5], 2, damped)
        h.backward(grad.to(h.dtype))
        return [h.detach()] + [x.grad for x in xs]

    truth = run(er.route_energy_split, [v.double() for v in bf], dh.double())
    ref = run(er.route_energy_split, bf, dh.to(torch.bfloat16))
    assert ef.fused_supported(bf[0], bf[1], bf[4], 2)
    fused = run(ef.route_energy_split_fused, bf, dh.to(torch.bfloat16))
    for i, (f, r_, t) in enumerate(zip(fused, ref, truth)):
        if t.norm() == 0:                      # dnw / dU at σ = 0
            assert f.double().norm() < 1e-6, i
            continue
        assert _rel(f, t) <= max(1.5 * _rel(r_, t), 2e-3), (i, _rel(f, t), _rel(r_, t))


@pytest.mark.skipif(not _gpu_ok(), reason="needs CUDA + Triton")
@pytest.mark.parametrize("impl", ["fused", "fused_block"])
def test_fused_damped_backward_carries_the_step_size_gradient(impl, monkeypatch):
    """Every σ_j negative and L > 1 on every token, 2 steps: the fused gradients equal autograd of the torch op (η
    carrying gradient) within the bf16 floor, and the gradients with η detached are far outside that bound, so the
    kernel's η terms are what makes the match."""
    dev = torch.device("cuda")
    steps = 2
    vals64, dh = _split_inputs(3, 1.0, 2, 128, seed=4242, sigma_sign=-1.0)
    _rho, lf, P = er.source_terms(torch.cat([vals64[0], vals64[1][None]]), vals64[2], vals64[3], 1e-5, vals64[4])
    span = P.amax(0) - P.amin(0)
    assert float((0.25 * (-vals64[5] * span * span).sum(-1)).min()) > 1.0
    assert _unit_vs_damped(vals64, steps) > DAMPING_GUARD
    bf = [v.to(dev, torch.bfloat16) for v in vals64]

    def run(fn, leaves, grad):
        xs = [t.detach().clone().requires_grad_() for t in leaves]
        h = fn(*xs[:4], 1e-5, xs[4], xs[5], steps, True)
        h.backward(grad.to(dev, h.dtype))
        return [h.detach()] + [x.grad for x in xs]

    def cached(c, p, qw, nw, eps, U, sig, k, damped):
        caches, dacc = ef.energy_block_terms(c, [nw], [qw], U, eps)
        return ef.route_energy_cached(c, p, caches[0], dacc, qw, nw, eps, U, sig, k, damped)

    truth = run(er.route_energy_split, [v.double() for v in bf], dh.double())
    ref = run(er.route_energy_split, bf, dh.to(torch.bfloat16))
    got = run(ef.route_energy_split_fused if impl == "fused" else cached, bf, dh.to(torch.bfloat16))
    eta = er._damped_eta
    monkeypatch.setattr(er, "_damped_eta", lambda *a: eta(*a).detach())
    detached = run(er.route_energy_split, [v.double() for v in bf], dh.double())
    for i, (f, r_, t, d) in enumerate(zip(got, ref, truth, detached)):
        bound = max(1.5 * _rel(r_, t), 2e-3)
        assert _rel(f, t) <= bound, (i, _rel(f, t), _rel(r_, t))
        if i in (5, 6):                        # dU, dσ: the η term moves them by far more than the bf16 floor
            assert _rel(d, t) > 5 * bound, (i, _rel(d, t), bound)


def _block_inputs(n: int, sigma_scale: float, Q: int, D: int = 256, B: int = 2, T: int = 128, r: int = 32) -> tuple:
    """bf16 CPU inputs of a block of Q sites: committed (n, B, T, D), U, per site [partial, qw, nw, σ], and fp64 dh
    per site."""
    g = torch.Generator().manual_seed(300 * n + Q + int(10 * sigma_scale))
    rn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    committed, Uv = rn(n, B, T, D).bfloat16(), (rn(D, r) * D ** -0.5).bfloat16()
    sites = [[rn(B, T, D).bfloat16(), (rn(D) * (0.3 / D ** 0.5)).bfloat16(), (1 + 0.1 * rn(D)).bfloat16(),
              (rn(r) * sigma_scale).bfloat16()] for _ in range(Q)]
    return committed, Uv, sites, [rn(B, T, D) for _ in range(Q)]


@pytest.mark.skipif(not _gpu_ok(), reason="needs CUDA + Triton")
@pytest.mark.parametrize("damped", [False, True])
@pytest.mark.parametrize("n,sigma_scale,Q", [(1, 0.3, 2), (3, 0.0, 3), (3, 0.3, 3), (6, 0.3, 4)])
def test_block_batched_matches_the_torch_op_within_its_own_error(n, sigma_scale, Q, damped):
    """energy_block_terms + route_energy_cached over Q sites (own partial, qw, norm weight, σ; shared committed and U)
    against the PyTorch op per site in fp64: every site's h and the block's gradients."""
    dev = torch.device("cuda")
    committed, Uv, sites, dhs = _block_inputs(n, sigma_scale, Q)
    if damped and sigma_scale > 0:             # every site routes measurably differently from the unit step
        for p, qw, nw, sig in sites:
            assert _unit_vs_damped([committed.double(), p.double(), qw.double(), nw.double(), Uv.double(),
                                    sig.double()]) > DAMPING_GUARD
    committed, Uv = committed.to(dev), Uv.to(dev)
    sites = [[t.to(dev) for t in site] for site in sites]
    dhs = [d.to(dev) for d in dhs]

    def run(batched: bool, dtype=None):
        cv = lambda t: (t if dtype is None else t.to(dtype)).detach().clone().requires_grad_()
        c, U = cv(committed), cv(Uv)
        lv = [[cv(t) for t in site] for site in sites]
        if batched:
            caches, dacc = ef.energy_block_terms(c, [s[2] for s in lv], [s[1] for s in lv], U, 1e-5)
            hs = [ef.route_energy_cached(c, p, caches[j], dacc, qw, nw, 1e-5, U, sig, 2, damped)
                  for j, (p, qw, nw, sig) in enumerate(lv)]
        else:
            hs = [er.route_energy_split(c, p, qw, nw, 1e-5, U, sig, 2, damped) for p, qw, nw, sig in lv]
        torch.autograd.backward(hs, grad_tensors=[d.to(h.dtype) for d, h in zip(dhs, hs)])
        return ([torch.cat([h.detach().flatten() for h in hs]), c.grad, U.grad]
                + [torch.cat([s[i].grad.flatten() for s in lv]) for i in range(4)])

    truth, ref, got = run(False, torch.float64), run(False), run(True)
    for i, (f, r_, t) in enumerate(zip(got, ref, truth)):
        if t.norm() == 0:                      # dnw / dU at σ = 0
            assert f.double().norm() < 1e-6, i
            continue
        assert _rel(f, t) <= max(1.5 * _rel(r_, t), 2e-3), (i, _rel(f, t), _rel(r_, t))


GPU_BASE = dict(BASE, hidden_size=128, head_dim=32, intermediate_size=256, attn_res_energy_rank=16)


@pytest.mark.skipif(not _gpu_ok(), reason="needs CUDA + Triton")
@pytest.mark.parametrize("damped", [False, True])
@pytest.mark.parametrize("regions", [False, True])
def test_fused_block_model_is_within_the_bf16_floor_and_never_routes_per_site(regions, damped, monkeypatch):
    """A fused_block model in training (bf16, CUDA): its loss and routing gradients against the torch impl in fp64,
    within 1.5x the error floor of the bf16 torch and fused models; U trained; every site with committed sources routes
    from its block cache (the per-site fused op raises if a site skips it)."""
    ids = torch.randint(3, 199, (2, 32), generator=torch.Generator().manual_seed(9)).cuda()

    def run(impl: str, dtype: torch.dtype, with_regions: bool):
        torch.manual_seed(20261128)
        m = KotodamaModel(KotodamaModelConfig(**GPU_BASE, attn_res_energy_impl=impl, attn_res_energy_damped=damped))
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for name, p in m.named_parameters():
                if name.endswith("res_query") or name.endswith("res_energy_sigma"):
                    p.copy_(torch.randn(p.shape, generator=g) * (0.5 if "sigma" in name else 1.0))
        m = m.cuda().to(dtype).train()
        if with_regions:
            m.compile_regions(scope="layer")
        loss = m(ids, labels=ids)["loss"]
        loss.backward()
        return loss.detach().double(), {n: p.grad.double() for n, p in m.named_parameters()
                                        if p.grad is not None and ("energy" in n or "_res_" in n)}

    truth = run("torch", torch.float64, False)
    floors = [run("torch", torch.bfloat16, False), run("fused", torch.bfloat16, regions)]

    def per_site(*a, **k):
        raise AssertionError("a fused_block training site routed without its block cache")

    monkeypatch.setattr(ef, "route_energy_split_fused", per_site)
    l_block, g_block = run("fused_block", torch.bfloat16, regions)
    assert g_block["attn_res_energy_U"].abs().sum() > 0
    assert g_block.keys() == truth[1].keys()
    floor_l = max(abs(float(f[0] - truth[0])) for f in floors)
    assert abs(float(l_block - truth[0])) <= max(1.5 * floor_l, 1e-3), (float(l_block), float(truth[0]), floor_l)
    for n, t in truth[1].items():
        floor = max(_rel(f[1][n], t) for f in floors)
        assert _rel(g_block[n], t) <= max(1.5 * floor, 1e-2), (n, _rel(g_block[n], t), floor)


@pytest.mark.skipif(not _gpu_ok(), reason="needs CUDA + Triton")
@pytest.mark.parametrize("damped", [False, True])
def test_fused_runs_under_torch_compile(damped):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(5)
    D, B, T, r = 256, 1, 128, 32
    bf = lambda *s, sc=1.0: (torch.randn(*s, device=dev, generator=g) * sc).to(torch.bfloat16)
    leaves = [bf(2, B, T, D).requires_grad_(), bf(B, T, D).requires_grad_(), bf(D, sc=0.02).requires_grad_(),
              (1 + 0.1 * bf(D)).requires_grad_(), bf(D, r, sc=D ** -0.5).requires_grad_(), bf(r, sc=0.3).requires_grad_()]
    eager = ef.route_energy_split_fused(leaves[0], leaves[1], leaves[2], leaves[3], 1e-5, leaves[4], leaves[5], 2, damped)
    comp = torch.compile(ef.route_energy_split_fused, fullgraph=True)(
        leaves[0], leaves[1], leaves[2], leaves[3], 1e-5, leaves[4], leaves[5], 2, damped)
    assert torch.equal(eager, comp)
    comp.float().sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad.float()).all() for x in leaves)


def test_layer_scope_regions_route_with_energy():
    """compile_regions(scope="layer") (and FSDP2's layer scope, which runs the same regions) routes every site with
    energy: same loss and same energy/query gradients as the eager per-sublayer path, and U receives a gradient
    (a region that dropped the energy tuple would route with the plain router and leave U without one)."""
    ids = torch.randint(3, 199, (2, 24), generator=torch.Generator().manual_seed(3))

    def run(regions: bool):
        m = _model("torch").train()
        if regions:
            m.compile_regions(scope="layer")
        loss = m(ids, labels=ids)["loss"]
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters()
                 if p.grad is not None and ("energy" in n or "res_query" in n)}
        return loss.detach(), grads

    l_eager, g_eager = run(False)
    l_region, g_region = run(True)
    assert "attn_res_energy_U" in g_region and g_region["attn_res_energy_U"].abs().sum() > 0
    torch.testing.assert_close(l_region, l_eager, rtol=1e-4, atol=1e-5)
    assert g_region.keys() == g_eager.keys()
    for n in g_eager:
        torch.testing.assert_close(g_region[n], g_eager[n], rtol=2e-3, atol=1e-5, msg=n)


def test_layer_scope_regions_train_every_sigma():
    """From σ = 0 (the init), one optimizer step under layer-scope regions moves every trainable σ (train's
    frozen_energy_sigmas finds none): a partial skip, some in-region sites without the energy, would leave theirs at 0."""
    ids = torch.randint(3, 199, (2, 24), generator=torch.Generator().manual_seed(4))
    torch.manual_seed(20261119)
    m = KotodamaModel(KotodamaModelConfig(**BASE)).train()
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("res_query"):
                p.copy_(torch.randn(p.shape, generator=g))
    assert train.frozen_energy_sigmas(m)            # every σ starts at 0
    m.compile_regions(scope="layer")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    m(ids, labels=ids)["loss"].backward()
    opt.step()
    assert train.frozen_energy_sigmas(m) == []


@pytest.mark.skipif(not _gpu_ok(), reason="needs CUDA + Triton")
@pytest.mark.parametrize("partial_first", [False, True])
@pytest.mark.parametrize("sigma_scale", [0., .3])
def test_cached_block_restarts_the_mixture_gradient_on_each_reverse_pass(partial_first, sigma_scale):
    """A retained graph can be differentiated twice, even if the first request prunes the block's backward."""
    n = 3
    committed, Uv, sites, dhs = _block_inputs(n, sigma_scale, 3)
    if sigma_scale == 0:
        for _, q, _, _ in sites:
            q.zero_()
    c = committed.cuda().requires_grad_()
    U = Uv.cuda()
    params = [[p.cuda().requires_grad_() for p in site] for site in sites]
    upstream = [v.cuda().bfloat16() for v in dhs]

    def forward():
        caches, acc = ef.energy_block_terms(c, [s[2] for s in params], [s[1] for s in params], U, 1e-5)
        return [ef.route_energy_cached(c, p, caches[i], acc, q, nw, 1e-5, U, sigma, 2)
                for i, (p, q, nw, sigma) in enumerate(params)]

    expected, = torch.autograd.grad(forward(), c, upstream)
    assert expected.float().norm() > 0
    saved = forward()
    if partial_first:
        torch.autograd.grad(saved[0], params[0][3], upstream[0], retain_graph=True)
    else:
        first, = torch.autograd.grad(saved, c, upstream, retain_graph=True)
        assert torch.equal(first, expected)
    again, = torch.autograd.grad(saved, c, upstream, retain_graph=True)
    assert torch.equal(again, expected)
    last, = torch.autograd.grad(saved, c, [-delta for delta in upstream])
    assert torch.equal(last, -expected)


def test_mixture_task_on_cpu_matches_fresh_graphs():
    """Real block backward with two CPU hooks supplying the mixture writes made by the CUDA site kernel."""
    c = torch.ones(3, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    zero = torch.zeros(32)
    U = torch.zeros(32, 16)

    def forward():
        parts, acc = ef.energy_block_terms(c, [zero, zero], [zero, zero], U, 1e-5)
        # Write to the same storage with a separate version counter, like the untracked Triton writes.
        view = torch.empty(0, dtype=acc.dtype).set_(acc)
        def write(grad):
            if grad is not None:
                if ef._restart_accumulator(acc.detach()):
                    view.zero_()
                view.add_(grad[..., :1] / 4)
            return grad
        for p in parts:
            p.register_hook(write)
        return parts[0].sum() + 2 * parts[1].sum()

    first, = torch.autograd.grad(forward(), c)
    second, = torch.autograd.grad(forward(), c)
    assert torch.equal(first, torch.full_like(c, .75))
    loss = forward()
    a, = torch.autograd.grad(loss, c, retain_graph=True)
    b, = torch.autograd.grad(loss, c)
    assert torch.equal(first, a) and torch.equal(second, b)


@pytest.mark.parametrize("value", [None, "unknown", True, -1])
def test_block_refuses_invalid_autograd_task_identity(monkeypatch, value):
    if value is None:
        monkeypatch.delattr(torch._C, "_current_graph_task_id", raising=False)
    else:
        monkeypatch.setattr(torch._C, "_current_graph_task_id", lambda: value, raising=False)
    with pytest.raises(RuntimeError, match="graph task"):
        ef._restart_accumulator(torch.zeros(2))
