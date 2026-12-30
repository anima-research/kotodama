"""Energy routing (kotodama.model.energy_route) on a tiny looped AttnRes model.

Gates: at sigma = 0 an energy-routed model is the default model (same init, same logits); the iteration's fixed point is a
stationary point of the energy; the closed-form gradient is autograd's; gradients reach sigma at once and U after
sigma moves; U trains with AdamW, not Muon; the first boundary site's unused sigma is frozen; the eval loader infers
the energy fields from a checkpoint and refuses a mismatch; the capture walker refuses an energy-routed model; the
eval routing weights carry the energy and log the TV distance from the one-softmax weights.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

import pytest
import torch

from kotodama.model import energy_route as er
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

BASE = dict(hidden_size=64, num_layers=7, num_attention_heads=4, num_kv_heads=2, head_dim=16,
            intermediate_size=128, vocab_size=199, max_position_embeddings=96, attn_impl="sdpa",
            attn_res=True, attn_res_boundaries=[0, 2, 5], use_liger=False,
            loop_start=1, loop_len=2, loop_times=2)
ENERGY = dict(attn_res_energy_steps=2, attn_res_energy_rank=8)


def _model(seed: int = 20261118, **kw) -> KotodamaModel:
    torch.manual_seed(seed)
    return KotodamaModel(KotodamaModelConfig(**BASE, **kw))


def _queries_nonzero(m: KotodamaModel, seed: int = 7) -> None:
    """Routing queries start at 0 (uniform routing); give them values so routing is non-trivial."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("res_query"):
                p.copy_(torch.randn(p.shape, generator=g))


@pytest.fixture(scope="module")
def ids() -> torch.Tensor:
    torch.manual_seed(3)
    return torch.randint(3, 199, (2, 24), dtype=torch.long)


def test_sigma_zero_is_the_default_model(ids):
    base, en = _model(), _model(**ENERGY)
    sb, se = base.state_dict(), en.state_dict()
    for k, v in sb.items():                       # same init for every shared weight (U has its own generator)
        assert torch.equal(v, se[k]), k
    _queries_nonzero(base); _queries_nonzero(en)
    for mode in ("train", "eval"):
        getattr(base, mode)(); getattr(en, mode)()
        with torch.no_grad():
            lb, le = base(ids)["logits"], en(ids)["logits"]
        torch.testing.assert_close(le, lb, atol=1e-5, rtol=1e-5)


def test_energy_changes_routing_when_sigma_moves(ids):
    a, b = _model(**ENERGY), _model(**ENERGY)
    _queries_nonzero(a); _queries_nonzero(b)
    with torch.no_grad():
        for name, p in b.named_parameters():
            if name.endswith("res_energy_sigma") and p.requires_grad:
                p.fill_(2.0)
    a.eval(); b.eval()
    with torch.no_grad():
        assert not torch.allclose(a(ids)["logits"], b(ids)["logits"], atol=1e-4)


def test_fixed_point_is_stationary():
    g = torch.Generator().manual_seed(0)
    S, N, r = 5, 11, 4
    logits = torch.randn(S, N, generator=g, dtype=torch.float64)
    logits[4, :3] = float("-inf")                 # an inactive source on some tokens
    P = torch.randn(S, N, r, generator=g, dtype=torch.float64)
    sigma = 0.2 * torch.randn(r, generator=g, dtype=torch.float64)
    a, _ = er.energy_weights(logits, P, sigma, steps=300)
    grad = er.energy_grad(a, logits, P, sigma)
    active = torch.isfinite(logits)
    # Stationary on the simplex: the gradient is constant across the active sources of each token
    for t in range(N):
        gt = grad[active[:, t], t]
        assert (gt - gt.mean()).abs().max() < 1e-9
    assert torch.all(a[~active] == 0)


def test_closed_form_gradient_matches_autograd():
    g = torch.Generator().manual_seed(1)
    S, N, r = 4, 6, 3
    logits = torch.randn(S, N, generator=g, dtype=torch.float64)
    P = torch.randn(S, N, r, generator=g, dtype=torch.float64)
    sigma = torch.randn(r, generator=g, dtype=torch.float64)
    a = torch.softmax(torch.randn(S, N, generator=g, dtype=torch.float64), 0).requires_grad_(True)
    er.energy(a, logits, P, sigma).sum().backward()
    torch.testing.assert_close(a.grad, er.energy_grad(a.detach(), logits, P, sigma))


def test_steps_zero_is_softmax():
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(3, 5, generator=g)
    P = torch.randn(3, 5, 4, generator=g)
    a, a0 = er.energy_weights(logits, P, torch.ones(4), steps=0)
    torch.testing.assert_close(a, torch.softmax(logits, 0))
    torch.testing.assert_close(a0, a)


def test_split_router_matches_stacked():
    g = torch.Generator().manual_seed(4)
    committed, partial = torch.randn(3, 2, 5, 16, generator=g), torch.randn(2, 5, 16, generator=g)
    qw, nw, U = torch.randn(16, generator=g), 1 + 0.1 * torch.randn(16, generator=g), torch.randn(16, 4, generator=g)
    sigma = torch.randn(4, generator=g)
    h_split = er.route_energy_split(committed, partial, qw, nw, 1e-6, U, sigma, 2)
    h_stack = er.route_energy(torch.cat([committed, partial.unsqueeze(0)]), qw, nw, 1e-6, U, sigma, 2)[0]
    torch.testing.assert_close(h_split, h_stack, atol=1e-5, rtol=1e-5)


def test_gradients_reach_sigma_then_u(ids):
    m = _model(**ENERGY); _queries_nonzero(m); m.train()
    m(ids, labels=ids)["loss"].backward()
    sig_grads = [p.grad for n, p in m.named_parameters() if n.endswith("res_energy_sigma") and p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in sig_grads)
    # At sigma = 0, U has no effect, so no gradient; once sigma moves, it does
    assert m.attn_res_energy_U.grad is None or m.attn_res_energy_U.grad.abs().sum() == 0
    m.zero_grad(set_to_none=True)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("res_energy_sigma") and p.requires_grad:
                p.fill_(0.5)
    m(ids, labels=ids)["loss"].backward()
    assert m.attn_res_energy_U.grad is not None and m.attn_res_energy_U.grad.abs().sum() > 0


def test_first_boundary_sigma_frozen():
    m = _model(**ENERGY)
    assert not m.layers[0].attn_res_energy_sigma.requires_grad
    assert m.layers[0].mlp_res_energy_sigma.requires_grad and m.final_res_energy_sigma.requires_grad


def test_u_trains_with_adamw_not_muon():
    from kotodama.training.muon import build_hybrid_optimizer
    m = _model(**ENERGY)
    muon_opt, adamw_opt = build_hybrid_optimizer(m, muon_lr=0.02, adamw_lr=1e-3)
    muon_ids = {id(p) for g in muon_opt.param_groups for p in g["params"]}
    adamw_ids = {id(p) for g in adamw_opt.param_groups for p in g["params"]}
    assert id(m.attn_res_energy_U) in adamw_ids and id(m.attn_res_energy_U) not in muon_ids
    for n, p in m.named_parameters():
        if "res_energy_sigma" in n and p.requires_grad:
            assert id(p) in adamw_ids, n


def test_loader_infers_and_refuses(tmp_path):
    from kotodama.eval.model_loader import attn_res_geometry, load_model
    m = _model(**ENERGY)
    state = m.state_dict()
    geo = attn_res_geometry({"attn_res": True, "attn_res_boundaries": [0, 2, 5]}, state, {}, None)
    assert geo["attn_res_energy_steps"] == 2 and geo["attn_res_energy_rank"] == 8
    # A checkpoint without the energy keys loaded into an energy model: refused, not silently dropped
    plain = {k: v for k, v in state.items() if "res_energy" not in k}
    path = tmp_path / "plain.pt"
    torch.save({"model": plain}, path)
    with pytest.raises(ValueError, match="energy-routing keys"):
        load_model(path, config_section="proxy", device="cpu",
                   attn_res_config={"attn_res": True, "attn_res_boundaries": [0, 2, 5],
                                    "attn_res_energy_steps": 2, "attn_res_energy_rank": 8},
                   overrides={k: v for k, v in BASE.items() if k not in ("attn_res", "attn_res_boundaries")})


def test_capture_refuses(ids):
    from kotodama.model.capture import instrumented_forward
    m = _model(**ENERGY); m.eval()
    with pytest.raises(NotImplementedError, match="energy"):
        instrumented_forward(m, ids)


def test_eval_alphas_log_tv(ids):
    m = _model(**ENERGY); _queries_nonzero(m)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("res_energy_sigma") and p.requires_grad:
                p.fill_(3.0)
    m.eval(); m._energy_tv = []
    with torch.no_grad():
        m(ids)
    assert len(m._energy_tv) > 0
    assert all(tv.shape == ids.shape for _site, tv in m._energy_tv)
    assert max(float(tv.mean()) for _site, tv in m._energy_tv) > 0


def test_energy_telemetry(ids):
    from kotodama.training.train import EnergyTelemetry
    m = _model(**ENERGY); _queries_nonzero(m)
    tel = EnergyTelemetry(m)
    out0 = tel(m, 1)
    assert out0["energy/sigma_abs_mean"] == 0 and out0["energy/sigma_update_ratio"] == 0 and out0["energy/u_drift"] == 0
    assert "energy/sigma_abs/final" in out0 and "energy/sigma_abs/layer_0/mlp" in out0
    assert "energy/sigma_abs/layer_0/attn" not in out0          # frozen (never used), not logged
    with torch.no_grad():
        m.layers[1].attn_res_energy_sigma.fill_(0.5)
        m.attn_res_energy_U.add_(0.1)
    out1 = tel(m, 2)
    assert out1["energy/sigma_abs/layer_1/attn"] == pytest.approx(0.5)
    assert out1["energy/sigma_step_abs_mean"] > 0 and out1["energy/sigma_update_ratio"] > 0 and out1["energy/u_drift"] > 0


def test_projection_drift_distinguishes_launch_from_initial_weights(tmp_path):
    from kotodama import ckpt
    from kotodama.training.train import EnergyTelemetry

    model = _model(**ENERGY)
    origin = model.attn_res_energy_U.detach().clone()
    monitor = EnergyTelemetry(model)
    with torch.no_grad():
        model.attn_res_energy_U.add_(0.1)
    prior = monitor(model, 1)
    assert prior["energy/u_drift_traj"] == prior["energy/u_drift"] > 0
    saved = tmp_path / "saved.pt"
    torch.save({"step": 12, "model": model.state_dict(), **monitor.checkpoint_fields()}, saved)
    state = torch.load(saved, weights_only=True)
    copy = _model(seed=9, **ENERGY)
    copy.load_state_dict(state["model"])
    resumed = EnergyTelemetry(copy, checkpoint=state)
    restored = resumed(copy, 1)
    assert restored["energy/u_drift"] == 0
    assert restored["energy/u_drift_traj"] == prior["energy/u_drift_traj"]
    with torch.no_grad():
        copy.attn_res_energy_U.add_(0.2)
    truth = (copy.attn_res_energy_U - origin).norm() / origin.norm()
    assert resumed(copy, 2)["energy/u_drift_traj"] == pytest.approx(truth.item())
    # A full-state child inherits the original projection. A weight-only start has its own.
    again = EnergyTelemetry(copy, checkpoint=resumed.checkpoint_fields())
    assert again(copy, 1)["energy/u_drift_traj"] == pytest.approx(truth.item())
    stripped = ckpt.load(ckpt.strip(saved, tmp_path / "weights.pt"))
    assert monitor.checkpoint_fields().keys().isdisjoint(stripped)
    assert EnergyTelemetry(copy)(copy, 1)["energy/u_drift_traj"] == 0


def test_projection_origin_missing_does_not_restart_the_history(caplog):
    from kotodama.training.train import EnergyTelemetry

    model = _model(**ENERGY)
    monitor = EnergyTelemetry(model, checkpoint={"step": 12})
    assert monitor.checkpoint_fields() == {}
    assert "energy/u_drift_traj" not in monitor(model, 1)
    assert "energy/u_drift_traj" in caplog.text
    assert "energy/u_drift" in monitor(model, 1)


def test_projection_origin_is_isolated_and_checked_across_ranks(monkeypatch):
    from kotodama.training import train

    model = _model(**ENERGY)
    first = train.EnergyTelemetry(model)
    snapshot = first.checkpoint_fields()
    reference, = snapshot.values()
    assert reference.device.type == "cpu" and reference.dtype == torch.float32
    reference.fill_(3.)
    assert not torch.equal(reference, next(iter(first.checkpoint_fields().values())))
    other = train.EnergyTelemetry(model, checkpoint=snapshot)
    reference.zero_()
    assert next(iter(other.checkpoint_fields().values())).eq(3.).all()
    monkeypatch.setattr(train, "_reports", lambda x: [x, "different"])
    with pytest.raises(ValueError, match="energy projection"):
        train.EnergyTelemetry(model, checkpoint=first.checkpoint_fields())


@pytest.mark.parametrize("damage", ["shape", "empty", "precision", "nonfinite", "not_tensor"])
def test_projection_origin_refuses_bad_metadata(damage):
    from kotodama.training.train import EnergyTelemetry

    model = _model(**ENERGY)
    fields = EnergyTelemetry(model).checkpoint_fields()
    name, = fields
    origin = fields[name]
    bad = {"shape": origin.flatten(), "empty": None, "precision": origin.bfloat16(),
           "nonfinite": torch.full_like(origin, float("inf")), "not_tensor": [1]}[damage]
    with pytest.raises(ValueError, match="energy projection"):
        EnergyTelemetry(model, checkpoint={name: bad})


class _StubTok:
    """Just what the induction batch needs: special ids and no eos (the tiny model's vocab is 199)."""
    all_special_ids = [0]
    eos_token_id = None

    def __len__(self) -> int:
        return 199


def test_inloop_energy_suite(tmp_path):
    from kotodama.training.inloop import InloopConfig, InloopEvaluator
    m = _model(**ENERGY); _queries_nonzero(m)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("res_energy_sigma") and p.requires_grad:
                p.fill_(2.0)
    m.train()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    cfg = InloopConfig(suites=["energy"], max_batch_tokens=64, induction_n_seqs=4, induction_len=16)
    ev = InloopEvaluator(cfg, out_dir=tmp_path, rank=0, world_size=1, device=torch.device("cpu"),
                         max_seq_len=96, vocab_size=199, tokenizer=_StubTok())
    out = ev.run(0, m)
    assert out is not None and out["inloop/errors"] == 0
    for k in ("induction_gain_normalized", "loss_first", "loss_second"):
        assert out[f"inloop/energy/{k}_delta"] == pytest.approx(out[f"inloop/energy/{k}_on"] - out[f"inloop/energy/{k}_off"])
    assert out["inloop/energy/loss_second_delta"] != 0                    # sigma = 2 changes the routing
    assert out["inloop/energy/tv_first_mean"] > 0 and out["inloop/energy/tv_second_mean"] > 0
    assert any(k.startswith("inloop/energy/tv_second/layer_") for k in out)
    assert m.training and m.config.attn_res_energy_steps == 2 and getattr(m, "_energy_tv", None) is None
    for k, v in m.state_dict().items():                                    # eval only: no weight moved
        assert torch.equal(v, before[k]), k


def test_inloop_energy_suite_refuses_plain_model(tmp_path):
    from kotodama.training.inloop import InloopConfig, InloopEvaluator
    m = _model(); m.train()
    cfg = InloopConfig(suites=["energy"], max_batch_tokens=64, induction_n_seqs=4, induction_len=16)
    ev = InloopEvaluator(cfg, out_dir=tmp_path, rank=0, world_size=1, device=torch.device("cpu"),
                         max_seq_len=96, vocab_size=199, tokenizer=_StubTok())
    out = ev.run(0, m)
    assert out is not None and out["inloop/errors"] == 1                    # reported, not raised


def test_frozen_energy_sigmas_flags_a_dead_energy_path(ids):
    """The fail-fast guard: sigmas still exactly zero after optimizer steps mean no forward path routed with the
    energy. A real energy forward moves them on the first AdamW step; a forward that skips the energy leaves them."""
    from kotodama.training.train import frozen_energy_sigmas
    m = _model(**ENERGY); _queries_nonzero(m); m.train()
    n_sig = sum(1 for n, p in m.named_parameters() if n.endswith("res_energy_sigma") and p.requires_grad)
    assert n_sig > 0 and len(frozen_energy_sigmas(m)) == n_sig          # at init, every sigma is zero
    opt = torch.optim.AdamW([p for n, p in m.named_parameters() if "res_energy" in n], lr=1e-3, weight_decay=0.0)
    m(ids, labels=ids)["loss"].backward(); opt.step()
    assert frozen_energy_sigmas(m) == []                                 # the energy path trains every sigma
    with torch.no_grad():                                                # one site that skipped the energy
        name, p = next((n, p) for n, p in m.named_parameters() if n.endswith("mlp_res_energy_sigma") and p.requires_grad)
        p.zero_()
    assert frozen_energy_sigmas(m) == [name]
    dead = _model(**ENERGY); _queries_nonzero(dead); dead.train()
    dead.config.attn_res_energy_steps = 0                                # a forward that routes without the energy
    opt = torch.optim.AdamW([p for n, p in dead.named_parameters() if "res_energy" in n], lr=1e-3, weight_decay=0.0)
    dead(ids, labels=ids)["loss"].backward(); opt.step()
    assert len(frozen_energy_sigmas(dead)) == n_sig


def _negative_sigma_site():
    g = torch.Generator().manual_seed(21)
    S, N, r = 6, 24, 8
    logits = torch.randn(S, N, generator=g, dtype=torch.float64)
    logits[5, :6] = float("-inf")                 # an inactive source on some tokens
    P = torch.randn(S, N, r, generator=g, dtype=torch.float64)
    sigma = -2.0 * (0.5 + torch.rand(r, generator=g, dtype=torch.float64))
    return logits, P, sigma


def test_damped_step_descends_where_the_unit_step_overshoots():
    logits, P, sigma = _negative_sigma_site()

    def energies(damped: bool) -> torch.Tensor:
        return torch.stack([er.energy(er.energy_weights(logits, P, sigma, k, damped)[0], logits, P, sigma)
                            for k in range(13)])

    unit, damped = energies(False), energies(True)
    assert (unit[1:] - unit[:-1]).max() > 1.0                     # the unit step raises E on negative sigma
    assert (damped[1:] - damped[:-1]).max() <= 0                  # the damped step lowers it at every step, every token
    a, _ = er.energy_weights(logits, P, sigma, 400, damped=True)
    grad = er.energy_grad(a, logits, P, sigma)
    active = torch.isfinite(logits)
    for t in range(logits.shape[1]):                              # and converges to a stationary point
        gt = grad[active[:, t], t]
        assert (gt - gt.mean()).abs().max() < 1e-4


def test_damped_is_the_unit_step_without_negative_sigma():
    g = torch.Generator().manual_seed(99)
    S, N, r = 5, 10, 4
    logits = torch.randn(S, N, generator=g)
    logits[4, :2] = float("-inf")
    P = torch.randn(S, N, r, generator=g)
    for sigma in (torch.tensor([0.0, 0.5, 2.0, 5.0]), torch.zeros(r)):
        for steps in (0, 1, 5):
            for got, want in zip(er.energy_weights(logits, P, sigma, steps, damped=True),
                                 er.energy_weights(logits, P, sigma, steps)):
                assert torch.equal(got, want)


def test_damped_has_no_host_sync():
    """A host read (``.item()``, ``bool(tensor)``) on a meta tensor raises, so a pass shows the damped step reads no
    values on the host, which is what keeps it inside torch.compile graphs and CUDA graphs."""
    logits, P, sigma = (t.float().to("meta") for t in _negative_sigma_site())
    a, a0 = er.energy_weights(logits, P, sigma, 3, damped=True)
    assert a.shape == a0.shape == logits.shape
    h = er.route_energy_split(torch.empty(3, 2, 4, 16, device="meta"), torch.empty(2, 4, 16, device="meta"),
                              torch.empty(16, device="meta"), torch.empty(16, device="meta"), 1e-6,
                              torch.empty(16, 4, device="meta"), torch.empty(4, device="meta"), 2, damped=True)
    assert h.shape == (2, 4, 16)


def test_damped_gradient_is_finite_and_carries_eta():
    logits, P, sigma = _negative_sigma_site()
    P, sigma = P.clone().requires_grad_(), sigma.clone().requires_grad_()
    logits_in = logits.clone().requires_grad_()
    a, _ = er.energy_weights(logits_in, P, sigma, 3, damped=True)       # includes -inf logits
    (a * torch.arange(6, dtype=torch.float64)[:, None]).sum().backward()
    for t in (logits_in.grad, P.grad, sigma.grad):
        assert torch.isfinite(t).all() and t.abs().sum() > 0

    def carried(P_, sigma_, steps):
        """The same damped steps written out, eta a differentiable function of P and sigma."""
        span = P_.amax(0) - P_.amin(0)
        eta = (1.0 / (0.25 * ((-sigma_).clamp_min(0) * span * span).sum(-1)).clamp_min(1.0)).unsqueeze(0)
        la = torch.log_softmax(logits_c, 0)
        a_ = la.exp()
        for _ in range(steps):
            shift = (P_ * (sigma_ * (a_.unsqueeze(-1) * P_).sum(0)).unsqueeze(0)).sum(-1)
            la = torch.log_softmax((1.0 - eta) * la + eta * (logits_c + shift), 0)
            a_ = la.exp()
        return a_

    g = torch.Generator().manual_seed(5)
    logits_c = torch.randn(4, 6, generator=g, dtype=torch.float64)      # no inactive source: the reference has no -inf
    P0 = 2.0 * torch.randn(4, 6, 3, generator=g, dtype=torch.float64)
    sig0 = torch.tensor([-1.5, 0.4, -0.8], dtype=torch.float64)
    w = torch.randn(4, 6, generator=g, dtype=torch.float64)
    assert float(er._damped_eta(logits_c, P0, sig0).max()) < 1.0          # L > 1 on every token: eta is active
    # At the step counts used in training the routing depends on eta, so the gradient through it is part of the
    # exact one: the op equals the written-out steps, and holding eta fixed changes the gradient.
    for steps in (1, 2, 3):
        grads = []
        for fn in ("op", "ref", "detached"):
            P_, s_ = P0.clone().requires_grad_(), sig0.clone().requires_grad_()
            if fn == "ref":
                a = carried(P_, s_, steps)
            elif fn == "op":
                a = er.energy_weights(logits_c, P_, s_, steps, damped=True)[0]
            else:
                eta = er._damped_eta
                try:
                    er._damped_eta = lambda *x: eta(*x).detach()
                    a = er.energy_weights(logits_c, P_, s_, steps, damped=True)[0]
                finally:
                    er._damped_eta = eta
            (a * w).sum().backward()
            grads.append((P_.grad, s_.grad))
        (gP, gs), (rP, rs), (dP, ds) = grads
        torch.testing.assert_close(gP, rP, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(gs, rs, atol=1e-12, rtol=1e-10)
        assert float((ds - gs).norm() / gs.norm()) > 1e-2, steps


def _gradcheck_site(regime: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A small fp64 site with sigma of both signs, every sigma_j at least 0.4 from 0 and no tied P column, so no
    finite-difference probe crosses a kink: L > 1.5 on every token ("L>1", the damped step is active) or L < 0.75 on
    every token ("L<=1", the damped step is the unit step)."""
    g = torch.Generator().manual_seed(17)
    logits = torch.randn(4, 5, generator=g, dtype=torch.float64)
    P = torch.randn(4, 5, 3, generator=g, dtype=torch.float64) * (2.5 if regime == "L>1" else 0.3)
    sigma = torch.tensor([-1.2, 0.6, -0.7], dtype=torch.float64)
    span = P.amax(0) - P.amin(0)
    L = 0.25 * ((-sigma).clamp_min(0) * span * span).sum(-1)
    assert (L.min() > 1.5) if regime == "L>1" else (L.max() < 0.75), L
    gaps = (P.unsqueeze(0) - P.unsqueeze(1)).abs() + torch.eye(4, dtype=torch.float64)[:, :, None, None]
    assert float(gaps.min()) > 1e-3                                     # no near-tie in a column's max or min
    return logits, P, sigma


@pytest.mark.parametrize("regime", ["L>1", "L<=1"])
@pytest.mark.parametrize("steps", [1, 2, 3])
def test_damped_gradients_match_finite_differences(steps, regime):
    """torch.autograd.gradcheck of the damped op's routing weights with respect to the logits, P and sigma (fp64):
    with L > 1 the gradient through eta is part of the match; with L <= 1 eta is 1 and carries none."""
    logits, P, sigma = _gradcheck_site(regime)
    fn = lambda l, p, s: er.energy_weights(l, p, s, steps, damped=True)[0]
    inputs = tuple(t.clone().requires_grad_() for t in (logits, P, sigma))
    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-7, rtol=1e-5)
    # an inactive source (-inf logit) on some tokens: gradients with respect to P and sigma
    masked = logits.clone()
    masked[3, :2] = float("-inf")
    assert torch.autograd.gradcheck(lambda p, s: er.energy_weights(masked, p, s, steps, damped=True)[0],
                                    inputs[1:], eps=1e-6, atol=1e-7, rtol=1e-5)
    if regime == "L>1":                     # the falsifier: with eta held fixed the check fails
        eta = er._damped_eta
        try:
            er._damped_eta = lambda *x: eta(*x).detach()
            assert not torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-7, rtol=1e-5, raise_exception=False)
        finally:
            er._damped_eta = eta


def test_damped_flag_reaches_the_model_and_the_checkpoint(ids):
    plain, damped = _model(**ENERGY), _model(**ENERGY, attn_res_energy_damped=True)
    assert "attn_res_energy_damped_buf" not in plain.state_dict()           # undamped state dicts keep their keys
    assert "attn_res_energy_damped_buf" in damped.state_dict()
    assert set(damped.state_dict()) - set(plain.state_dict()) == {"attn_res_energy_damped_buf"}
    with pytest.raises(ValueError, match="attn_res_energy_damped"):
        _model(attn_res_energy_damped=True)
    from kotodama.eval.model_loader import attn_res_geometry
    geo = attn_res_geometry({"attn_res": True, "attn_res_boundaries": [0, 2, 5]}, damped.state_dict(), {}, None)
    assert geo["attn_res_energy_damped"] is True
    geo = attn_res_geometry({"attn_res": True, "attn_res_boundaries": [0, 2, 5]}, plain.state_dict(), {}, None)
    assert geo["attn_res_energy_damped"] is False
    base = _model()
    for m in (base, plain, damped):
        _queries_nonzero(m)
        m.eval()
    with torch.no_grad():
        torch.testing.assert_close(damped(ids)["logits"], base(ids)["logits"], atol=1e-5, rtol=1e-5)   # sigma = 0
        for m in (plain, damped):                                       # the same weights with sigma < 0
            for n, p in m.named_parameters():
                if n.endswith("res_energy_sigma") and p.requires_grad:
                    p.fill_(-3.0)
        unit, damp = plain(ids)["logits"], damped(ids)["logits"]
    assert torch.isfinite(damp).all() and not torch.allclose(unit, damp, atol=1e-4)


def test_loaders_infer_damped_when_the_steps_are_stated(tmp_path, monkeypatch):
    """A caller (or a serving config) that states the energy steps but not attn_res_energy_damped loads a damped
    checkpoint as damped, in the eval loader and in the server: the flag comes from the checkpoint's buffer."""
    import types

    from kotodama.eval.model_loader import attn_res_geometry, load_model
    damped = _model(**ENERGY, attn_res_energy_damped=True)
    _queries_nonzero(damped)
    with torch.no_grad():
        for n, p in damped.named_parameters():
            if n.endswith("res_energy_sigma") and p.requires_grad:
                p.fill_(-3.0)
    stated = {"attn_res": True, "attn_res_boundaries": [0, 2, 5], **ENERGY}
    assert attn_res_geometry(stated, damped.state_dict(), {}, None)["attn_res_energy_damped"] is True
    assert attn_res_geometry(stated, _model(**ENERGY).state_dict(), {}, None)["attn_res_energy_damped"] is False
    path = tmp_path / "damped.pt"
    torch.save({"model": damped.state_dict()}, path)
    ids = torch.randint(3, 199, (1, 16), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        want = damped.eval()(ids)["logits"]
    m = load_model(path, config_section="proxy", device="cpu", attn_res_config=stated,
                   overrides={k: v for k, v in BASE.items() if k not in ("attn_res", "attn_res_boundaries")})
    assert m.config.attn_res_energy_damped is True and m.config.attn_res_energy_steps == 2
    with torch.no_grad():
        assert torch.equal(m(ids)["logits"], want)

    pytest.importorskip("fastapi")
    from kotodama.serve import server

    # load_model sets the server's module state; every name it reads or writes there is restored after the test
    for name in server.load_model.__code__.co_names:
        value = getattr(server, name, None)
        if hasattr(server, name) and not callable(value) and not isinstance(value, types.ModuleType):
            monkeypatch.setattr(server, name, value)

    class _Tok:
        pad_token = None
        eos_token = "<eos>"

        def __len__(self) -> int:
            return BASE["vocab_size"]

        def decode(self, ids) -> str:      # the server builds its whitespace-exempt set from decoded ids
            return f"t{ids[0]}"

    monkeypatch.setattr(server.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())
    monkeypatch.setitem(server.MODEL_CONFIGS, "tiny-energy", dict(BASE, **ENERGY))     # steps stated, damped not
    served, _ = server.load_model(str(path), device="cpu", model_size="tiny-energy", engine="reference")
    assert served.config.attn_res_energy_damped is True
    with torch.no_grad():
        torch.testing.assert_close(served(ids)["logits"], want, atol=1e-5, rtol=1e-5)
