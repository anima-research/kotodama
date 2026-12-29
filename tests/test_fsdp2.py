"""FSDP2 + sharded Muon against the unsharded model, on CPU (gloo).

The model is a small looped AttnRes stack whose every matrix shards unevenly over 3 ranks. Checked:

- sharded Newton-Schulz returns the replicated result bitwise (uneven and empty shards included);
- the Muon / AdamW / no-decay split is name-for-name the unsharded one;
- every gradient equals the unsharded model's, and a loop-shared weight's gradient is the sum over its passes;
- the total grad norm and the telemetry readers equal the unsharded values;
- over several Muon steps the sharded run stays within the unsharded run's own reduction-order noise
  (the same model with its rank losses summed in a different order);
- HSDP replicas stay bitwise identical;
- a sharded checkpoint resumes bitwise, also at a different world size;
- the rank-data guard raises when two ranks hold the same batch.
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training.fsdp import apply_fsdp2, full_model_state_dict, params_to_fp32, shard_rows
from kotodama.training.muon import (
    HybridScheduler,
    _orthogonalize_by_shape,
    assign_owners,
    build_hybrid_optimizer,
    orthogonalize_sharded,
)
from rank_spawn import spawn_ranks  # noqa: E402

LR = dict(muon_lr=0.02, adamw_lr=1e-3, muon_fp32_master=True, adamw_no_decay_norms=True,
          muon_ns_coefficients="gram_ns")
BATCH, SEQ = 2, 24


def _cfg(query_norm: bool = False) -> KotodamaModelConfig:
    # q 128 / kv 64 / ffn 320 / vocab 256 rows: none divides by 3. query_norm: unit-norm routing queries (a direction
    # and a one-element temperature per site), which need a folded gain.
    extra = dict(attn_res_query_norm=True, attn_res_gain="folded") if query_norm else {}
    return KotodamaModelConfig(hidden_size=128, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=64,
                               intermediate_size=320, vocab_size=256, max_position_embeddings=64, attn_res=True,
                               attn_res_boundaries=[0, 1, 3, 5], loop_start=1, loop_len=2, loop_times=2,
                               attn_impl="sdpa", **extra)


def _reference(query_norm: bool = False) -> KotodamaModel:
    torch.manual_seed(0)
    model = KotodamaModel(_cfg(query_norm))
    with torch.no_grad():  # non-trivial routing (fresh queries, or fresh temperatures, are zero)
        for name, p in model.named_parameters():
            if name.endswith("res_query.0.temperature"):
                p.normal_(1.0, 0.2)
            elif name.endswith("res_query") and p.requires_grad:
                p.normal_(0.0, 0.05)
    return model


def _sharded(ref: KotodamaModel, mesh) -> KotodamaModel:
    model = copy.deepcopy(ref)
    params_to_fp32(model)
    apply_fsdp2(model, mesh, param_dtype=None)
    return model


def _optimizers(model):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_hybrid_optimizer(model, **LR)


def _batch(step: int, rank: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 * step + rank)
    return torch.randint(0, _cfg().vocab_size, (BATCH, SEQ), generator=g)


def _mean_loss(model, step: int, ranks) -> torch.Tensor:
    ranks = list(ranks)
    return sum(model(_batch(step, r), labels=_batch(step, r))["loss"] for r in ranks) / len(ranks)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def _full(t):
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def _init(rank: int, world: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)


def _spawn(fn, world: int, tmp_path: Path, *args) -> None:
    spawn_ranks(fn, args=(world, str(tmp_path / "pg-init"), *args), nprocs=world)


# ── pure ─────────────────────────────────────────────────────────────────────


def test_shard_rows_is_dtensor_chunking():
    for world in range(1, 9):
        for n in range(0, 40):
            chunks = [len(c) for c in torch.arange(n).chunk(world)] if n else []
            assert shard_rows(n, world) == chunks + [0] * (world - len(chunks)), (n, world)


def test_owner_plan_is_deterministic_and_balanced():
    shapes = [(128, 128), (64, 128), (64, 128), (320, 128), (128, 320)] * 4
    a, b = assign_owners(shapes, 3), assign_owners(list(shapes), 3)
    assert a == b and set(a) == {0, 1, 2}
    cost = [0, 0, 0]
    for (r, c), o in zip(shapes, a):
        cost[o] += r * c * min(r, c)
    assert max(cost) / min(cost) < 1.5


# ── sharded Newton-Schulz ────────────────────────────────────────────────────

NS_SHAPES = [(128, 128), (64, 128), (64, 128), (320, 128), (128, 320), (4, 7), (5, 3), (1, 9), (320, 128)]


def _ns_worker(rank: int, world: int, init_file: str) -> None:
    _init(rank, world, init_file)
    g = torch.Generator().manual_seed(7)
    fulls = [torch.randn(*s, generator=g) * 1e-4 for s in NS_SHAPES]
    locals_ = []
    for M, (n, _c) in zip(fulls, NS_SHAPES):
        rows = shard_rows(n, world)
        start = sum(rows[:rank])
        locals_.append(M[start:start + rows[rank]].clone())
    got = orthogonalize_sharded(locals_, NS_SHAPES, None, world, rank, 5, "gram_ns")
    want = _orthogonalize_by_shape(dict(enumerate(fulls)), 5, "gram_ns")
    for i, (n, _c) in enumerate(NS_SHAPES):
        rows = shard_rows(n, world)
        start = sum(rows[:rank])
        assert torch.equal(got[i], want[i][start:start + rows[rank]]), (world, rank, NS_SHAPES[i])
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3, 4])
def test_sharded_newton_schulz_is_bitwise_replicated(world, tmp_path):
    _spawn(_ns_worker, world, tmp_path)


# ── the model, sharded vs unsharded ──────────────────────────────────────────


def _parity_worker(rank: int, world: int, init_file: str, query_norm: bool = False) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.train import _layer_health_metrics, _norm_gain_metrics, _per_layer_grad_norms

    _init(rank, world, init_file)
    cfg = _cfg(query_norm)
    ref = _reference(query_norm)
    reordered = copy.deepcopy(ref)
    unrolled = copy.deepcopy(ref)
    for i in range(cfg.num_layers):  # an un-aliased copy: every loop pass gets its own modules
        src = cfg.layer_source(i)
        if src != i:
            unrolled.layers[i].attn = copy.deepcopy(unrolled.layers[src].attn)
            unrolled.layers[i].ffn = copy.deepcopy(unrolled.layers[src].ffn)
    model = _sharded(ref, init_device_mesh("cpu", (world,)))
    assert model.layers[3].attn is model.layers[1].attn

    opts = {"ref": _optimizers(ref), "reordered": _optimizers(reordered), "sharded": _optimizers(model)}

    # G3: the param-group split, by name
    def split(m, pair):
        names = {id(p): n for n, p in m.named_parameters()}
        return [[names[id(p)] for p in g["params"]] for o in pair for g in o.param_groups]
    assert split(model, opts["sharded"]) == split(ref, opts["ref"])
    for n in split(model, opts["sharded"])[0]:
        assert dict(model.named_parameters())[n].ndim == 2, n

    for step in range(6):
        _mean_loss(ref, step, range(world)).backward()
        _mean_loss(reordered, step, reversed(range(world))).backward()
        model(_batch(step, rank), labels=_batch(step, rank))["loss"].backward()

        if step == 0:
            # G4: every gradient, and the shared core weights as the sum over both passes
            _mean_loss(unrolled, step, range(world)).backward()
            ref_params = dict(ref.named_parameters())
            for name, p in model.named_parameters():
                want = ref_params[name].grad
                if want is None:
                    assert p.grad is None, name
                    continue
                assert _rel(_full(p.grad), want) < 1e-5, name
            unrolled_params = dict(unrolled.named_parameters())
            shared = [n for n in ref_params if n.startswith(f"layers.{cfg.loop_start}.") and (".attn." in n or ".ffn." in n)]
            assert shared
            for name in shared:
                passes = [name.replace(f"layers.{cfg.loop_start}.", f"layers.{cfg.loop_start + k * cfg.loop_len}.")
                          for k in range(cfg.loop_times)]
                summed = sum(unrolled_params[q].grad for q in passes)
                assert _rel(_full(dict(model.named_parameters())[name].grad), summed) < 1e-5, name
            # telemetry readers (collective on the sharded model) equal the unsharded values
            for reader in (_norm_gain_metrics, _layer_health_metrics, _per_layer_grad_norms):
                got, want = reader(model), reader(ref)
                assert got.keys() == want.keys(), reader.__name__
                for k in want:
                    assert math.isclose(got[k], want[k], rel_tol=1e-5, abs_tol=1e-9), (reader.__name__, k)

        # total grad norm (DTensor in, one number out)
        gn_ref = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0).item()
        gn_re = torch.nn.utils.clip_grad_norm_(reordered.parameters(), 1.0).item()
        gn_sh = _full(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)).item()
        if step == 0:  # same weights: the same norm
            assert math.isclose(gn_sh, gn_ref, rel_tol=1e-5), (gn_sh, gn_ref)
        else:  # weights now differ by reduction-order noise (`noise`, measured on the parameters last step)
            assert abs(gn_sh - gn_ref) / gn_ref <= 10.0 * noise, (step, gn_sh, gn_ref, gn_re, noise)

        for pair in opts.values():
            for o in pair:
                o.step()
                o.zero_grad(set_to_none=True)

        # G1: sharded vs unsharded stays inside the unsharded run's own reduction-order noise
        sharded_div = max(_rel(_full(p.detach()), q.detach())
                          for p, q in zip(model.parameters(), ref.parameters()))
        noise = max(_rel(p.detach(), q.detach()) for p, q in zip(reordered.parameters(), ref.parameters()))
        assert sharded_div <= 3.0 * noise + 1e-6, (step, sharded_div, noise)

    full = full_model_state_dict(model)
    if rank == 0:
        assert set(full) == set(ref.state_dict())
    dist.destroy_process_group()


@pytest.mark.parametrize("query_norm", [False, True], ids=["plain-queries", "unit-norm-queries"])
def test_fsdp2_matches_unsharded_model(query_norm, tmp_path):
    _spawn(_parity_worker, 3, tmp_path, query_norm)


# ── deferred gradient sync ───────────────────────────────────────────────────


def _defer_worker(rank: int, world: int, init_file: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    _init(rank, world, init_file)
    mesh = init_device_mesh("cpu", (world,))
    ref = _reference()
    every, deferred = _sharded(ref, mesh), _sharded(ref, mesh)
    micros = 3
    for m, defer in ((every, False), (deferred, True)):
        for k in range(micros):
            if defer:
                m.set_requires_gradient_sync(k == micros - 1)
            ids = _batch(k, rank)
            (m(ids, labels=ids)["loss"] / micros).backward()
    for (name, p), q in zip(every.named_parameters(), deferred.parameters()):
        if p.grad is not None:
            assert _rel(_full(q.grad), _full(p.grad)) < 1e-5, name
    dist.destroy_process_group()


def test_deferred_grad_sync_matches_per_micro_sync(tmp_path):
    _spawn(_defer_worker, 3, tmp_path)


# ── one group per layer ──────────────────────────────────────────────────────


def _grouped_worker(rank: int, world: int, init_file: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.fsdp import fsdp_layer_groups

    _init(rank, world, init_file)
    ref = _reference()
    assert len(fsdp_layer_groups(ref, 1)) == ref.config.num_unique_layers
    # layers 0..3 unique, core = {1, 2} (looped at 3, 4); groups of 2 never straddle the core boundary
    layer_of: dict[int, int] = {}
    for i, lyr in enumerate(ref.layers):  # first occurrence: loop repeats map to their core layer
        layer_of.setdefault(id(lyr.attn), i)
    assert [[layer_of[id(m)] for m in g[::2]] for g in fsdp_layer_groups(ref, 2)] == [[0], [1, 2], [5]]
    model = copy.deepcopy(ref)
    params_to_fp32(model)
    apply_fsdp2(model, init_device_mesh("cpu", (world,)), param_dtype=None, layers_per_group=2)
    _mean_loss(ref, 0, range(world)).backward()
    model(_batch(0, rank), labels=_batch(0, rank))["loss"].backward()
    ref_params = dict(ref.named_parameters())
    for name, p in model.named_parameters():
        if ref_params[name].grad is not None:
            assert _rel(_full(p.grad), ref_params[name].grad) < 1e-5, name
    dist.destroy_process_group()


def test_layer_groups_match_unsharded(tmp_path):
    _spawn(_grouped_worker, 3, tmp_path)


# ── compile inside the units ─────────────────────────────────────────────────


def _compile_worker(rank: int, world: int, init_file: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.fsdp import compile_fsdp_units, fsdp_units

    _init(rank, world, init_file)
    mesh = init_device_mesh("cpu", (world,))
    ref = _reference()
    plain, compiled = _sharded(ref, mesh), _sharded(ref, mesh)
    assert compile_fsdp_units(fsdp_units(compiled), backend="eager") == 2  # GQAttention, SwiGLUFFN
    for m in (plain, compiled):
        m(_batch(0, rank), labels=_batch(0, rank))["loss"].backward()
    for (name, p), q in zip(plain.named_parameters(), compiled.parameters()):
        if p.grad is not None:
            assert torch.equal(_full(p.grad), _full(q.grad)), name
    dist.destroy_process_group()


def test_compiled_units_match_eager_units(tmp_path):
    _spawn(_compile_worker, 2, tmp_path)


def _sublayer_compile_worker(rank: int, world: int, init_file: str, layers_per_group: int, ac: bool) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.fsdp import compile_fsdp_sublayers

    _init(rank, world, init_file)
    mesh = init_device_mesh("cpu", (world,))
    ref = _reference()
    ref.config.activation_checkpointing = ac
    models = []
    for _ in range(2):
        m = copy.deepcopy(ref)
        params_to_fp32(m)
        apply_fsdp2(m, mesh, param_dtype=None, layers_per_group=layers_per_group)
        models.append(m)
    plain, compiled = models
    # one function per sublayer kind and unit class, shared by every layer and loop repeat
    assert compile_fsdp_sublayers(compiled, backend="eager") == 2
    assert compiled.layers[3].attn is compiled.layers[1].attn  # the loop still aliases the core units
    for step in range(2):
        for m in (plain, compiled):
            m(_batch(step, rank), labels=_batch(step, rank))["loss"].backward()
        for (name, p), q in zip(plain.named_parameters(), compiled.parameters()):
            assert (p.grad is None) == (q.grad is None), name
            if p.grad is None:
                continue
            if name == "embed_tokens.weight":
                # tied with the LM head: its two gradient contributions are summed in a different order when the
                # sublayers run as registered FSDP methods (fp32 rounding, also without compile)
                assert _rel(_full(q.grad), _full(p.grad)) < 1e-6, (step, name)
            else:
                assert torch.equal(_full(p.grad), _full(q.grad)), (step, name)
        for m in (plain, compiled):
            m.zero_grad(set_to_none=True)
    dist.destroy_process_group()


@pytest.mark.parametrize("layers_per_group,ac", [(0, False), (2, False), (2, True)],
                         ids=["per-unit", "groups-of-2", "groups-of-2-ac"])
def test_compiled_sublayers_match_eager_units(layers_per_group, ac, tmp_path):
    _spawn(_sublayer_compile_worker, 2, tmp_path, layers_per_group, ac)


def _layer_compile_worker(rank: int, world: int, init_file: str, layers_per_group: int, ac: bool,
                          reshard: bool) -> None:
    from torch._dynamo.utils import counters
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.fsdp import compile_fsdp_layers

    _init(rank, world, init_file)
    mesh = init_device_mesh("cpu", (world,))
    ref = _reference()
    ref.config.activation_checkpointing = ac
    models = []
    for _ in range(2):
        m = copy.deepcopy(ref)
        params_to_fp32(m)
        apply_fsdp2(m, mesh, param_dtype=None, layers_per_group=layers_per_group, reshard_after_forward=reshard)
        models.append(m)
    plain, compiled = models
    counters.clear()
    compile_fsdp_layers(compiled, backend="eager")
    for step in range(2):
        for m in (plain, compiled):
            m(_batch(step, rank), labels=_batch(step, rank))["loss"].backward()
        for (name, p), q in zip(plain.named_parameters(), compiled.parameters()):
            assert (p.grad is None) == (q.grad is None), name
            if p.grad is not None:
                # the layer region routes and sums in its own order: fp32 rounding, not bitwise
                assert _rel(_full(q.grad), _full(p.grad)) < 1e-5, (step, name)
        for m in (plain, compiled):
            m.zero_grad(set_to_none=True)
    # one graph per (committed-block count, boundary), not one per layer: <= 2 x n_blocks frames in all
    assert 1 <= counters["stats"]["unique_graphs"] <= 2 * len(_cfg().attn_res_boundaries), dict(counters["stats"])
    dist.destroy_process_group()


@pytest.mark.parametrize("layers_per_group,ac,reshard", [(1, False, True), (2, False, False), (2, True, True)],
                         ids=["groups-of-1", "groups-of-2-zero2", "groups-of-2-ac"])
def test_compiled_layers_match_eager_units(layers_per_group, ac, reshard, tmp_path):
    _spawn(_layer_compile_worker, 2, tmp_path, layers_per_group, ac, reshard)


ENERGY_CFG = dict(hidden_size=64, num_layers=7, num_attention_heads=4, num_kv_heads=2, head_dim=16,
                  intermediate_size=128, vocab_size=199, max_position_embeddings=96, attn_impl="sdpa",
                  attn_res=True, attn_res_boundaries=[0, 2, 5], use_liger=False,
                  loop_start=1, loop_len=2, loop_times=2, attn_res_energy_steps=2, attn_res_energy_rank=8)


def _energy_layer_worker(rank: int, world: int, init_file: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.fsdp import compile_fsdp_layers

    _init(rank, world, init_file)
    mesh = init_device_mesh("cpu", (world,))
    torch.manual_seed(20261119)
    ref = KotodamaModel(KotodamaModelConfig(**ENERGY_CFG))
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():  # a live energy route: nonzero sigma, non-trivial queries
        for name, p in ref.named_parameters():
            if name.endswith("res_query") or name.endswith("res_energy_sigma"):
                p.copy_(torch.randn(p.shape, generator=g) * (0.5 if "sigma" in name else 1.0))
    models = []
    for _ in range(2):
        m = copy.deepcopy(ref)
        params_to_fp32(m)
        apply_fsdp2(m, mesh, param_dtype=None, layers_per_group=1)
        models.append(m)
    units, regions = models
    compile_fsdp_layers(regions, backend="eager")
    ids = torch.randint(3, 199, (2, 24), generator=torch.Generator().manual_seed(3 + rank))
    losses, grads = [], []
    for m in (units, regions):
        loss = m(ids, labels=ids)["loss"]
        loss.backward()
        losses.append(loss.detach())
        grads.append({n: _full(p.grad) for n, p in m.named_parameters()
                      if p.grad is not None and ("energy" in n or "res_query" in n)})
    torch.testing.assert_close(losses[1], losses[0], rtol=1e-4, atol=1e-5)
    assert grads[1].keys() == grads[0].keys()
    u = [n for n in grads[1] if n.endswith("res_energy_U")]
    assert u and all(grads[1][n].abs().sum() > 0 for n in u), u  # a region that dropped energy leaves U gradless
    for n in grads[0]:
        assert _rel(grads[1][n], grads[0][n]) < 1e-4, n
    dist.destroy_process_group()


def test_fsdp2_layer_regions_route_with_energy(tmp_path):
    """FSDP2's layer-scope regions (compile_fsdp_layers: the region runs inside the group's gather hooks, and the
    energy tuples reach it by keyword, outside the group's input cast) route every site with energy: the same loss
    and energy/query gradients as FSDP2's eager units, and U receives a gradient."""
    _spawn(_energy_layer_worker, 2, tmp_path)


def _collective_count_worker(rank: int, world: int, init_file: str, reshard: bool, ac: bool) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.fsdp import compile_fsdp_layers, compile_fsdp_sublayers

    _init(rank, world, init_file)
    mesh = init_device_mesh("cpu", (world,))
    ref = _reference()
    ref.config.activation_checkpointing = ac
    counts: dict[str, list[int]] = {}
    real_ag, real_rs = dist.all_gather_into_tensor, dist.reduce_scatter_tensor
    tally = [0, 0]

    def ag(*a, **k):
        tally[0] += 1
        return real_ag(*a, **k)

    def rs(*a, **k):
        tally[1] += 1
        return real_rs(*a, **k)

    dist.all_gather_into_tensor, dist.reduce_scatter_tensor = ag, rs
    try:
        for scope in ("unit", "sublayer", "layer"):
            m = copy.deepcopy(ref)
            params_to_fp32(m)
            apply_fsdp2(m, mesh, param_dtype=None, layers_per_group=2, reshard_after_forward=reshard)
            if scope == "sublayer":
                compile_fsdp_sublayers(m, backend="eager")
            elif scope == "layer":
                compile_fsdp_layers(m, backend="eager")
            tally[:] = [0, 0]
            for step in range(2):
                m(_batch(step, rank), labels=_batch(step, rank))["loss"].backward()
            counts[scope] = list(tally)
    finally:
        dist.all_gather_into_tensor, dist.reduce_scatter_tensor = real_ag, real_rs
    # every scope gathers and reduce-scatters each group once per pass, as the unit path's module hooks do
    assert counts["sublayer"] == counts["unit"] and counts["layer"] == counts["unit"], counts
    dist.destroy_process_group()


@pytest.mark.parametrize("reshard,ac", [(True, False), (False, False), (True, True)],
                         ids=["reshard", "zero2", "reshard-ac"])
def test_compile_scopes_gather_as_often_as_units(reshard, ac, tmp_path):
    _spawn(_collective_count_worker, 2, tmp_path, reshard, ac)


def test_compiled_layers_need_layer_groups(tmp_path):
    _spawn(_layer_needs_groups_worker, 2, tmp_path)


def _layer_needs_groups_worker(rank: int, world: int, init_file: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.fsdp import compile_fsdp_layers

    _init(rank, world, init_file)
    model = _sharded(_reference(), init_device_mesh("cpu", (world,)))  # one unit per attn / ffn module
    with pytest.raises(ValueError, match="separate FSDP units"):
        compile_fsdp_layers(model, backend="eager")
    dist.destroy_process_group()


# ── in-loop evals: uneven forward counts in lockstep ─────────────────────────


def _lockstep_worker(rank: int, world: int, init_file: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.inloop import Lockstep

    _init(rank, world, init_file)
    ref = _reference().eval()
    model = _sharded(ref, init_device_mesh("cpu", (world,))).eval()
    step = Lockstep(lambda ids: model(ids)["logits"], torch.device("cpu"))
    with torch.no_grad():
        for k in range(rank + 1):  # rank r makes r + 1 real forwards
            ids = _batch(k, rank)
            assert torch.allclose(step(ids), ref(ids)["logits"], atol=1e-5, rtol=1e-4)
        step.drain()
    assert step.real_calls == rank + 1 and step.real_calls + step.pad_calls == world
    dist.destroy_process_group()


def test_lockstep_pads_uneven_forward_counts(tmp_path):
    _spawn(_lockstep_worker, 3, tmp_path)


# ── HSDP ─────────────────────────────────────────────────────────────────────


def _hsdp_worker(rank: int, world: int, init_file: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.fsdp import replicate_group
    from kotodama.training.train import param_checksum_spread

    _init(rank, world, init_file)
    mesh = init_device_mesh("cpu", (2, world // 2), mesh_dim_names=("replicate", "shard"))
    ref = _reference()
    model = _sharded(ref, mesh)
    muon, adamw = _optimizers(model)
    _mean_loss(ref, 0, range(world)).backward()
    for step in range(3):
        model(_batch(step, rank), labels=_batch(step, rank))["loss"].backward()
        if step == 0:
            ref_params = dict(ref.named_parameters())
            for name, p in model.named_parameters():
                if p.grad is not None:
                    assert _rel(_full(p.grad), ref_params[name].grad) < 1e-5, name
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in (muon, adamw):
            o.step()
            o.zero_grad(set_to_none=True)
    group = replicate_group(next(model.parameters()))
    peers = dist.get_world_size(group)
    tensors = [p.to_local() for p in model.parameters()] + [s["momentum_buffer"].to_local() for s in muon.state.values()]
    for t in tensors:
        gathered = [torch.empty_like(t) for _ in range(peers)]
        dist.all_gather(gathered, t.contiguous(), group=group)
        assert all(torch.equal(g, gathered[0]) for g in gathered)
    assert param_checksum_spread(model) == 0.0
    dist.destroy_process_group()


def _hsdp_once_per_step_worker(rank: int, world: int, init_file: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    _init(rank, world, init_file)
    mesh = init_device_mesh("cpu", (2, world // 2), mesh_dim_names=("replicate", "shard"))
    ref = _reference()
    every, once = _sharded(ref, mesh), _sharded(ref, mesh)
    micros = 3
    for m, deferred in ((every, False), (once, True)):
        for k in range(micros):
            if deferred:
                m.set_requires_all_reduce(k == micros - 1)
            ids = _batch(k, rank)
            (m(ids, labels=ids)["loss"] / micros).backward()
    for (name, p), q in zip(every.named_parameters(), once.parameters()):
        if p.grad is not None:
            assert _rel(_full(q.grad), _full(p.grad)) < 1e-5, name
    dist.destroy_process_group()


def test_hsdp_all_reduce_once_per_step_matches_every_micro(tmp_path):
    _spawn(_hsdp_once_per_step_worker, 4, tmp_path)


def test_hsdp_replicas_stay_identical(tmp_path):
    _spawn(_hsdp_worker, 4, tmp_path)


def _grad_norm_worker(rank: int, world: int, init_file: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.train import step_grad_norm

    _init(rank, world, init_file)
    ref = _reference()
    model = _sharded(ref, init_device_mesh("cpu", (world,)))
    batch = _batch(0, 0)  # the same batch on every rank: the sharded (rank-mean) gradient equals the plain one
    ref(batch, labels=batch)["loss"].backward()
    model(batch, labels=batch)["loss"].backward()

    def local_grads() -> list[torch.Tensor]:
        return [p.grad.to_local().clone() for p in model.parameters() if p.grad is not None]

    # finite gradients: the norm is the unsharded one, and the gradients are left as they are
    before = local_grads()
    norm = _full(step_grad_norm(model, 0.0, sharded=True))
    want = torch.nn.utils.get_total_norm([p.grad for p in ref.parameters() if p.grad is not None])
    assert _rel(norm, want) < 1e-6, (norm, want)
    assert all(torch.equal(a, b) for a, b in zip(before, local_grads()))

    # one inf element on one rank: the norm is inf, and every other gradient keeps its value (none turns NaN)
    big = max((p for p in model.parameters() if p.grad is not None), key=lambda p: p.grad.to_local().numel())
    if rank == 0:
        big.grad.to_local().view(-1)[0] = float("inf")
    before = local_grads()
    norm = _full(step_grad_norm(model, 0.0, sharded=True))
    assert math.isinf(norm.item()), norm
    after = local_grads()
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert not any(g.isnan().any() for g in after)
    dist.destroy_process_group()


def test_clip_zero_measures_the_sharded_grad_norm_only(tmp_path):
    """--gradient_clip 0 under FSDP2: the step's grad norm is measured over the shards and no gradient is rescaled,
    so one inf gradient element leaves every finite gradient finite."""
    _spawn(_grad_norm_worker, 2, tmp_path)


# ── sharded checkpoints ──────────────────────────────────────────────────────


def _train_steps(model, muon, adamw, sched, rank: int, start: int, n: int) -> None:
    for step in range(start, start + n):
        sched.step(step)
        model(_batch(step, rank), labels=_batch(step, rank))["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in (muon, adamw):
            o.step()
            o.zero_grad(set_to_none=True)


def _ckpt_worker(rank: int, world: int, init_file: str, ckpt_dir: str, out_dir: str, phase: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.checkpoint import ShardedCheckpointManager, capture_rank_rng, restore_rank_rng

    _init(rank, world, init_file)
    model = _sharded(_reference(), init_device_mesh("cpu", (world,)))
    muon, adamw = _optimizers(model)
    sched = HybridScheduler(muon, adamw, warmup_steps=2, total_steps=20, decay_start_pct=0.5)
    mgr = ShardedCheckpointManager(ckpt_dir, rank=rank, keep_last_n=2)
    if phase == "save":
        _train_steps(model, muon, adamw, sched, rank, 0, 3)
        torch.manual_seed(81 + rank)
        extra = {"probe_batch": torch.arange(4), "rank_rng": capture_rank_rng(torch.device("cpu"))}
        mgr.save(step=2, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched, tokens_consumed=123,
                 data_state={"pos": 7}, extra=extra)
        saved = full_model_state_dict(model)
        _train_steps(model, muon, adamw, sched, rank, 3, 3)
        final = full_model_state_dict(model)
        if rank == 0:
            torch.save({"saved": saved, "final": final}, Path(out_dir) / "uninterrupted.pt")
    else:
        # Even a mismatch on just one rank must stop every peer before a collective load.
        flag = model.config.rope_fp32
        model.config.rope_fp32 = not flag if rank == 0 else flag
        try:
            with pytest.raises(ValueError, match="rope_fp32"):
                mgr.load_latest(model, muon, adamw, torch.device("cpu"))
        finally:
            model.config.rope_fp32 = flag
        meta = mgr.load_latest(model, muon, adamw, torch.device("cpu"))
        assert meta["step"] == 2 and meta["tokens_consumed"] == 123 and meta["data"] == {"pos": 7}
        assert torch.equal(meta["probe_batch"], torch.arange(4))
        device = torch.device("cpu")
        torch.rand(1)
        if phase == "resume-same-world":
            restore_rank_rng(meta["rank_rng"], device)
            assert torch.equal(torch.rand(32), torch.rand(32, generator=torch.Generator().manual_seed(81 + rank)))
        else:
            with pytest.raises(ValueError, match="world size"):
                restore_rank_rng(meta["rank_rng"], device)
            before = torch.get_rng_state()
            restore_rank_rng(meta["rank_rng"], device, reset=True)
            assert torch.equal(before, torch.get_rng_state())
        loaded = full_model_state_dict(model)
        _train_steps(model, muon, adamw, sched, rank, 3, 3)
        final = full_model_state_dict(model)
        if rank == 0:
            want = torch.load(Path(out_dir) / "uninterrupted.pt")
            for k, v in want["saved"].items():
                assert torch.equal(loaded[k], v), ("load", k)
            if phase == "resume-same-world":  # resume reproduces the uninterrupted run exactly
                for k, v in want["final"].items():
                    assert torch.equal(final[k], v), ("resume", k)
    dist.destroy_process_group()


def test_sharded_checkpoint_resumes_bitwise(tmp_path):
    ckpt, out = tmp_path / "ckpt", tmp_path / "out"
    out.mkdir()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    _spawn(_ckpt_worker, 3, tmp_path / "a", str(ckpt), str(out), "save")
    assert (ckpt / "step_00000002.dcp" / "meta.pt").is_file()
    assert not list(ckpt.glob("*.tmp"))
    _spawn(_ckpt_worker, 3, tmp_path / "b", str(ckpt), str(out), "resume-same-world")
    _spawn(_ckpt_worker, 2, tmp_path / "c", str(ckpt), str(out), "resume-other-world")


def _resave_worker(rank: int, world: int, init_file: str, ckpt_dir: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.checkpoint import ShardedCheckpointManager

    _init(rank, world, init_file)
    model = _sharded(_reference(), init_device_mesh("cpu", (world,)))
    muon, adamw = _optimizers(model)
    sched = HybridScheduler(muon, adamw, warmup_steps=2, total_steps=20, decay_start_pct=0.5)
    mgr = ShardedCheckpointManager(ckpt_dir, rank=rank, keep_last_n=2)
    _train_steps(model, muon, adamw, sched, rank, 0, 3)
    mgr.save(step=2, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched, tokens_consumed=1)
    # the same step again with the same state (a final save on a save step) ...
    mgr.save(step=2, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched, tokens_consumed=1)
    # ... and with a newer state: the newest save of a step is the one on disk
    _train_steps(model, muon, adamw, sched, rank, 3, 1)
    mgr.save(step=2, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched, tokens_consumed=2)
    newest = full_model_state_dict(model)
    fresh = _sharded(_reference(), init_device_mesh("cpu", (world,)))
    fresh_muon, fresh_adamw = _optimizers(fresh)
    meta = ShardedCheckpointManager(ckpt_dir, rank=rank).load_latest(fresh, fresh_muon, fresh_adamw,
                                                                     torch.device("cpu"))
    assert meta["step"] == 2 and meta["tokens_consumed"] == 2
    loaded = full_model_state_dict(fresh)
    if rank == 0:
        for k, v in newest.items():
            assert torch.equal(loaded[k], v), k
    dist.destroy_process_group()


def test_sharded_checkpoint_saves_a_step_again(tmp_path):
    """A save of a step already on disk (the final save landing on a save step, a finished run relaunched) replaces
    it and leaves no temporary directory behind."""
    ckpt = tmp_path / "ckpt"
    _spawn(_resave_worker, 2, tmp_path, str(ckpt))
    assert sorted(d.name for d in ckpt.iterdir()) == ["step_00000002.dcp"]


def _adamw_only_worker(rank: int, world: int, init_file: str, ckpt_dir: str, out_dir: str, phase: str) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.checkpoint import ShardedCheckpointManager
    from kotodama.training.muon import MasterAdamW
    from kotodama.training.train import _NoOpOptimizer

    _init(rank, world, init_file)
    model = _sharded(_reference(), init_device_mesh("cpu", (world,)))
    adamw = MasterAdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    muon = _NoOpOptimizer()  # what --adamw_only passes in Muon's place
    sched = HybridScheduler(muon, adamw, warmup_steps=2, total_steps=20, decay_start_pct=0.5)
    mgr = ShardedCheckpointManager(ckpt_dir, rank=rank, keep_last_n=2)
    if phase == "save":
        _train_steps(model, muon, adamw, sched, rank, 0, 3)
        mgr.save(step=2, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched)
        _train_steps(model, muon, adamw, sched, rank, 3, 2)
        final = full_model_state_dict(model)
        if rank == 0:
            torch.save(final, Path(out_dir) / "final.pt")
    else:
        assert mgr.load_latest(model, muon, adamw, torch.device("cpu"))["step"] == 2
        _train_steps(model, muon, adamw, sched, rank, 3, 2)
        final = full_model_state_dict(model)
        if rank == 0:
            for k, v in torch.load(Path(out_dir) / "final.pt").items():
                assert torch.equal(final[k], v), k
    dist.destroy_process_group()


def test_sharded_checkpoint_adamw_only(tmp_path):
    """--adamw_only (one MasterAdamW, a stateless stand-in for Muon) saves and resumes bitwise."""
    ckpt, out = tmp_path / "ckpt", tmp_path / "out"
    for d in (out, tmp_path / "a", tmp_path / "b"):
        d.mkdir()
    _spawn(_adamw_only_worker, 2, tmp_path / "a", str(ckpt), str(out), "save")
    _spawn(_adamw_only_worker, 2, tmp_path / "b", str(ckpt), str(out), "resume")


def _stateless_worker(rank: int, world: int, init_file: str, ckpt_dir: str, out_dir: str, phase: str) -> None:
    import dataclasses

    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.training.checkpoint import ShardedCheckpointManager

    _init(rank, world, init_file)
    torch.manual_seed(0)
    # the first boundary's pre-attn query stays trainable, and never gets a gradient (so no optimizer state)
    ref = KotodamaModel(dataclasses.replace(_cfg(), attn_res_freeze_unused=False))
    model = _sharded(ref, init_device_mesh("cpu", (world,)))
    muon, adamw = _optimizers(model)
    sched = HybridScheduler(muon, adamw, warmup_steps=2, total_steps=20, decay_start_pct=0.5)
    mgr = ShardedCheckpointManager(ckpt_dir, rank=rank, keep_last_n=2)

    def with_state() -> list[str]:
        return [n for n, p in model.named_parameters() if p in muon.state or p in adamw.state]

    if phase == "save":
        _train_steps(model, muon, adamw, sched, rank, 0, 3)
        stateless = [n for n, p in model.named_parameters() if p.requires_grad and n not in with_state()]
        assert stateless, "every trainable parameter got optimizer state: the case is not exercised"
        mgr.save(step=2, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched)
        saved = with_state()
        _train_steps(model, muon, adamw, sched, rank, 3, 3)
        if rank == 0:
            torch.save({"with_state": saved, "final": full_model_state_dict(model)}, Path(out_dir) / "run.pt")
        else:
            full_model_state_dict(model)
    else:
        assert mgr.load_latest(model, muon, adamw, torch.device("cpu"))["step"] == 2
        want = torch.load(Path(out_dir) / "run.pt")
        assert with_state() == want["with_state"]
        _train_steps(model, muon, adamw, sched, rank, 3, 3)
        final = full_model_state_dict(model)
        if rank == 0:
            for k, v in want["final"].items():
                assert torch.equal(final[k], v), k
    dist.destroy_process_group()


def test_sharded_checkpoint_resumes_parameters_without_optimizer_state(tmp_path):
    """A trainable parameter that never had a gradient has no optimizer state in the checkpoint; resume leaves it
    without state too and reproduces the uninterrupted run bitwise."""
    ckpt, out = tmp_path / "ckpt", tmp_path / "out"
    for d in (out, tmp_path / "a", tmp_path / "b"):
        d.mkdir()
    _spawn(_stateless_worker, 2, tmp_path / "a", str(ckpt), str(out), "save")
    _spawn(_stateless_worker, 2, tmp_path / "b", str(ckpt), str(out), "resume")


def _node_local_worker(rank: int, world: int, init_file: str, base: str, out_dir: str, phase: str) -> None:
    from kotodama.training.checkpoint import ShardedCheckpointManager
    from kotodama.training.fsdp import build_mesh

    _init(rank, world, init_file)
    replicas = 2 if world == 4 else 1
    mesh = build_mesh(world, replicas, device_type="cpu")
    model = _sharded(_reference(), mesh)
    muon, adamw = _optimizers(model)
    sched = HybridScheduler(muon, adamw, warmup_steps=2, total_steps=20, decay_start_pct=0.5)
    node = rank // (world // replicas)
    shard_group = mesh["shard"].get_group() if replicas > 1 else None
    mgr = ShardedCheckpointManager(Path(base) / f"node{node}", rank=rank, keep_last_n=3, group=shard_group)
    if phase == "save":
        _train_steps(model, muon, adamw, sched, rank, 0, 3)
        mgr.save(step=2, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched, tokens_consumed=11)
        saved2 = full_model_state_dict(model)
        _train_steps(model, muon, adamw, sched, rank, 3, 2)
        mgr.save(step=4, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched, tokens_consumed=22)
        saved4 = full_model_state_dict(model)
        _train_steps(model, muon, adamw, sched, rank, 5, 2)
        final = full_model_state_dict(model)
        if rank == 0:
            torch.save({"saved2": saved2, "saved4": saved4, "final": final}, Path(out_dir) / "run.pt")
    else:
        meta = mgr.load_latest(model, muon, adamw, torch.device("cpu"))
        want = torch.load(Path(out_dir) / "run.pt")
        step = {"resume-each-node": 4, "resume-one-node": 4, "resume-common-step": 2}[phase]
        assert meta["step"] == step, (phase, meta["step"])
        loaded = full_model_state_dict(model)
        if rank == 0:
            for k, v in want[f"saved{step}"].items():
                assert torch.equal(loaded[k], v), (phase, k)
        if phase == "resume-each-node":  # the resumed run reproduces the uninterrupted one exactly
            _train_steps(model, muon, adamw, sched, rank, 5, 2)
            final = full_model_state_dict(model)
            if rank == 0:
                for k, v in want["final"].items():
                    assert torch.equal(final[k], v), ("resume", k)
    dist.destroy_process_group()


def test_node_local_checkpoints(tmp_path):
    """HSDP, 2 replicas x 2 ranks, each replica ("node") saving into its own directory: every node's directory is a
    complete checkpoint (DCP's dedup of replicated shards stays inside a node)."""
    import shutil

    base, out = tmp_path / "ckpt", tmp_path / "out"
    out.mkdir()
    for d in "abcd":
        (tmp_path / d).mkdir()
    _spawn(_node_local_worker, 4, tmp_path / "a", str(base), str(out), "save")
    for node in ("node0", "node1"):
        assert (base / node / "step_00000004.dcp" / "meta.pt").is_file(), node
        assert (base / node / "step_00000004.dcp" / ".metadata").is_file(), node
    _spawn(_node_local_worker, 4, tmp_path / "b", str(base), str(out), "resume-each-node")
    # one node's directory alone restores the run, here at world 2 (one replica)
    shutil.rmtree(base / "node1")
    _spawn(_node_local_worker, 2, tmp_path / "c", str(base), str(out), "resume-one-node")
    # nodes a step apart (a crash between their renames): both resume from the newest step they share
    shutil.copytree(base / "node0", base / "node1")
    shutil.rmtree(base / "node1" / "step_00000004.dcp")
    _spawn(_node_local_worker, 4, tmp_path / "d", str(base), str(out), "resume-common-step")


def _replica0_worker(rank: int, world: int, init_file: str, base: str, out_dir: str, phase: str) -> None:
    import shutil

    import torch.distributed.checkpoint as dcp

    from kotodama.training.checkpoint import ShardedCheckpointManager
    from kotodama.training.fsdp import build_mesh

    _init(rank, world, init_file)
    mesh = build_mesh(world, 2, device_type="cpu")
    writer = mesh["replicate"].get_local_rank() == 0
    if not writer:  # replica 1 sees the directory read-only: any write from it fails the test
        def _refuse(*a, **k):
            raise AssertionError(f"rank {rank} (replica 1) wrote to the checkpoint")
        dcp.save, torch.save, shutil.rmtree, Path.rename, Path.mkdir = _refuse, _refuse, _refuse, _refuse, _refuse
    model = _sharded(_reference(), mesh)
    muon, adamw = _optimizers(model)
    sched = HybridScheduler(muon, adamw, warmup_steps=2, total_steps=20, decay_start_pct=0.5)
    mgr = ShardedCheckpointManager(Path(base), rank=rank, keep_last_n=1, group=mesh["shard"].get_group(),
                                   writer=writer)
    if phase == "save":
        _train_steps(model, muon, adamw, sched, rank, 0, 3)
        mgr.save(step=2, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched, tokens_consumed=11)
        _train_steps(model, muon, adamw, sched, rank, 3, 2)
        mgr.save(step=4, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched, tokens_consumed=22)
        saved4 = full_model_state_dict(model)
        _train_steps(model, muon, adamw, sched, rank, 5, 2)
        final = full_model_state_dict(model)
        if rank == 0:
            torch.save({"saved4": saved4, "final": final}, Path(out_dir) / "run.pt")
    else:
        meta = mgr.load_latest(model, muon, adamw, torch.device("cpu"))
        assert meta["step"] == 4
        loaded = full_model_state_dict(model)
        _train_steps(model, muon, adamw, sched, rank, 5, 2)
        final = full_model_state_dict(model)
        if rank == 0:
            want = torch.load(Path(out_dir) / "run.pt")
            for k, v in want["saved4"].items():
                assert torch.equal(loaded[k], v), ("load", k)
            for k, v in want["final"].items():  # the resumed run reproduces the uninterrupted one exactly
                assert torch.equal(final[k], v), ("resume", k)
    dist.destroy_process_group()


def test_replica0_checkpoints(tmp_path):
    """HSDP, 2 replicas x 2 ranks, one shared directory that only replica 0 writes (replica 1 would see it read-only):
    a complete checkpoint lands there, rotation keeps one, and every replica resumes from it bitwise."""
    base, out = tmp_path / "ckpt", tmp_path / "out"
    out.mkdir()
    for d in "ab":
        (tmp_path / d).mkdir()
    _spawn(_replica0_worker, 4, tmp_path / "a", str(base), str(out), "save")
    assert sorted(d.name for d in base.iterdir()) == ["step_00000004.dcp"]
    assert (base / "step_00000004.dcp" / "meta.pt").is_file()
    assert (base / "step_00000004.dcp" / ".metadata").is_file()
    _spawn(_replica0_worker, 4, tmp_path / "b", str(base), str(out), "resume")


def _anchor_layout_worker(rank: int, world: int, init_file: str, base: str, layout: str) -> None:
    import argparse
    import shutil

    import torch.distributed.checkpoint as dcp

    from kotodama.training.fsdp import build_mesh
    from kotodama.training.train import sharded_checkpoint_manager

    _init(rank, world, init_file)
    mesh = build_mesh(world, 2, device_type="cpu")
    node = mesh["replicate"].get_local_rank()
    args = argparse.Namespace(fsdp2_node_local_checkpoints=layout == "node-local",
                              fsdp2_replica0_checkpoints=layout == "replica0")
    if layout == "replica0" and node != 0:  # replica 1 sees the directory read-only
        def _refuse(*a, **k):
            raise AssertionError(f"rank {rank} (replica 1) wrote an anchor")
        dcp.save, torch.save, shutil.rmtree, Path.rename, Path.mkdir = _refuse, _refuse, _refuse, _refuse, _refuse
    model = _sharded(_reference(), mesh)
    muon, adamw = _optimizers(model)
    sched = HybridScheduler(muon, adamw, warmup_steps=2, total_steps=20, decay_start_pct=0.5)
    _train_steps(model, muon, adamw, sched, rank, 0, 1)
    run_dir = Path(base) / (f"node{node}" if layout == "node-local" else "shared")
    anchors = sharded_checkpoint_manager(args, mesh, rank, run_dir / "anchors", keep_last_n=0)
    anchors.save(step=0, model=model, muon_opt=muon, adamw_opt=adamw, scheduler=sched)
    dist.destroy_process_group()


@pytest.mark.parametrize("layout", ["node-local", "replica0"])
def test_anchors_follow_the_checkpoint_layout(layout, tmp_path):
    """HSDP, 2 replicas x 2 ranks: the anchor manager saves in the run's checkpoint layout. Node-local: each node's
    anchors directory holds a complete checkpoint. Replica 0: only replica 0 writes, and the anchor is complete."""
    base = tmp_path / "ckpt"
    _spawn(_anchor_layout_worker, 4, tmp_path, str(base), layout)
    for run_dir in ([base / "node0", base / "node1"] if layout == "node-local" else [base / "shared"]):
        found = sorted(d.name for d in (run_dir / "anchors").iterdir())
        assert found == ["step_00000000.dcp"], (run_dir, found)
        assert (run_dir / "anchors" / "step_00000000.dcp" / "meta.pt").is_file(), run_dir
        assert (run_dir / "anchors" / "step_00000000.dcp" / ".metadata").is_file(), run_dir


def _monitor_replica_worker(rank: int, world: int, init_file: str, query_norm: bool) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    from kotodama.monitoring.geometric import GeometricMonitor, MonitorConfig, MonitorSchedule
    from kotodama.training.fsdp import MonitorReplica

    _init(rank, world, init_file)
    ref = _reference(query_norm)
    assert ref.config.attn_res_query_norm == query_norm
    model = _sharded(ref, init_device_mesh("cpu", (world,)))
    batch = _batch(0, 0)  # the same batch on every rank: the sharded (rank-mean) gradient equals the plain one
    ref(batch, labels=batch)["loss"].backward()
    model(batch, labels=batch)["loss"].backward()

    replica = MonitorReplica(model, torch.device("cpu"), dtype=torch.float32)
    replica.refresh(with_grads=True)
    for (name, p), q in zip(ref.named_parameters(), replica.model.parameters()):
        assert torch.equal(p.detach(), q.detach()), name
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            assert _rel(q.grad, p.grad) < 1e-6, name

    probe = torch.cat([_batch(9, 0), _batch(10, 0)])  # 4 sequences, split over the ranks by the monitor
    cfg = dict(schedule=MonitorSchedule.fixed(1), sharded=True, tier1_probe_size=4)
    mon_ref = GeometricMonitor(ref, MonitorConfig(**cfg))
    mon_rep = GeometricMonitor(replica.model, MonitorConfig(**cfg))
    for m in (mon_ref, mon_rep):
        m.set_probe_batch(probe)
    sharp_ref, sharp_rep = mon_ref.compute_sharpness(0, n_sequences=4), mon_rep.compute_sharpness(0, n_sequences=4)
    assert sharp_ref and sharp_ref.keys() == sharp_rep.keys()
    for k in sharp_ref:
        if k != "eos/time_s":
            assert math.isclose(sharp_ref[k], sharp_rep[k], rel_tol=1e-5, abs_tol=1e-7), (k, sharp_ref[k], sharp_rep[k])
    replica.drop_grads()
    assert all(q.grad is None for q in replica.model.parameters())
    # the sharded model's masters are untouched by the replica's perturbations
    for (name, p), q in zip(ref.named_parameters(), model.parameters()):
        assert torch.equal(p.detach(), _full(q.detach())), name
    dist.destroy_process_group()


@pytest.mark.parametrize("query_norm", [False, True], ids=["plain-queries", "unit-queries"])
def test_monitor_replica_matches_the_unsharded_model(tmp_path, query_norm):
    _spawn(_monitor_replica_worker, 2, tmp_path, query_norm)


def test_monitor_replica_builds_off_the_target_device(monkeypatch):
    """The replica's init draws from CPU generators (energy routing's U, unit-norm routing queries), which CUDA refuses
    on a CUDA device. On CPU, torch.randn is made to refuse a generator on another device than the default one, as
    CUDA does, and the replica is built for 'meta': it must build off that device and then move there."""
    import dataclasses

    from kotodama.training.fsdp import MonitorReplica

    torch.manual_seed(0)
    source = KotodamaModel(dataclasses.replace(_cfg(query_norm=True), attn_res_energy_steps=2))
    randn = torch.randn

    def strict_randn(*args, generator=None, **kwargs):
        default = torch.get_default_device()
        if generator is not None and "device" not in kwargs and generator.device.type != default.type:
            raise RuntimeError(f"Expected a '{default.type}' device type for generator but found "
                               f"'{generator.device.type}'")
        return randn(*args, generator=generator, **kwargs)

    monkeypatch.setattr(torch, "randn", strict_randn)
    on_meta = MonitorReplica(source, torch.device("meta"), dtype=torch.float32)
    assert all(p.device.type == "meta" for p in on_meta.model.parameters())
    on_cpu = MonitorReplica(source, torch.device("cpu"), dtype=torch.float32)
    on_cpu.refresh()
    for (name, p), q in zip(source.named_parameters(), on_cpu.model.parameters()):
        assert torch.equal(p.detach(), q.detach()), name
    for (name, b), (_, c) in zip(source.named_buffers(), on_cpu.model.named_buffers()):
        assert torch.equal(b, c), name


def test_sharded_manager_refuses_unsharded_checkpoints(tmp_path):
    from kotodama.training.checkpoint import ShardedCheckpointManager

    (tmp_path / "step_00000010.pt").write_bytes(b"")
    mgr = ShardedCheckpointManager(tmp_path, rank=0)
    with pytest.raises(RuntimeError, match="unsharded"):
        mgr.load_latest(torch.nn.Linear(1, 1), None, None, torch.device("cpu"))  # type: ignore[arg-type]


# ── the rank-data guard ──────────────────────────────────────────────────────


def _guard_worker(rank: int, world: int, init_file: str, duplicate: bool) -> None:
    from kotodama.training.train import check_rank_batches_distinct

    _init(rank, world, init_file)
    ids = _batch(0, 0 if (duplicate and rank in (0, 2)) else rank)
    if duplicate:
        with pytest.raises(RuntimeError, match=r"\[\[0, 2\]\]"):
            check_rank_batches_distinct(ids, None, torch.device("cpu"), step=5, micro=1)
    else:
        digests = check_rank_batches_distinct(ids, None, torch.device("cpu"), step=5, micro=1)
        assert len(set(digests)) == world
    dist.destroy_process_group()


def _guard_failed_collective_worker(rank: int, world: int, init_file: str) -> None:
    from kotodama.training import train

    _init(rank, world, init_file)
    real = dist.all_gather

    def broken(outputs, tensor, group=None):  # a failed collective: receive buffers left as they were
        real(outputs, tensor, group=group)
        for t in outputs:
            t.fill_(-1)
    train.dist.all_gather = broken
    try:
        with pytest.raises(RuntimeError, match="communication failure"):
            train.check_rank_batches_distinct(_batch(0, rank), None, torch.device("cpu"), step=0, micro=0)
    finally:
        train.dist.all_gather = real
    dist.destroy_process_group()


def test_rank_data_guard_names_a_failed_collective(tmp_path):
    _spawn(_guard_failed_collective_worker, 2, tmp_path)


@pytest.mark.parametrize("duplicate", [False, True])
def test_rank_data_guard(duplicate, tmp_path):
    _spawn(_guard_worker, 3, tmp_path, duplicate)


def test_frozen_routing_queries_reads_the_b1_signature():
    from kotodama.training.train import frozen_routing_queries

    model = KotodamaModel(_cfg())  # fresh queries are zero; the first boundary layer's pre-attn one is frozen
    frozen = frozen_routing_queries(model)
    assert "layers.0.attn_res_query" not in frozen and "layers.1.mlp_res_query" in frozen
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("res_query") and ".mlp_" not in name:
                p.fill_(0.1)
    assert frozen_routing_queries(model) and all(".mlp_res_query" in n for n in frozen_routing_queries(model))

    unit = KotodamaModel(_cfg(query_norm=True))  # random directions, zero temperatures
    frozen = frozen_routing_queries(unit)
    assert frozen and all(n.endswith("res_query.0.temperature") for n in frozen)
    with torch.no_grad():
        for name, p in unit.named_parameters():
            if name.endswith("res_query.0.temperature") and "mlp_res_query" not in name:
                p.fill_(0.5)
    assert frozen_routing_queries(unit) and all("mlp_res_query" in n for n in frozen_routing_queries(unit))


def test_fsdp2_flag_refuses_unsupported_combinations():
    import argparse

    from kotodama.training.train import validate_fsdp2_args

    ok = argparse.Namespace(fsdp2=True, fsdp2_replicas=2, tp_size=1, fp8=False, fp8_recipe="tensorwise",
                            geo_monitor=False, inloop_evals="")
    validate_fsdp2_args(ok)
    validate_fsdp2_args(argparse.Namespace(**{**vars(ok), "inloop_evals": "riders,induction"}))
    validate_fsdp2_args(argparse.Namespace(**{**vars(ok), "fp8": True, "fp8_recipe": "mxfp8"}))
    validate_fsdp2_args(argparse.Namespace(**{**vars(ok), "geo_monitor": True}))  # runs on a replica
    for bad in (dict(tp_size=2), dict(fp8=True, fp8_recipe="tensorwise")):
        with pytest.raises(ValueError, match="does not support"):
            validate_fsdp2_args(argparse.Namespace(**{**vars(ok), **bad}))
    with pytest.raises(ValueError, match="needs --fsdp2"):
        validate_fsdp2_args(argparse.Namespace(fsdp2=False, fsdp2_replicas=2))
    with pytest.raises(ValueError, match="needs --fsdp2"):
        validate_fsdp2_args(argparse.Namespace(fsdp2=False, fsdp2_replicas=1, fsdp2_node_local_checkpoints=True))
    with pytest.raises(ValueError, match="needs --fsdp2"):
        validate_fsdp2_args(argparse.Namespace(fsdp2=False, fsdp2_replicas=1, fsdp2_replica0_checkpoints=True))
    with pytest.raises(ValueError, match="pick one"):
        validate_fsdp2_args(argparse.Namespace(**{**vars(ok), "fsdp2_node_local_checkpoints": True,
                                                  "fsdp2_replica0_checkpoints": True}))
