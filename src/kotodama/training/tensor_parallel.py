"""
Tensor parallelism for kotodama pretraining.

Manual TP with conjugate autograd communication primitives:
- Column-parallel (Q/K/V, gate/up): identity forward, all-reduce backward
- Row-parallel (O, down): all-reduce forward, identity backward

TP linear layers remain plain nn.Linear with sharded weights, preserving
compatibility with FP8 (torchao), torch.compile, and Liger kernels.
Communication ops live in parent module forwards (GQAttention, SwiGLUFFN).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


# ── Autograd communication primitives ──────────────────────────────────────
#
# Uses functional collectives (torch.distributed._functional_collectives)
# where possible — they return new tensors (no in-place mutation),
# have proper autograd integration, and don't cause torch.compile graph breaks.


class _CopyToModelParallelRegion(torch.autograd.Function):
    """Identity forward, all-reduce backward.

    At attention/FFN input: backward sums partial gradients from
    sharded projections (Q/K/V, gate/up) across TP ranks.
    """

    @staticmethod
    def forward(ctx, input: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        ctx.group = group
        return input

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad = grad_output.clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad, None


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """All-reduce forward, identity backward.

    At o_proj/down_proj output: sums partial matmul results across
    TP ranks into Replicated hidden states.
    """

    @staticmethod
    def forward(ctx, input: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        output = input.clone()
        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output, None


def copy_to_parallel_region(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Identity forward, all-reduce backward."""
    return _CopyToModelParallelRegion.apply(x, group)


def reduce_from_parallel_region(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """All-reduce forward, identity backward."""
    return _ReduceFromModelParallelRegion.apply(x, group)


# ── Process group creation ─────────────────────────────────────────────────


def create_process_groups(
    world_size: int,
    tp_size: int,
) -> tuple[dist.ProcessGroup, dist.ProcessGroup]:
    """Create tensor-parallel and data-parallel process groups.

    TP groups use contiguous ranks: TP=4 on 8 GPUs → [0,1,2,3], [4,5,6,7].
    DP groups span same-position ranks across TP groups: [0,4], [1,5], ...
    Under pure TP (tp_size == world_size) each DP group is one rank, so every
    TP peer is data-parallel rank 0 and reads the same batches, and the
    collectives over the DP group (the rank-data guard, the window deal)
    span the replicas only, never the TP peers.

    Returns (tp_group, dp_group).
    """
    if world_size % tp_size != 0:
        raise ValueError(
            f"world_size ({world_size}) must be divisible by tp_size ({tp_size})"
        )

    dp_size = world_size // tp_size
    rank = dist.get_rank()

    tp_group: Optional[dist.ProcessGroup] = None
    for start in range(0, world_size, tp_size):
        ranks = list(range(start, start + tp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            tp_group = group

    dp_group: Optional[dist.ProcessGroup] = None
    for tp_pos in range(tp_size):
        ranks = list(range(tp_pos, world_size, tp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            dp_group = group

    if tp_group is None or dp_group is None:
        raise RuntimeError(f"rank {rank} is in no TP or DP group (world_size {world_size}, tp_size {tp_size})")
    if dist.get_world_size(dp_group) != dp_size:
        raise RuntimeError(f"DP group of rank {rank} has {dist.get_world_size(dp_group)} ranks, expected {dp_size}")
    return tp_group, dp_group


# ── Weight sharding helpers ────────────────────────────────────────────────


def _column_shard_linear(
    parent: torch.nn.Module,
    attr_name: str,
    tp_rank: int,
    tp_size: int,
    tp_group: dist.ProcessGroup,
) -> None:
    """Shard a Linear's weight along output dim (dim 0) in-place.

    Column-parallel: each rank holds out_features/tp_size rows.
    Used for Q, K, V, gate, up projections.
    """
    linear = getattr(parent, attr_name)
    if linear.out_features % tp_size != 0:
        raise ValueError(
            f"{attr_name}: out_features ({linear.out_features}) "
            f"not divisible by tp_size ({tp_size})"
        )

    shard_size = linear.out_features // tp_size
    start = tp_rank * shard_size

    sharded = linear.weight.data[start : start + shard_size, :].contiguous()
    linear.weight = torch.nn.Parameter(sharded)
    linear.out_features = shard_size

    linear.weight._tp_shard_dim = 0
    linear.weight._tp_group = tp_group
    linear.weight._tp_size = tp_size
    linear.weight._tp_rank = tp_rank


def _row_shard_linear(
    parent: torch.nn.Module,
    attr_name: str,
    tp_rank: int,
    tp_size: int,
    tp_group: dist.ProcessGroup,
) -> None:
    """Shard a Linear's weight along input dim (dim 1) in-place.

    Row-parallel: each rank holds in_features/tp_size columns.
    Used for O, down projections.
    """
    linear = getattr(parent, attr_name)
    if linear.in_features % tp_size != 0:
        raise ValueError(
            f"{attr_name}: in_features ({linear.in_features}) "
            f"not divisible by tp_size ({tp_size})"
        )

    shard_size = linear.in_features // tp_size
    start = tp_rank * shard_size

    sharded = linear.weight.data[:, start : start + shard_size].contiguous()
    linear.weight = torch.nn.Parameter(sharded)
    linear.in_features = shard_size

    linear.weight._tp_shard_dim = 1
    linear.weight._tp_group = tp_group
    linear.weight._tp_size = tp_size
    linear.weight._tp_rank = tp_rank


# ── Model-level TP application ─────────────────────────────────────────────


def _unique_sublayers(model: torch.nn.Module, attr: str) -> list[torch.nn.Module]:
    """Each distinct ``layer.<attr>`` module of ``model.layers`` (``"attn"`` or ``"ffn"``), in layer order. A loop
    repeat's position aliases its core position's modules, so a shared module is listed once."""
    seen: set[int] = set()
    out: list[torch.nn.Module] = []
    for layer in model.layers:
        module = getattr(layer, attr)
        if id(module) not in seen:
            seen.add(id(module))
            out.append(module)
    return out


def apply_tensor_parallelism(
    model: torch.nn.Module,
    tp_group: dist.ProcessGroup,
) -> None:
    """Apply tensor parallelism to a KotodamaModel.

    Shards projection weights in-place and sets TP metadata on modules.
    Linear layers remain nn.Linear — no custom subclasses — preserving
    compatibility with FP8, torch.compile, and Liger.

    Column-parallel (shard output dim): Q, K, V, gate, up
    Row-parallel (shard input dim): O, down
    Replicated (unchanged): embeddings, LM head, norms, AttnRes queries

    A looped model's repeat positions share their core position's attention
    and FFN modules; each shared module is sharded once.
    """
    tp_rank = dist.get_rank(tp_group)
    tp_size = dist.get_world_size(tp_group)

    config = model.config
    if config.num_attention_heads % tp_size != 0:
        raise ValueError(
            f"num_attention_heads ({config.num_attention_heads}) "
            f"must be divisible by tp_size ({tp_size})"
        )
    if config.num_kv_heads % tp_size != 0:
        raise ValueError(
            f"num_kv_heads ({config.num_kv_heads}) "
            f"must be divisible by tp_size ({tp_size})"
        )

    for attn in _unique_sublayers(model, "attn"):
        # Attention: column-shard Q/K/V, row-shard O
        _column_shard_linear(attn, "q_proj", tp_rank, tp_size, tp_group)
        _column_shard_linear(attn, "k_proj", tp_rank, tp_size, tp_group)
        _column_shard_linear(attn, "v_proj", tp_rank, tp_size, tp_group)
        _row_shard_linear(attn, "o_proj", tp_rank, tp_size, tp_group)

        # Adjust local head counts
        attn.num_heads = config.num_attention_heads // tp_size
        attn.num_kv_heads = config.num_kv_heads // tp_size
        attn.num_kv_groups = attn.num_heads // attn.num_kv_heads

        # Set TP group for communication in forward pass
        attn.tp_group = tp_group

    for ffn in _unique_sublayers(model, "ffn"):
        # MLP: column-shard gate/up, row-shard down
        _column_shard_linear(ffn, "gate_proj", tp_rank, tp_size, tp_group)
        _column_shard_linear(ffn, "up_proj", tp_rank, tp_size, tp_group)
        _row_shard_linear(ffn, "down_proj", tp_rank, tp_size, tp_group)
        ffn.tp_group = tp_group

    if dist.get_rank() == 0:
        sharded = sum(
            p.numel() for p in model.parameters() if hasattr(p, "_tp_shard_dim")
        )
        replicated = sum(
            p.numel() for p in model.parameters() if not hasattr(p, "_tp_shard_dim")
        )
        logger.info(
            "TP=%d applied: %d sharded params (local), %d replicated params",
            tp_size,
            sharded,
            replicated,
        )


# ── Muon helper ────────────────────────────────────────────────────────────


def all_gather_along_dim(
    tensor: torch.Tensor,
    dim: int,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """All-gather tensor along a specific dimension across the TP group."""
    world_size = dist.get_world_size(group)
    if world_size == 1:
        return tensor

    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous(), group=group)
    return torch.cat(gathered, dim=dim)


# ── Checkpoint state: full tensors on disk, local shards in memory ─────────
#
# A TP checkpoint holds the unsharded model and optimizer state, the same file a run without TP writes: rank 0's TP
# group gathers every sharded tensor before the save, and on load each rank slices its own shard back out. The file
# therefore resumes at any TP size (1 included), and eval loaders read it as any other checkpoint.


def has_tp_shards(model: torch.nn.Module) -> bool:
    """True when ``model`` carries TP-sharded parameters (:func:`apply_tensor_parallelism` ran on it)."""
    return any(hasattr(p, "_tp_shard_dim") for p in model.parameters())


def _sharded_entries(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    """State-dict key -> TP-sharded parameter. Loop-aliased modules appear under every position's key."""
    return {k: v for k, v in model.state_dict(keep_vars=True).items() if hasattr(v, "_tp_shard_dim")}


def _full_shape(p: torch.nn.Parameter) -> torch.Size:
    shape = list(p.shape)
    shape[p._tp_shard_dim] *= p._tp_size
    return torch.Size(shape)


def _optimizer_params(opt: Any, sd: dict[str, Any]) -> list[tuple[torch.nn.Parameter, Any]]:
    """(param, state index) pairs of an optimizer and its state dict, in group order."""
    if "param_groups" not in sd or "state" not in sd:
        return []
    return [(p, idx) for group, saved in zip(opt.param_groups, sd["param_groups"])
            for p, idx in zip(group["params"], saved["params"])]


def tp_full_states(
    model: torch.nn.Module,
    optimizers: list[Any],
    keep: bool,
) -> Optional[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """The unsharded model state dict and optimizer state dicts of a TP model.

    Every sharded parameter, and every optimizer state tensor shaped like one (momentum, moments, fp32 masters), is
    all-gathered along its shard dim and moved to the CPU; replicated entries are returned as they are. Collective over the TP group that holds global rank 0; every rank calls it,
    and ranks outside that group return at once (DP replicas hold the same shards). Returns the states on the rank
    with ``keep`` set, None elsewhere. The live optimizer state is not modified."""
    ranks = [dist.get_process_group_ranks(p._tp_group) for p in model.parameters() if hasattr(p, "_tp_shard_dim")]
    if not ranks:
        raise ValueError("tp_full_states: the model has no TP-sharded parameters")
    if 0 not in ranks[0]:
        return None
    gathered: dict[int, torch.Tensor] = {}  # id(param) -> full tensor (one gather per loop-shared param)

    def full(t: torch.Tensor, p: torch.nn.Parameter) -> torch.Tensor:
        out = all_gather_along_dim(t.detach(), p._tp_shard_dim, p._tp_group)
        return out.cpu() if keep else out.new_empty(0)

    model_sd: dict[str, Any] = {}
    sharded = _sharded_entries(model)
    for k, v in model.state_dict().items():
        p = sharded.get(k)
        if p is None:
            model_sd[k] = v
            continue
        if id(p) not in gathered:
            gathered[id(p)] = full(v, p)
        model_sd[k] = gathered[id(p)]

    opt_sds: list[dict[str, Any]] = []
    for opt in optimizers:
        sd = opt.state_dict()
        state = dict(sd.get("state", {}))
        for p, idx in _optimizer_params(opt, sd):
            if not hasattr(p, "_tp_shard_dim") or not state.get(idx):
                continue
            state[idx] = {k: full(v, p) if torch.is_tensor(v) and v.shape == p.shape else v
                          for k, v in state[idx].items()}
        if "state" in sd:
            sd = {**sd, "state": state}
        opt_sds.append(sd)
    return (model_sd, opt_sds) if keep else None


def _local_shard(full: torch.Tensor, p: torch.nn.Parameter, what: str) -> torch.Tensor:
    if full.shape == p.shape and p._tp_size > 1:
        raise ValueError(
            f"{what} has the TP-local shard shape {tuple(p.shape)}, not the full shape {tuple(_full_shape(p))}: the "
            "checkpoint holds one TP rank's shards only, so the other ranks' shards are not in it")
    if full.shape != _full_shape(p):
        raise ValueError(f"{what} has shape {tuple(full.shape)}; this TP model expects {tuple(_full_shape(p))}")
    n = p.shape[p._tp_shard_dim]
    return full.narrow(p._tp_shard_dim, p._tp_rank * n, n).contiguous()


def tp_local_states(
    model: torch.nn.Module,
    model_sd: dict[str, Any],
    optimizers: list[Any],
    opt_sds: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """This rank's shards of an unsharded model state dict and optimizer state dicts (the inverse of
    :func:`tp_full_states`), ready for ``load_state_dict``. Raises on a sharded parameter's tensor that does not
    have the full shape, which includes a checkpoint holding one TP rank's local shards. Local; no collective."""
    out_model = dict(model_sd)
    for k, p in _sharded_entries(model).items():
        if k in out_model:
            out_model[k] = _local_shard(out_model[k], p, f"checkpoint tensor {k}")
    out_opts: list[dict[str, Any]] = []
    for opt, sd in zip(optimizers, opt_sds):
        state = dict(sd.get("state", {}))
        for p, idx in _optimizer_params(opt, sd):
            if not hasattr(p, "_tp_shard_dim"):
                continue
            key = idx if idx in state else str(idx)
            if not state.get(key):
                continue
            state[key] = {k: _local_shard(v, p, f"optimizer state {k!r} of parameter {idx}")
                          if torch.is_tensor(v) and v.shape in (p.shape, _full_shape(p)) else v
                          for k, v in state[key].items()}
        out_opts.append({**sd, "state": state} if "state" in sd else sd)
    return out_model, out_opts


# ── Post-backward gradient fixes for TP ────────────────────────────────────


def sync_tp_replicated_grads(
    model: torch.nn.Module,
    tp_group: dist.ProcessGroup,
) -> None:
    """Sync gradients for replicated params that see sharded activations.

    QK-norm weights operate per-head AFTER column-sharding, so each rank's
    gradient only reflects its local heads. Must all-reduce (SUM) to get
    the full gradient before the optimizer step. A norm shared by loop
    repeats is reduced once.
    """
    for attn in _unique_sublayers(model, "attn"):
        if not hasattr(attn, "q_norm"):
            continue
        for norm in (attn.q_norm, attn.k_norm):
            for p in norm.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=tp_group)


def tp_clip_grad_norm(
    model: torch.nn.Module,
    max_norm: float,
    tp_group: dist.ProcessGroup,
) -> torch.Tensor:
    """Gradient clipping that accounts for TP-sharded param norms.

    Sharded params have partial gradient norms on each rank. All-reduce
    the squared norms across the TP group before computing the global
    norm and clipping. The norm lives on the grads' device.
    """
    device = next((p.grad.device for p in model.parameters() if p.grad is not None), torch.device("cpu"))
    sharded_sq = torch.tensor(0.0, device=device)
    replicated_sq = torch.tensor(0.0, device=device)

    for p in model.parameters():
        if p.grad is None:
            continue
        norm_sq = p.grad.data.float().norm() ** 2
        if hasattr(p, "_tp_shard_dim"):
            sharded_sq += norm_sq
        else:
            replicated_sq += norm_sq

    dist.all_reduce(sharded_sq, op=dist.ReduceOp.SUM, group=tp_group)
    total_norm = (sharded_sq + replicated_sq).sqrt()

    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for p in model.parameters():
            if p.grad is not None:
                p.grad.data.mul_(clip_coef)

    return total_norm
