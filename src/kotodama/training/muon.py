"""
Muon optimizer for kotodama.

Muon (Momentum Orthogonalized by Newton-Schulz) performs steepest descent
under the spectral norm by orthogonalizing the momentum matrix. This treats
all singular directions of the weight space proportionally, resisting the
low-rank collapse that Adam-family optimizers promote.

Here this is a deliberate choice, on the hypothesis that
Muon's balanced spectral updates produce richer representational geometry
(more diverse dynamical motifs, higher shattering dimensionality).

Reference: MoonshotAI/Muon (github.com/MoonshotAI/Muon)
           Moonlight paper: Muon is Scalable for LLM Training
           Gram-NS coefficients: Dao-AILab/Gram-Newton-Schulz

Usage:
    optimizer = build_hybrid_optimizer(model, muon_config, adamw_config)
"""

from __future__ import annotations

import re

import logging
from typing import Any, Literal, Optional

import torch
from torch.optim import AdamW, Optimizer

from kotodama.training.fsdp import is_dtensor, shard_group, shard_rows

logger = logging.getLogger(__name__)


# ── NS coefficient presets ──────────────────────────────────────────────────
#
# Per-iteration (a, b, c) coefficients for the Newton-Schulz polar iteration:
#   X_{k+1} = (a_k I + b_k X_k X_k^T + c_k (X_k X_k^T)^2) X_k
#
# "original": Fixed coefficients from MoonshotAI/Muon, same polynomial every
#   iteration. Standard in all prior proxy ablations.
# "gram_ns": Per-iteration optimized from Gram-Newton-Schulz (Dao-AILab).
#   Earlier iterations more aggressive, later ones polish. Better convergence
#   in the same 5 iterations — free quality improvement.
# "polar_express": From the same repo, with safety factor adjustment (÷1.05
#   on a, ÷1.05^3 on b, ÷1.05^5 on c). More conservative than "gram_ns".

NS_COEFFICIENT_PRESETS: dict[str, list[tuple[float, float, float]]] = {
    "original": [
        (3.4445, -4.7750, 2.0315),
    ] * 5,
    "gram_ns": [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ],
    "polar_express": [
        (
            8.28721201814563 / 1.05,
            -23.595886519098837 / 1.05**3,
            17.300387312530933 / 1.05**5,
        ),
        (
            4.107059111542203 / 1.05,
            -2.9478499167379106 / 1.05**3,
            0.5448431082926601 / 1.05**5,
        ),
        (
            3.9486908534822946 / 1.05,
            -2.908902115962949 / 1.05**3,
            0.5518191394370137 / 1.05**5,
        ),
        (
            3.3184196573706015 / 1.05,
            -2.488488024314874 / 1.05**3,
            0.51004894012372 / 1.05**5,
        ),
        (
            2.300652019954817 / 1.05,
            -1.6689039845747493 / 1.05**3,
            0.4188073119525673 / 1.05**5,
        ),
    ],
}


def _resolve_ns_coefficients(
    preset: Optional[str],
    num_iterations: int,
) -> list[tuple[float, float, float]]:
    """Resolve NS coefficient preset name to per-iteration coefficient list."""
    if preset is None:
        preset = "original"
    if preset not in NS_COEFFICIENT_PRESETS:
        raise ValueError(
            f"Unknown NS coefficient preset '{preset}'. "
            f"Available: {list(NS_COEFFICIENT_PRESETS.keys())}"
        )
    coeffs = NS_COEFFICIENT_PRESETS[preset]
    if len(coeffs) < num_iterations:
        coeffs = coeffs + [coeffs[-1]] * (num_iterations - len(coeffs))
    return coeffs[:num_iterations]


def newton_schulz_orthogonalize(
    M: torch.Tensor,
    num_iterations: int = 5,
    ns_coefficients: Optional[str] = None,
) -> torch.Tensor:
    """
    Approximate orthogonalization via Newton-Schulz iteration.

    Computes the nearest orthogonal matrix to M (in Frobenius norm).
    Converges cubically — 5 iterations is typically sufficient.

    This is the core of Muon: by orthogonalizing the momentum,
    the update treats all singular directions equally.

    Args:
        M: 2D matrix to orthogonalize
        num_iterations: Number of NS iterations
        ns_coefficients: Coefficient preset name ("original", "gram_ns",
            "polar_express"). None defaults to "original".

    Optimizations from reference implementation (KellerJordan/Muon):
    - fp16 iterations (after fp32 normalization) for ~2x speedup
    - Tall-matrix transpose for faster convergence (NS converges
      faster when ncols >= nrows)
    """
    assert M.ndim == 2, f"Newton-Schulz requires 2D matrix, got {M.ndim}D"

    coeffs = _resolve_ns_coefficients(ns_coefficients, num_iterations)
    orig_dtype = M.dtype
    # Normalize in fp32 BEFORE the fp16 cast: momentum entries (~1e-7..1e-5) are
    # fp16 subnormals, and up to ~12% flush to zero if cast first.
    X = M.float()
    X = (X / X.norm().clamp_min(1e-30)).half()

    # Transpose tall matrices: NS converges faster when ncols >= nrows
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True

    for a, b, c in coeffs:
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X

    if transposed:
        X = X.T

    return X.to(orig_dtype)


def _batched_newton_schulz(
    M: torch.Tensor,
    num_iterations: int = 5,
    ns_coefficients: Optional[str] = None,
) -> torch.Tensor:
    """
    Batched Newton-Schulz orthogonalization.

    M: (batch, rows, cols) — all matrices must have the same shape.
    Returns: (batch, rows, cols) orthogonalized matrices.
    """
    coeffs = _resolve_ns_coefficients(ns_coefficients, num_iterations)
    orig_dtype = M.dtype
    # Per-matrix normalization in fp32 before the fp16 cast (see
    # newton_schulz_orthogonalize).
    X = M.float()
    norms = X.flatten(start_dim=-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
    X = (X / norms.clamp_min(1e-30)).half()

    # Transpose if tall
    transposed = False
    if X.shape[-2] > X.shape[-1]:
        X = X.transpose(-2, -1)
        transposed = True

    for a, b, c in coeffs:
        A = X @ X.transpose(-2, -1)  # batched matmul
        B = b * A + c * A @ A
        X = a * X + B @ X

    if transposed:
        X = X.transpose(-2, -1)

    return X.to(orig_dtype)


def _orthogonalize_by_shape(
    mats: dict[int, torch.Tensor],
    num_iterations: int,
    ns_coefficients: Optional[str],
) -> dict[int, torch.Tensor]:
    """Newton-Schulz every matrix in ``mats`` (index -> 2-D matrix), one batched call per shape.

    Matrices of one shape run as a single batched NS in index order; a shape with one matrix runs the 2-D kernel.
    Returns index -> orthogonalized matrix (the input dtype)."""
    shape_groups: dict[tuple[int, int], list[int]] = {}
    for i, M in mats.items():
        shape_groups.setdefault((M.shape[0], M.shape[1]), []).append(i)
    out: dict[int, torch.Tensor] = {}
    for indices in shape_groups.values():
        if len(indices) == 1:
            idx = indices[0]
            out[idx] = newton_schulz_orthogonalize(
                mats[idx], num_iterations=num_iterations, ns_coefficients=ns_coefficients)
        else:
            result = _batched_newton_schulz(
                torch.stack([mats[i] for i in indices]), num_iterations, ns_coefficients=ns_coefficients)
            for j, idx in enumerate(indices):
                out[idx] = result[j]
    return out


def assign_owners(shapes: list[tuple[int, int]], world: int) -> list[int]:
    """Owner rank per matrix for sharded Newton-Schulz: greedy on NS cost (rows * cols * min(rows, cols)), largest
    first, ties by index. Deterministic from the shapes alone, so every rank derives the same plan."""
    loads = [0] * world
    owner = [0] * len(shapes)
    order = sorted(range(len(shapes)),
                   key=lambda i: (-(shapes[i][0] * shapes[i][1] * min(shapes[i])), i))
    for i in order:
        r = loads.index(min(loads))
        owner[i] = r
        loads[r] += shapes[i][0] * shapes[i][1] * min(shapes[i])
    return owner


def orthogonalize_sharded(
    local_updates: list[torch.Tensor],
    shapes: list[tuple[int, int]],
    group: Any,
    world: int,
    rank: int,
    num_iterations: int,
    ns_coefficients: Optional[str],
) -> list[torch.Tensor]:
    """Newton-Schulz on row-sharded matrices: each rank passes its local rows of every update matrix (fp32) and gets
    back its local rows of the orthogonalized matrix (fp32).

    One all-to-all gathers each matrix's row shards onto its owner (:func:`assign_owners`), the owner orthogonalizes
    its matrices (batched by shape, as the replicated path does), and a second all-to-all returns every rank its rows.
    The return trip carries fp16, which is exact: NS computes in fp16 and only upcasts its result. Every rank of
    ``group`` must call this with the same matrices in the same order."""
    import torch.distributed as dist

    n = len(local_updates)
    if n == 0:
        return []
    rows = [shard_rows(s[0], world) for s in shapes]
    for i, u in enumerate(local_updates):
        if u.ndim != 2 or u.shape[0] != rows[i][rank] or u.shape[1] != shapes[i][1]:
            raise ValueError(f"matrix {i}: local shard {tuple(u.shape)} does not match rank {rank}'s rows "
                             f"{rows[i][rank]} x {shapes[i][1]} of global shape {shapes[i]} over {world} ranks")
    device = local_updates[0].device
    owner = assign_owners(shapes, world)
    owned = [i for i in range(n) if owner[i] == rank]

    # Gather: to peer k, my rows of every matrix k owns (index order).
    send_parts: list[torch.Tensor] = []
    in_splits: list[int] = []
    for k in range(world):
        mine = [local_updates[i].float().reshape(-1) for i in range(n) if owner[i] == k]
        send_parts.extend(mine)
        in_splits.append(sum(t.numel() for t in mine))
    send = torch.cat(send_parts) if send_parts else torch.empty(0, device=device)
    out_splits = [sum(rows[i][s] * shapes[i][1] for i in owned) for s in range(world)]
    recv = torch.empty(sum(out_splits), dtype=torch.float32, device=device)
    dist.all_to_all_single(recv, send, out_splits, in_splits, group=group)

    pieces: dict[int, list[torch.Tensor]] = {i: [] for i in owned}
    off = 0
    for s in range(world):
        for i in owned:
            k = rows[i][s] * shapes[i][1]
            pieces[i].append(recv[off:off + k].view(rows[i][s], shapes[i][1]))
            off += k
    full = {i: torch.cat(pieces[i], dim=0) for i in owned}
    orth = _orthogonalize_by_shape(full, num_iterations, ns_coefficients)

    # Scatter: to peer s, its rows of every matrix I own.
    back_parts: list[torch.Tensor] = []
    in2: list[int] = []
    for s in range(world):
        tot = 0
        for i in owned:
            start = sum(rows[i][:s])
            part = orth[i][start:start + rows[i][s]].to(torch.float16).reshape(-1)
            back_parts.append(part)
            tot += part.numel()
        in2.append(tot)
    send2 = torch.cat(back_parts) if back_parts else torch.empty(0, dtype=torch.float16, device=device)
    out2 = [sum(rows[i][rank] * shapes[i][1] for i in range(n) if owner[i] == k) for k in range(world)]
    recv2 = torch.empty(sum(out2), dtype=torch.float16, device=device)
    dist.all_to_all_single(recv2, send2, out2, in2, group=group)

    result: list[Optional[torch.Tensor]] = [None] * n
    off = 0
    for k in range(world):
        for i in range(n):
            if owner[i] != k:
                continue
            num = rows[i][rank] * shapes[i][1]
            result[i] = recv2[off:off + num].view(rows[i][rank], shapes[i][1]).float()
            off += num
    return result  # type: ignore[return-value]


class Muon(Optimizer):
    """
    Muon: Momentum Orthogonalized by Newton-Schulz.

    Applies to 2D weight matrices only. Uses Newton-Schulz iteration
    to orthogonalize the momentum matrix before stepping.

    Args:
        params: Parameters to optimize (must all be 2D)
        lr: Learning rate (typically 0.01-0.04 for LLM pretraining)
        momentum: Momentum coefficient (typically 0.95)
        nesterov: Whether to use Nesterov momentum
        weight_decay: Decoupled weight decay coefficient
        ns_iterations: Number of Newton-Schulz iterations (5 is standard)
        ns_coefficients: Coefficient preset for NS iteration. Options:
            "original" (MoonshotAI fixed), "gram_ns" (Dao-AILab per-iteration),
            "polar_express" (Dao-AILab conservative). None defaults to "original".
        fp32_master: keep an fp32 master copy + fp32 momentum per parameter and
            apply weight decay and the update there; the (bf16) parameter is
            refreshed from the master every step. Without it, on a bf16 model the
            decay factor (1 - lr*wd ≈ 0.9998) rounds back to 1.0 for every element
            (weight decay is a no-op) and late-training updates fall below the
            bf16 spacing of the grown weights. Off = the legacy bf16 path, kept
            bit-identical so existing lineages resume unchanged.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 0.03,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_iterations: int = 5,
        ns_coefficients: Optional[str] = None,
        distributed: bool = False,
        fp32_master: bool = False,
    ) -> None:
        self._fp32_master = fp32_master
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_iterations=ns_iterations,
        )
        super().__init__(params, defaults)
        self._ns_coefficients = ns_coefficients
        # Distributed NS: under DDP every rank holds identical grads, so
        # orthogonalizing every matrix on every rank is world_size-times
        # redundant work. When enabled, matrices are partitioned across ranks
        # (greedy by numel), each rank runs NS on its subset, and results are
        # broadcast — mathematically identical to local compute (same input
        # bytes, same kernel, one owner). Incompatible with TP-sharded params
        # (falls back to local compute with a one-time warning).
        self._distributed = distributed
        self._warned_tp_fallback = False
        _resolve_ns_coefficients(ns_coefficients, ns_iterations)  # validate early

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["ns_coefficients"] = self._ns_coefficients
        state["fp32_master"] = self._fp32_master
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load a Muon state dict. The legacy (bf16) path drops any saved ``master``: it never updates one, so a
        master it carried forward would go stale. The fp32-master path trusts a saved master only when it is fp32 and
        the state does not come from a legacy run; otherwise it rebuilds the master from the current parameters."""
        state_dict = dict(state_dict)
        ns_coeff = state_dict.pop("ns_coefficients", None)
        saved_fp32_master = state_dict.pop("fp32_master", None)
        if self._fp32_master:
            self._load_fp32_state(state_dict, trust_master=saved_fp32_master is not False)
        else:
            state_dict["state"] = {idx: {k: v for k, v in s.items() if k != "master"}
                                   for idx, s in state_dict["state"].items()}
            super().load_state_dict(state_dict)
        if ns_coeff is not None:
            if self._ns_coefficients is not None and self._ns_coefficients != ns_coeff:
                logger.warning(
                    "Muon ns_coefficients mismatch: checkpoint has '%s', "
                    "CLI has '%s'. Using checkpoint value for consistency.",
                    ns_coeff, self._ns_coefficients,
                )
            self._ns_coefficients = ns_coeff

    def _load_fp32_state(self, state_dict: dict[str, Any], trust_master: bool = True) -> None:
        """Dtype-preserving load: torch's default casts float state to the param
        dtype (bf16), which would silently re-break the master path on resume.

        A saved master is used only when ``trust_master`` holds and it is fp32. Any other master (one a legacy run
        carried forward, so it lags the weights) is replaced by the current parameters, upcast."""
        groups, saved_groups = self.param_groups, state_dict["param_groups"]
        if len(groups) != len(saved_groups) or any(
            len(g["params"]) != len(sg["params"]) for g, sg in zip(groups, saved_groups)
        ):
            raise ValueError("loaded Muon state dict has a different parameter layout")
        saved_state = state_dict["state"]
        legacy = False
        for group, saved_group in zip(groups, saved_groups):
            for k, v in saved_group.items():
                if k != "params":
                    group[k] = v
            for p, idx in zip(group["params"], saved_group["params"]):
                s = saved_state.get(idx, saved_state.get(str(idx)))
                if not s:
                    continue
                saved_master = s.get("master")
                if saved_master is not None and not (trust_master and saved_master.dtype == torch.float32):
                    saved_master = None
                if is_dtensor(p):  # sharded fp32 params are their own masters
                    if saved_master is not None:
                        p.copy_(saved_master)
                    self.state[p] = {"momentum_buffer": s["momentum_buffer"].detach().to(dtype=torch.float32)}
                    continue
                if saved_master is not None:
                    master = saved_master.detach().to(device=p.device, dtype=torch.float32)
                else:
                    legacy = True
                    master = p.detach().clone().to(torch.float32)
                buf = s["momentum_buffer"].detach().to(device=p.device, dtype=torch.float32)
                self.state[p] = {"momentum_buffer": buf, "master": master}
                p.copy_(master.to(p.dtype))
        if legacy:
            logger.warning(
                "Muon fp32_master: checkpoint had no usable fp32 masters (legacy bf16 state) — "
                "masters initialized from the current params, momentum upcast."
            )

    def _sharded_momentum_update(self, p: Any, momentum: float, nesterov: bool) -> torch.Tensor:
        """Momentum step on a row-sharded (DTensor) parameter's local rows; returns the local rows of the update.

        Sharded parameters are fp32 and are their own masters (FSDP2 casts them to bf16 for compute), so the state
        is the fp32 momentum alone, held as a DTensor with the parameter's layout."""
        if p.dtype != torch.float32:
            raise ValueError(f"sharded Muon needs fp32 parameters (they are the masters); got {p.dtype}")
        state = self.state[p]
        if len(state) == 0:
            state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
        buf = state["momentum_buffer"].to_local()
        grad = p.grad.to_local().float()
        buf.mul_(momentum).add_(grad)
        return momentum * buf + grad if nesterov else buf.clone()

    def _step_sharded(self, params: list[Any], updates: list[torch.Tensor], lr: float, weight_decay: float,
                      ns_iterations: int) -> None:
        """Orthogonalize row-sharded updates (:func:`orthogonalize_sharded`) and apply them to the local rows: the
        same decay, scale and step as the fp32-master path, on the full matrix's shape."""
        group, world, rank = shard_group(params[0])
        for p in params[1:]:
            if p.device_mesh != params[0].device_mesh or p.placements != params[0].placements:
                raise ValueError("sharded Muon: every parameter in a group must share one mesh and layout")
        shapes = [(int(p.shape[0]), int(p.shape[1])) for p in params]
        orth = orthogonalize_sharded(updates, shapes, group, world, rank, ns_iterations, self._ns_coefficients)
        for p, o, (rows, cols) in zip(params, orth, shapes):
            local = p.to_local()
            if weight_decay > 0:
                local.mul_(1 - lr * weight_decay)
            local.add_(o, alpha=-lr * max(1.0, (rows / cols) ** 0.5))

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            weight_decay = group["weight_decay"]
            ns_iterations = group["ns_iterations"]

            # Collect params with gradients and update momentum buffers
            params_with_grads: list[torch.Tensor] = []
            updates_to_orthogonalize: list[torch.Tensor] = []
            scales: list[float] = []
            tp_infos: list[Optional[dict[str, Any]]] = []
            sharded_params: list[torch.Tensor] = []
            sharded_updates: list[torch.Tensor] = []

            for p in group["params"]:
                if p.grad is None:
                    continue
                if is_dtensor(p):
                    sharded_params.append(p)
                    sharded_updates.append(self._sharded_momentum_update(p, momentum, nesterov))
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    if self._fp32_master:
                        state["momentum_buffer"] = torch.zeros_like(grad, dtype=torch.float32)
                        state["master"] = p.detach().clone().to(torch.float32)
                    else:
                        state["momentum_buffer"] = torch.zeros_like(grad)

                if self._fp32_master:
                    grad = grad.float()
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)

                if nesterov:
                    update = momentum * buf + grad
                else:
                    update = buf.clone()

                # TP: all-gather to full matrix for NS, compute scale from full shape
                tp_info: Optional[dict[str, Any]] = None
                if hasattr(p, "_tp_shard_dim"):
                    from kotodama.training.tensor_parallel import all_gather_along_dim
                    tp_info = {
                        "shard_dim": p._tp_shard_dim,
                        "group": p._tp_group,
                        "tp_rank": p._tp_rank,
                        "local_size": update.shape[p._tp_shard_dim],
                    }
                    update = all_gather_along_dim(update, p._tp_shard_dim, p._tp_group)

                updates_to_orthogonalize.append(update)
                params_with_grads.append(p)
                tp_infos.append(tp_info)
                scales.append(max(1.0, (update.shape[0] / update.shape[1]) ** 0.5))

            if sharded_params:
                self._step_sharded(sharded_params, sharded_updates, lr, weight_decay, ns_iterations)

            if not params_with_grads:
                continue

            # Decide whether this step runs distributed NS (see __init__ note).
            use_dist_ns = False
            if self._distributed:
                import torch.distributed as dist
                if any(info is not None for info in tp_infos):
                    if not self._warned_tp_fallback:
                        logger.warning(
                            "Muon distributed NS disabled: TP-sharded params present"
                        )
                        self._warned_tp_fallback = True
                elif dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                    use_dist_ns = True

            owned: Optional[set[int]] = None
            if use_dist_ns:
                # Greedy numel-balanced ownership — deterministic (same param
                # order and sizes on every rank), so all ranks agree without
                # communication.
                world_size = dist.get_world_size()
                my_rank = dist.get_rank()
                loads = [0] * world_size
                owner_of: list[int] = [0] * len(updates_to_orthogonalize)
                order = sorted(
                    range(len(updates_to_orthogonalize)),
                    key=lambda i: (-updates_to_orthogonalize[i].numel(), i),
                )
                for i in order:
                    r = loads.index(min(loads))
                    owner_of[i] = r
                    loads[r] += updates_to_orthogonalize[i].numel()
                owned = {i for i in range(len(owner_of)) if owner_of[i] == my_rank}

            # Batch NS by shape: group matrices with same shape
            # and orthogonalize them as a single batched operation.
            # Under TP, updates are already gathered to full shape,
            # so batching groups match the non-TP case.
            mine = {i: M for i, M in enumerate(updates_to_orthogonalize) if owned is None or i in owned}
            orthogonalized: list[Optional[torch.Tensor]] = [None] * len(updates_to_orthogonalize)
            for idx, orth in _orthogonalize_by_shape(mine, ns_iterations, self._ns_coefficients).items():
                orthogonalized[idx] = orth

            if use_dist_ns:
                # Non-owners receive; owners send. contiguous() — NS may
                # return transposed views, and broadcast requires dense.
                handles = []
                for i in range(len(updates_to_orthogonalize)):
                    if orthogonalized[i] is None:
                        orthogonalized[i] = torch.empty_like(updates_to_orthogonalize[i])
                    else:
                        orthogonalized[i] = orthogonalized[i].contiguous()
                    handles.append(
                        dist.broadcast(orthogonalized[i], src=owner_of[i], async_op=True)
                    )
                for h in handles:
                    h.wait()

            # Apply updates — slice TP params back to local shard
            for i, p in enumerate(params_with_grads):
                orth = orthogonalized[i]

                if tp_infos[i] is not None:
                    info = tp_infos[i]
                    start = info["tp_rank"] * info["local_size"]
                    orth = orth.narrow(
                        info["shard_dim"], start, info["local_size"]
                    ).contiguous()

                if self._fp32_master:
                    master = self.state[p]["master"]
                    if weight_decay > 0:
                        master.mul_(1 - lr * weight_decay)
                    master.add_(orth.to(torch.float32), alpha=-lr * scales[i])
                    p.copy_(master.to(p.dtype))
                    continue
                if weight_decay > 0:
                    p.mul_(1 - lr * weight_decay)
                p.add_(orth, alpha=-lr * scales[i])

        return loss


# AttnRes routing parameters by name: a plain query or UnitRoutingQuery's direction, and its temperature.
_RES_QUERY_RE = re.compile(r"_res_query(\.original)?$")
# The optimizer groups a module may declare for its parameters (build_hybrid_optimizer).
OPTIM_GROUPS = ("muon", "adamw", "adamw_no_wd")
_RES_TEMP_RE = re.compile(r"_res_query\.0\.temperature$")


def build_hybrid_optimizer(
    model: torch.nn.Module,
    muon_lr: float = 0.03,
    muon_momentum: float = 0.95,
    muon_weight_decay: float = 0.01,
    muon_ns_iterations: int = 5,
    muon_ns_coefficients: Optional[str] = None,
    muon_distributed: bool = False,
    adamw_lr: float = 6e-4,
    adamw_betas: tuple[float, float] = (0.9, 0.95),
    adamw_weight_decay: float = 0.1,
    adamw_no_decay_norms: bool = False,
    muon_fp32_master: bool = False,
    attn_group: bool = False,
    attn_layers: Optional[set[int]] = None,
    res_query_lr_scale: float = 1.0,
    res_query_temp_lr_scale: float = 1.0,
) -> tuple[Muon, "MasterAdamW"]:
    """
    Build hybrid Muon + AdamW optimizer for a transformer model.

    Muon handles all 2D weight matrices (Q/K/V/O projections, FFN weights).
    AdamW handles everything else (embeddings, norms, LM head if untied).

    ``adamw_no_decay_norms`` puts the RMSNorm/QK-norm gains in a second AdamW
    group with weight_decay=0: a gain's neutral value is 1, so decay toward 0
    dims channels (and softens attention via the QK gains) rather than
    regularizing. Off by default — a two-group state dict cannot resume a
    one-group checkpoint, and existing lineages must keep resuming.

    ``attn_group`` puts the attention projections (q/k/v/o) in their own Muon group tagged
    ``"attn"`` so :class:`HybridScheduler` can scale their LR separately (``attn_lr_scale``,
    e.g. protecting NCA-formed attention through a handoff). ``attn_layers`` restricts the group
    to those layer indices (e.g. shallow layers frozen during an NCA phase so its circuit forms
    deeper). Off by default — like the norm group, a two-group Muon state dict cannot resume a
    one-group checkpoint.

    ``res_query_lr_scale`` != 1 puts the AttnRes routing queries in their own AdamW group whose LR is that multiple
    of the AdamW LR (``lr_scale``, applied by :class:`HybridScheduler`). UnitRoutingQuery temperatures (the
    ``attn_res_query_norm`` model option) always get their own group, without weight decay (decay would pull every
    site's sharpness toward uniform routing), at the same ``lr_scale`` times ``res_query_temp_lr_scale``. A
    temperature LR multiple speeds the sharpness up the way a forward gain on the temperature does (AdamW steps
    are scale-free), without multiplying the temperature's gradient, so the global clip norm is unchanged.

    Returns separate optimizers that should both be stepped each training step.
    """
    if res_query_lr_scale <= 0:
        raise ValueError(f"res_query_lr_scale must be > 0, got {res_query_lr_scale}")
    if res_query_temp_lr_scale <= 0:
        raise ValueError(f"res_query_temp_lr_scale must be > 0, got {res_query_temp_lr_scale}")
    muon_params = []
    attn_params = []
    adamw_params = []
    norm_params = []
    query_params = []
    temp_params = []
    nowd_params = []

    # A module may declare its parameters' groups (an external FFN's routed leaves on AdamW, its biases without decay)
    # with kotodama_optim_groups() -> {local name: "muon" | "adamw" | "adamw_no_wd"}; declared names override the
    # rules below. Names, not parameter attributes, so the declaration survives FSDP2's parameter swap.
    declared: dict[str, str] = {}
    for mod_name, mod in model.named_modules():
        decl = getattr(mod, "kotodama_optim_groups", None)
        if callable(decl):
            for local, grp in decl().items():
                if grp not in OPTIM_GROUPS:
                    raise ValueError(f"{mod_name}.{local}: optimizer group {grp!r}; expected one of {OPTIM_GROUPS}")
                declared[f"{mod_name}.{local}" if mod_name else local] = grp

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in declared:
            grp = declared[name]
            if grp == "muon":
                if param.ndim != 2:
                    raise ValueError(f"{name}: declared for Muon but has shape {tuple(param.shape)} (Muon needs 2-D)")
                muon_params.append(param)
            elif grp == "adamw":
                adamw_params.append(param)
            else:
                nowd_params.append(param)
            continue
        # The energy-routing projection (attn_res_energy_U) is a routing parameter: AdamW, with the queries.
        if param.ndim == 2 and "embed" not in name and "lm_head" not in name and "res_energy" not in name:
            m_layer = re.search(r"layers\.(\d+)\.attn\.", name)
            if (attn_group and m_layer and name.endswith("_proj.weight")
                    and (attn_layers is None or int(m_layer.group(1)) in attn_layers)):
                attn_params.append(param)
            else:
                muon_params.append(param)
        elif _RES_TEMP_RE.search(name):
            temp_params.append(param)
        elif res_query_lr_scale != 1.0 and _RES_QUERY_RE.search(name):
            query_params.append(param)
        elif adamw_no_decay_norms and param.ndim == 1 and name.endswith("norm.weight"):
            norm_params.append(param)
        else:
            adamw_params.append(param)
    if res_query_lr_scale != 1.0 and not query_params:
        raise ValueError("res_query_lr_scale != 1 but the model has no AttnRes routing queries")

    if attn_group and not attn_params:
        raise ValueError("attn_group=True but no attention projection weights (*.attn.*_proj.weight) found")
    muon_count = sum(p.numel() for p in muon_params) + sum(p.numel() for p in attn_params)
    adamw_count = sum(p.numel() for p in adamw_params + norm_params + query_params + temp_params + nowd_params)
    if res_query_temp_lr_scale != 1.0 and not temp_params:
        raise ValueError("res_query_temp_lr_scale != 1 but the model has no UnitRoutingQuery temperatures "
                         "(attn_res_query_norm)")
    temp_lr_scale = res_query_lr_scale * res_query_temp_lr_scale
    total = muon_count + adamw_count

    # Only print on rank 0 (or when not distributed)
    try:
        import torch.distributed as dist
        should_print = not dist.is_initialized() or dist.get_rank() == 0
    except Exception:
        should_print = True

    if should_print:
        print(f"Muon params:  {muon_count:>12,} ({muon_count/total*100:.1f}%)")
        print(f"AdamW params: {adamw_count:>12,} ({adamw_count/total*100:.1f}%)")
        if norm_params:
            print(f"  of which no-decay norm gains: {len(norm_params)} tensors")
        if query_params:
            print(f"  of which AttnRes routing queries (LR x{res_query_lr_scale:g}): {len(query_params)} tensors")
        if temp_params:
            print(f"  of which AttnRes routing temperatures (no decay, LR x{temp_lr_scale:g}): "
                  f"{len(temp_params)} tensors")

    muon_groups: Any = muon_params
    if attn_group:
        muon_groups = [{"params": muon_params, "tag": "main"}, {"params": attn_params, "tag": "attn"}]
        if should_print:
            print(f"  of which attention projections (own group 'attn'): {len(attn_params)} tensors")
    muon_opt = Muon(
        muon_groups,
        lr=muon_lr,
        momentum=muon_momentum,
        nesterov=True,
        weight_decay=muon_weight_decay,
        ns_iterations=muon_ns_iterations,
        ns_coefficients=muon_ns_coefficients,
        distributed=muon_distributed,
        fp32_master=muon_fp32_master,
    )

    adamw_groups: list[dict[str, Any]] = [{"params": adamw_params}]
    if norm_params:
        adamw_groups.append({"params": norm_params, "weight_decay": 0.0})
    if query_params:
        adamw_groups.append({"params": query_params, "lr_scale": res_query_lr_scale})
    if temp_params:
        adamw_groups.append({"params": temp_params, "weight_decay": 0.0, "lr_scale": temp_lr_scale})
    if nowd_params:
        adamw_groups.append({"params": nowd_params, "weight_decay": 0.0})
    adamw_opt = MasterAdamW(
        adamw_groups,
        lr=adamw_lr,
        betas=adamw_betas,
        weight_decay=adamw_weight_decay,
    )

    return muon_opt, adamw_opt


class MasterAdamW(Optimizer):
    """AdamW with fp32 master weights + fp32 moments for low-precision params.

    THE BUG THIS EXISTS FOR: under pure-bf16 training, AdamW's ~6e-4 steps on
    RMSNorm/QK-norm gains sitting at 1.0 round away entirely (bf16 spacing at
    1.0 is 0.0039), so every norm gain stays BIT-FROZEN at its init for the
    whole run (the shipped 3B's did). Here updates accumulate in an fp32
    master; the (possibly bf16) module param is refreshed from the master each
    step, so quantization cannot eat sub-spacing progress. The Muon side is unaffected by design:
    its orthogonalized updates are orders of magnitude above bf16 spacing
    (verified empirically — the 3B's matrices drifted on schedule).

    Semantics match ``torch.optim.AdamW`` (decoupled weight decay, bias
    correction) so fp32 trajectories are comparable; the master IS the
    trajectory, the param is its low-precision view.

    ``load_state_dict`` is custom: torch's default policy casts floating
    state to the PARAM dtype on load, which would silently downcast the
    masters to bf16 on every resume — reintroducing the bug through
    checkpointing. Legacy states from stock AdamW load gracefully: masters
    initialize from the current (quantized) params and moments upcast, with
    a warning.
    """

    def __init__(self, params: Any, lr: float = 6e-4,
                 betas: tuple[float, float] = (0.9, 0.95),
                 eps: float = 1e-8, weight_decay: float = 0.1) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                sharded = is_dtensor(p)
                if len(state) == 0:
                    state["step"] = 0
                    if sharded:
                        # A sharded fp32 parameter is its own master; moments share its layout.
                        if p.dtype != torch.float32:
                            raise ValueError(f"sharded MasterAdamW needs fp32 parameters; got {p.dtype}")
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    else:
                        state["master"] = p.detach().clone().to(torch.float32)
                        state["exp_avg"] = torch.zeros_like(state["master"])
                        state["exp_avg_sq"] = torch.zeros_like(state["master"])
                if sharded:
                    master = p.to_local()
                    m, v = state["exp_avg"].to_local(), state["exp_avg_sq"].to_local()
                    grad = p.grad.to_local().detach().to(torch.float32)
                else:
                    master = state["master"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    grad = p.grad.detach().to(torch.float32)
                state["step"] += 1
                t = state["step"]
                if wd != 0:
                    master.mul_(1.0 - lr * wd)
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t
                denom = (v.sqrt() / (bc2 ** 0.5)).add_(eps)
                master.addcdiv_(m, denom, value=-lr / bc1)
                if not sharded:
                    p.copy_(master.to(p.dtype))
        return loss

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Dtype-preserving load (masters/moments stay fp32; legacy upcasts)."""
        groups = self.param_groups
        saved_groups = state_dict["param_groups"]
        if len(groups) != len(saved_groups) or any(
            len(g["params"]) != len(sg["params"])
            for g, sg in zip(groups, saved_groups)
        ):
            raise ValueError("loaded state dict has a different parameter layout")
        saved_state = state_dict["state"]
        legacy = False
        for group, saved_group in zip(groups, saved_groups):
            for k, v in saved_group.items():
                if k != "params":
                    group[k] = v
            for p, idx in zip(group["params"], saved_group["params"]):
                s = saved_state.get(idx, saved_state.get(str(idx)))
                if not s:
                    continue
                step = s.get("step", 0)
                new: dict[str, Any] = {
                    "step": int(step.item() if torch.is_tensor(step) else step)
                }
                if is_dtensor(p):  # sharded fp32 params are their own masters
                    if "master" in s:
                        p.copy_(s["master"])
                    for key in ("exp_avg", "exp_avg_sq"):
                        new[key] = (s[key].detach().to(dtype=torch.float32) if key in s
                                    else torch.zeros_like(p, dtype=torch.float32))
                    self.state[p] = new
                    continue
                if "master" in s:
                    new["master"] = s["master"].detach().to(
                        device=p.device, dtype=torch.float32)
                else:  # stock-AdamW checkpoint
                    legacy = True
                    new["master"] = p.detach().clone().to(torch.float32)
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in s:
                        new[key] = s[key].detach().to(
                            device=p.device, dtype=torch.float32)
                    else:
                        new[key] = torch.zeros_like(new["master"])
                self.state[p] = new
                p.copy_(new["master"].to(p.dtype))
        if legacy:
            logger.warning(
                "MasterAdamW: legacy optimizer state had no fp32 masters — "
                "initialized them from the current (quantized) params; "
                "sub-spacing progress before this resume is not recoverable."
            )


def decay_start_step(total_steps: int, decay_start_pct: float) -> int:
    """First step of the WSD decay phase: the LR multiplier is 1.0 (after warmup)
    for steps below it and decays to zero from it to ``total_steps``."""
    return int(total_steps * decay_start_pct)


class HybridScheduler:
    """
    WSD (Warmup-Stable-Decay) schedule applied to both Muon and AdamW.

    Both optimizers follow the same schedule shape but with different base LRs. A group of the first optimizer
    that carries ``lr_mult`` gets that multiple of its base LR (an optimizer with per-group rates in that slot).

    The multiplier is never negative. Past ``total_steps`` it holds its value at ``total_steps``. When the warmup
    runs past the decay start, the warmup ramp runs to its end and the multiplier then steps down onto the decay
    curve at that step's progress; the constructor logs a warning for that case.
    """

    def __init__(
        self,
        muon_opt: Muon,
        adamw_opt: AdamW,
        warmup_steps: int = 2000,
        total_steps: int = 100000,
        decay_start_pct: float = 0.90,
        decay_type: str = "sqrt",
        attn_lr_scale: float = 1.0,
        attn_lr_scale_steps: int = 0,
    ) -> None:
        if attn_lr_scale < 0:
            raise ValueError(f"attn_lr_scale must be >= 0, got {attn_lr_scale}")
        if attn_lr_scale != 1.0 and attn_lr_scale_steps > 0 and not any(
                g.get("tag") == "attn" for g in muon_opt.param_groups):
            raise ValueError("attn_lr_scale needs the optimizer built with attn_group=True")
        self.attn_lr_scale = attn_lr_scale
        self.attn_lr_scale_steps = attn_lr_scale_steps
        self.muon_opt = muon_opt
        self.adamw_opt = adamw_opt
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.decay_start_step = decay_start_step(total_steps, decay_start_pct)
        self.decay_type = decay_type
        if warmup_steps > self.decay_start_step:
            logger.warning(
                "HybridScheduler: warmup (%d steps) runs past the decay start (step %d): the LR ramps until step %d, "
                "then drops to the decay curve's value there (multiplier %.4f)",
                warmup_steps, self.decay_start_step, warmup_steps, self.get_lr_multiplier(warmup_steps),
            )

        # Store base LRs
        self.muon_base_lr = muon_opt.defaults["lr"]
        self.adamw_base_lr = adamw_opt.defaults["lr"]

    def phase(self, step: int) -> Literal["warmup", "plateau", "decay"]:
        """The learning-rate phase of a zero-based optimizer step."""
        if step < self.warmup_steps:
            return "warmup"
        return "plateau" if step < self.decay_start_step else "decay"

    def get_lr_multiplier(self, step: int) -> float:
        phase = self.phase(step)
        if phase == "warmup":
            return step / self.warmup_steps
        elif phase == "plateau":
            return 1.0
        else:
            # Beyond the schedule the decay stays at its endpoint.
            decay_steps = self.total_steps - self.decay_start_step
            progress = min((step - self.decay_start_step) / max(decay_steps, 1), 1.0)

            if self.decay_type == "sqrt":
                mult = 1.0 - progress ** 0.5
            elif self.decay_type == "linear":
                mult = 1.0 - progress
            elif self.decay_type == "cosine":
                mult = 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())
            else:
                raise ValueError(f"Unknown decay type: {self.decay_type}")
            return max(mult, 0.0)

    def step(self, step: int) -> None:
        mult = self.get_lr_multiplier(step)
        for group in self.muon_opt.param_groups:
            scale = (self.attn_lr_scale if group.get("tag") == "attn" and step < self.attn_lr_scale_steps
                     else 1.0)
            group["lr"] = self.muon_base_lr * mult * scale * group.get("lr_mult", 1.0)
        for group in self.adamw_opt.param_groups:
            group["lr"] = self.adamw_base_lr * mult * group.get("lr_scale", 1.0)

    def get_last_lr(self) -> dict[str, float]:
        muon_lr = (
            self.muon_opt.param_groups[0]["lr"]
            if self.muon_opt.param_groups
            else 0.0
        )
        adamw_lr = (
            self.adamw_opt.param_groups[0]["lr"]
            if self.adamw_opt.param_groups
            else 0.0
        )
        return {"muon_lr": muon_lr, "adamw_lr": adamw_lr}


class StrandDeltaMuon(Optimizer):
    """Muon for per-strand low-rank deltas (kotodama.model.strands.StrandDelta): parameters of shape (K, a, b), the
    strand on dim 0 and the rank on the smaller of a, b.

    ``joint=False``: one orthogonalised step per strand (batched Newton-Schulz over the K matrices).
    ``joint=True``: the K strands' momenta are stacked along the rank axis into one (K·r × d) or (d × K·r) matrix and
    orthogonalised together. In both modes each strand's step is then rescaled to Frobenius norm √r (an exact rank-r
    orthogonal matrix; Newton-Schulz lands near it), so the modes differ in direction only. When every strand's momentum is the same, the stack is
    1_K ⊗ G with msign (1_K / √K) ⊗ msign(G), and after the rescale both modes take the same step.
    When the strands' momenta are mutually orthogonal, each block is already unit size and both modes again agree. In
    between, directions where strands differ have small singular values in the stack, and the joint orthogonalisation
    raises them to full size within each strand's step.

    The scale is Muon's max(1, √(rows / cols)) of one strand's matrix in both modes. Parameters keep an fp32 master and
    fp32 momentum, and ``load_state_dict`` keeps both fp32 (torch's default load casts them to the parameter dtype).
    """

    def __init__(self, params: Any, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True,
                 weight_decay: float = 0.0, joint: bool = True, ns_iterations: int = 5,
                 ns_coefficients: Optional[str] = None) -> None:
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay, joint=joint,
                        ns_iterations=ns_iterations)
        super().__init__(params, defaults)
        self._ns_coefficients = ns_coefficients
        _resolve_ns_coefficients(ns_coefficients, ns_iterations)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 3:
                    raise ValueError(f"StrandDeltaMuon takes (K, a, b) parameters, got shape {tuple(p.shape)}")

    @staticmethod
    def _stack(u: torch.Tensor) -> torch.Tensor:
        k, a, b = u.shape
        return u.reshape(k * a, b) if a <= b else u.permute(1, 0, 2).reshape(a, k * b)

    @staticmethod
    def _unstack(m: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        k, a, b = shape
        return m.reshape(k, a, b) if a <= b else m.reshape(a, k, b).permute(1, 0, 2)

    def _ns_fp32(self, x: torch.Tensor, ns_iterations: int) -> torch.Tensor:
        """Newton-Schulz in fp32 on (..., rows, cols): the stacks are small, and fp16 would round away (then amplify)
        between-strand differences near its precision."""
        x = x.float()
        x = x / x.flatten(-2).norm(dim=-1).clamp_min(1e-30)[..., None, None]
        tall = x.shape[-2] > x.shape[-1]
        if tall:
            x = x.transpose(-2, -1)
        for a, b, c in _resolve_ns_coefficients(self._ns_coefficients, ns_iterations):
            g = x @ x.transpose(-2, -1)
            x = a * x + (b * g + c * g @ g) @ x
        return x.transpose(-2, -1) if tall else x

    def orthogonalize(self, u: torch.Tensor, joint: bool, ns_iterations: int) -> torch.Tensor:
        """(K, a, b) update -> its orthogonalised form (before the learning rate and the shape scale)."""
        o = (self._unstack(self._ns_fp32(self._stack(u), ns_iterations), u.shape) if joint
             else self._ns_fp32(u, ns_iterations))
        # every strand's step at the Frobenius norm √r of an exact rank-r orthogonal matrix, in both modes
        r = min(u.shape[1], u.shape[2])
        norms = o.flatten(1).norm(dim=1)[:, None, None]
        return torch.where(norms > 1e-12, o * (r ** 0.5 / norms.clamp_min(1e-12)), torch.zeros_like(o))

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Dtype-preserving load: masters and momentum stay fp32, and each parameter is set from its master. A state
        without a master takes the current parameter, upcast."""
        groups, saved_groups = self.param_groups, state_dict["param_groups"]
        if len(groups) != len(saved_groups) or any(
            len(g["params"]) != len(sg["params"]) for g, sg in zip(groups, saved_groups)
        ):
            raise ValueError("loaded StrandDeltaMuon state dict has a different parameter layout")
        saved_state = state_dict["state"]
        for group, saved_group in zip(groups, saved_groups):
            for k, v in saved_group.items():
                if k != "params":
                    group[k] = v
            for p, idx in zip(group["params"], saved_group["params"]):
                s = saved_state.get(idx, saved_state.get(str(idx)))
                if not s:
                    continue
                master = (s["master"].detach().to(device=p.device, dtype=torch.float32) if "master" in s
                          else p.detach().clone().float())
                buf = s["momentum_buffer"].detach().to(device=p.device, dtype=torch.float32)
                self.state[p] = {"momentum_buffer": buf, "master": master}
                p.copy_(master.to(p.dtype))

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    st["master"] = p.detach().clone().float()
                g = p.grad.float()
                buf = st["momentum_buffer"]
                buf.mul_(mom).add_(g)
                u = mom * buf + g if group["nesterov"] else buf.clone()
                o = self.orthogonalize(u, group["joint"], group["ns_iterations"])
                scale = max(1.0, (p.shape[1] / p.shape[2]) ** 0.5)
                master = st["master"]
                if wd > 0:
                    master.mul_(1 - lr * wd)
                master.add_(o, alpha=-lr * scale)
                p.copy_(master.to(p.dtype))
        return loss
