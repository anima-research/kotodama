"""
Distributed training script for kotodama.

Launch with torchrun::

    torchrun --nproc_per_node=8 -m kotodama.training.train \\
        --data_path data/fineweb_sample.bin \\
        --checkpoint_dir checkpoints/proxy_p1 \\
        --model_size proxy \\
        --total_tokens 6_000_000_000

For testing without data::

    torchrun --nproc_per_node=1 -m kotodama.training.train \\
        --random_data --model_size smoke --total_steps 100

Uses DDP for gradient synchronization.  Muon's Newton-Schulz
orthogonalization operates on the full (replicated) weight matrices
after DDP all-reduces the gradients.  This is correct and simple — no
FSDP sharding complications.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import logging
import math
import os
import queue
import re
import sys
import threading
import time
import warnings
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Suppress Inductor's verbose "Online softmax is disabled" warnings — fires per
# subgraph and floods logs.  Must be AFTER `import torch` (torch resets filters).
warnings.filterwarnings("ignore", message="Online softmax", module=r"torch\._inductor")

# Project imports — put src/ on sys.path so a direct script launch resolves `kotodama`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from kotodama.model.init_schemes import SCHEMES as _INIT_SCHEMES
from kotodama.data.dataset import (
    MixedTokenDataset,
    RandomTokenDataset,
    TokenizedDataset,
    collate_packed,
)
from kotodama import presets
from kotodama.data import resume as data_resume
from kotodama.data.curation.manifest import fingerprint
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.monitoring.geometric import (
    LAYER_RE as _LAYER_RE,
    ROUTER_RE as _ROUTER_RE,
    SHARPNESS_SPLITS,
    GeometricMonitor,
    MonitorConfig,
    MonitorSchedule,
    is_layer_projection,
)
from kotodama.monitoring.wandb_callback import WandbLogger
from kotodama.training.balance import rebalance_step
from kotodama.training.checkpoint import (
    AsyncCheckpointManager,
    CheckpointManager,
    SIGTERMHandler,
    ShardedCheckpointManager,
    TokenThresholds,
    _reports,
    averaging_recipe,
    capture_rank_rng,
    check_weight_routing,
    load_checkpoint_file,
    parse_save_schedule,
    parse_token_count,
    restore_rank_rng,
    save_weights_only,
    start_trajectory,
)
from kotodama.training.inloop import InloopConfig, InloopEvaluator
from kotodama.training.metric_delivery import MetricDelivery
from kotodama.training.fsdp import is_dtensor, replicate_group, tensor_stats
from kotodama.training.muon import HybridScheduler, build_hybrid_optimizer, decay_start_step

logger = logging.getLogger(__name__)


def mix_window_seqs(spec: str | None, tokens_per_seq_step: int) -> tuple[int, int] | None:
    """'START:END' in global tokens -> [start, end) in per-rank sequence index (each rank emits one
    sequence per ``tokens_per_seq_step`` = seq_len * dp_size global tokens). None/'' = no window."""
    if not spec:
        return None
    try:
        a, b = spec.split(":")
    except ValueError as e:
        raise ValueError(f"--mix_window {spec!r} is not START:END") from e
    start = 0 if a.strip() in ("0", "") else parse_token_count(a)
    end = parse_token_count(b)
    if not 0 <= start < end:
        raise ValueError(f"--mix_window {spec!r}: need 0 <= START < END")
    return start // tokens_per_seq_step, end // tokens_per_seq_step


# ── Scheduler metrics (lightweight, no dependency) ────────────────────────────

_hm_job_id = os.environ.get("KOTODAMA_SCHEDULER_JOB_ID")
# Several trainings in one scheduler job (gate scripts run arms back to back): a per-run label prefixed to every key
# gives each run its own series instead of every run's step 0..N drawn over one another.
_hm_prefix = os.environ.get("KOTODAMA_SCHEDULER_METRIC_PREFIX", "").strip("/")
# Only the background sender talks to the scheduler. Concurrent producers share one job queue.
_HM_QUEUE_MAX = 4096
_hm_queue: MetricDelivery | None = None
_hm_lock = threading.Lock()


def _hm_enqueue(step: int | None, fields: dict[str, Any]) -> None:
    global _hm_queue
    if not _hm_job_id or not fields or os.environ.get("RANK", "0") != "0":
        return
    with _hm_lock:
        if _hm_queue is None or getattr(_hm_queue, "pid", os.getpid()) != os.getpid():
            import atexit
            try:
                sender = MetricDelivery(_hm_job_id, _hm_prefix, _HM_QUEUE_MAX)
            except (RuntimeError, OSError) as exc:
                logger.warning("Scheduler thread unavailable, dropping post at %s (%s)", step, type(exc).__name__)
                return
            _hm_queue = sender
            atexit.register(sender.close)
        _hm_queue.put_nowait((step, fields))


def hm_flush(timeout: float = 30.0) -> None:
    """Wait up to the caller's deadline. Pending entries continue to retry in the background."""
    if _hm_queue is not None and _hm_queue.pid == os.getpid() and not _hm_queue.flush(timeout):
        logger.warning("Scheduler telemetry flush timed out with pending posts")


def hm_log(step: int, **metrics: float) -> None:
    """Queue a metric update on rank zero. Multiple calls at one step merge by key."""
    if not _hm_job_id:
        return
    clean = {(f"{_hm_prefix}/{k}" if _hm_prefix else k): v for k, v in metrics.items() if v is not None}
    _hm_enqueue(step, clean)


_SECRETISH = re.compile(r"(key|secret|passw|auth|credential|_token$|^token$)", re.I)


def data_parallel_rank(rank: int, dp_group: Any) -> int:
    """This process's data-partition index.

    Under TP, TP peers must share data, so the rank inside the DP group is used (0 on every rank under pure TP,
    whose DP groups are single ranks). Without TP (``dp_group is None``) every DDP rank is its own data-parallel
    replica: its global rank."""
    if dp_group is not None:
        return dist.get_rank(dp_group)
    return rank


@torch.no_grad()
def fold_attn_res_gains_after_load(model: KotodamaModel, optimizers: list[torch.optim.Optimizer]) -> int:
    """``model.fold_attn_res_gains()`` on a model whose optimizers already hold fp32 masters (a full resume).

    The fold edits the queries and gains in place. Each optimizer master of a parameter the fold changed is set to
    the folded value, so the next step continues from the fold instead of writing the unfolded master back. Masters of
    the other parameters are left as they are. Returns how many sites had a gain != 1."""
    changed = [t for query, norm in model._attn_res_query_norm_pairs() if not bool((norm.weight == 1).all())
               for t in (query, norm.weight)]
    folded = model.fold_attn_res_gains()
    if changed:
        ids = {id(t) for t in changed}
        for opt in optimizers:
            for group in opt.param_groups:
                for param in group["params"]:
                    st = opt.state.get(param)
                    if id(param) in ids and st and "master" in st:
                        st["master"].copy_(param.detach())
    return folded


@torch.no_grad()
def held_out_loss(model: torch.nn.Module, batches: Iterator[Any], max_batches: int, device: torch.device,
                  flex_mask_builder: Optional["_FlexBlockMaskBuilder"] = None,
                  group: Optional[Any] = None) -> Optional[tuple[float, int]]:
    """Mean loss over up to ``max_batches`` held-out batches per rank, averaged over every batch of every rank in
    ``group`` (an all-reduced sum and count), so every rank returns the same global value with the global batch count.
    None when no rank had a batch. The forward takes the FlexAttention block mask the training forward takes. Every
    rank in ``group`` must call this."""
    totals = torch.zeros(2, dtype=torch.float64, device=device)  # (sum of batch losses, batch count)
    for _ in range(max_batches):
        try:
            batch = next(batches)
        except StopIteration:
            break
        if isinstance(batch, dict):
            input_ids = batch["input_ids"].to(device)
            cu_sq = batch.get("cu_seqlens", None)
            if cu_sq is not None:
                cu_sq = cu_sq.to(device)
            ms = batch.get("max_seqlen", None)
            pos = batch.get("position_ids", None)
            if pos is not None:
                pos = pos.to(device)
        else:
            input_ids = batch.to(device)
            cu_sq = ms = pos = None
        block_mask = flex_mask_builder.build(pos) if flex_mask_builder is not None and pos is not None else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(
                input_ids, labels=input_ids,
                cu_seqlens=cu_sq, max_seqlen=ms, position_ids=pos, block_mask=block_mask,
            )
        totals[0] += output["loss"].detach().to(torch.float64)
        totals[1] += 1
    if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
        dist.all_reduce(totals, group=group)
    total, count = totals.tolist()
    if count == 0:
        return None
    return total / count, int(count)


class GcTimer:
    """Counts and times the cyclic garbage collector's passes by generation (a ``gc.callbacks`` hook): a full
    (generation 2) pass rescans every tracked object, so a large long-lived object graph turns into periodic stalls.
    :meth:`take` returns the totals since the last call as ``gc/gen{0,1,2}_{count,ms}`` and resets them."""

    def __init__(self) -> None:
        self._t0: Optional[float] = None
        self.count = [0, 0, 0]
        self.ms = [0.0, 0.0, 0.0]

    def __call__(self, phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            self._t0 = time.perf_counter()
        elif self._t0 is not None:
            g = min(int(info.get("generation", 2)), 2)
            self.count[g] += 1
            self.ms[g] += (time.perf_counter() - self._t0) * 1e3
            self._t0 = None

    def take(self) -> dict[str, float]:
        out = {f"gc/gen{g}_{k}": float(v[g]) for g in range(3) for k, v in (("count", self.count), ("ms", self.ms))}
        self.count, self.ms = [0, 0, 0], [0.0, 0.0, 0.0]
        return out


class SideTimer:
    """Wall time spent on work between training steps (evals, probes, saves) inside one log window.

    Each ``with timer():`` block is bracketed by device synchronization when ``sync`` is set, so queued training
    kernels count as training and the block's own kernels count as side work. :meth:`rates` divides by the training
    time alone for ``tokens_per_sec`` and by the whole window for ``tokens_per_sec_wall``, then resets."""

    def __init__(self, sync: Optional[Callable[[], None]] = None) -> None:
        self._sync = sync
        self.seconds = 0.0

    @contextmanager
    def __call__(self) -> Iterator[None]:
        if self._sync is not None:
            self._sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self._sync is not None:
                self._sync()
            self.seconds += time.perf_counter() - t0

    def rates(self, tokens: int, steps: int, elapsed: float) -> dict[str, float]:
        side = min(self.seconds, elapsed)
        self.seconds = 0.0
        train = max(elapsed - side, 1e-6)
        return {"tokens_per_sec": tokens / train, "tokens_per_sec_wall": tokens / max(elapsed, 1e-6),
                "iters_per_sec": steps / train, "step_time_s": train / max(steps, 1), "side_s": side}


def unwrap_ddp(model: torch.nn.Module) -> torch.nn.Module:
    """The module inside a DDP wrapper (the model itself otherwise). Work that runs on some ranks only, such as the
    rank-0 geometric monitor's probe forwards, goes through this: a forward through the wrapper broadcasts the
    buffers from rank 0, a collective that the other ranks never join, so it pairs with their next collective and
    the job deadlocks."""
    return model.module if isinstance(model, DDP) else model


def freeze_long_lived_objects() -> int:
    """Collect once, then move every object still alive into the collector's permanent generation (``gc.freeze``),
    so later full collections scan only what was made since. Run after the first step, when the model, the compiled
    graphs and the data index exist: a full pass over them takes seconds. Returns the number of frozen objects."""
    gc.collect()
    gc.freeze()
    return gc.get_freeze_count()


def batch_digest(ids: torch.Tensor) -> int:
    """64-bit digest (signed) of a micro-batch's token ids."""
    raw = ids.detach().cpu().contiguous().numpy().tobytes()
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little", signed=True)


def check_rank_batches_distinct(ids: torch.Tensor, group: Any, device: torch.device, *, step: int,
                                micro: int) -> list[int]:
    """The rank-data guard: every data-parallel replica must train on its own micro-batch.

    Collective over ``group`` (``None`` = the world): each rank contributes :func:`batch_digest` of the token ids it
    is about to train on, tagged with its rank. Raises if two ranks hold the same batch (every rank raises, so none
    deadlocks waiting), and raises a distinct error if the gathered tags are wrong (the collective failed).
    Returns the digests in rank order."""
    me = dist.get_rank(group)
    mine = torch.tensor([me, batch_digest(ids)], dtype=torch.int64, device=device)
    world = dist.get_world_size(group)
    gathered = [torch.full_like(mine, -1) for _ in range(world)]
    dist.all_gather(gathered, mine, group=group)
    rows = [t.tolist() for t in gathered]
    if [r[0] for r in rows] != list(range(world)):
        # Each slot carries its sender's rank: anything else means the collective itself failed (e.g. a network
        # error left the receive buffers unwritten), which must not be reported as duplicated data.
        raise RuntimeError(f"rank-data guard: the all-gather at step {step} micro {micro} returned invalid data "
                           f"(rank tags {[r[0] for r in rows]}); a communication failure, not a data check")
    digests = [r[1] for r in rows]
    by_digest: dict[int, list[int]] = {}
    for r, h in enumerate(digests):
        by_digest.setdefault(h, []).append(r)
    clashes = [ranks for ranks in by_digest.values() if len(ranks) > 1]
    if clashes:
        raise RuntimeError(
            f"rank-data guard: data-parallel ranks {clashes} hold the same micro-batch at step {step} micro {micro} "
            "(each replica must read its own partition)")
    return digests


def check_finite_loss(step_loss: float, step: int, device: torch.device, checkpoint_dir: Any) -> None:
    """Stop the run, on every rank at once, when any rank's step loss is non-finite: before the optimizer step and
    before any save, so NaN weights are never trained on or written over the last good checkpoint (an auto-retry
    then resumes from that checkpoint). Collective when distributed; the training loop runs this rule inside
    :func:`step_losses`."""
    step_losses(step_loss, 0.0, step, device, checkpoint_dir)


def step_losses(loss: float, z_loss: float, step: int, device: torch.device,
                checkpoint_dir: Any) -> tuple[float, float]:
    """The step's loss and z-loss averaged over every data-parallel rank (each rank holds an equal share of the batch,
    so this is the whole batch's mean), in the one all-reduce that also stops every rank when any rank's loss is
    non-finite (:func:`check_finite_loss`'s rule). Collective when distributed."""
    t = torch.tensor([loss, z_loss, 0.0 if math.isfinite(loss) else 1.0], device=device, dtype=torch.float64)
    world = 1
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        world = dist.get_world_size()
        dist.all_reduce(t)
    mean_loss, mean_z, bad = t.tolist()
    if bad > 0:
        raise RuntimeError(f"non-finite loss at step {step} (this rank: {loss}); exiting without saving "
                           f"(the last good checkpoint in {checkpoint_dir} is untouched)")
    return mean_loss / world, mean_z / world


def any_rank_stopping(received: bool, device: torch.device) -> bool:
    """True on every rank when any rank has received a stop request (SIGTERM). A preemption signal reaches each rank
    and each node at its own moment; a rank that stopped on its own flag would enter the stop save (collective)
    while the others ran the next step, and the job would hang. Collective when distributed."""
    flag = torch.tensor([1.0 if received else 0.0], device=device)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item() > 0)


def stop_saved_marker(stop_file: Path) -> Path:
    """The file a run writes beside its ``--stop_file`` once a requested stop has saved (or skipped its save)."""
    return stop_file.with_name(stop_file.name + ".saved")


def mark_stop_saved(stop_file: Optional[Path], is_main: bool) -> None:
    """After a requested stop's checkpoint is on disk on every rank: rank 0 writes the ``.saved`` marker, which a
    scheduler's pre-stop hook waits for before it signals the job (so no signal lands mid-save). Collective when
    distributed."""
    if stop_file is None:
        return
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()
    if is_main:
        stop_saved_marker(stop_file).write_text("saved\n")


FROZEN_ROUTING_CHECK_STEP = 50


def frozen_routing_queries(model: torch.nn.Module) -> list[str]:
    """Trainable AttnRes routing queries still exactly zero (their init): the signature of the failure where fp8 +
    DDP + torch.compile gave the pre-MLP queries bit-exact zero gradients. After a few optimizer steps a query
    that trains has moved off zero. A unit-norm query (``--attnres_query_norm``) starts from a random direction and a
    zero temperature, so there the temperature is what is checked. Reads full values (collective on a sharded
    model)."""
    names: list[str] = []
    for name, p in model.named_parameters():
        if (name.endswith("res_query") or name.endswith("res_query.0.temperature")) and p.requires_grad:
            full = p.full_tensor() if is_dtensor(p) else p
            if torch.count_nonzero(full.detach()) == 0:
                names.append(name)
    return names


def frozen_energy_sigmas(model: torch.nn.Module) -> list[str]:
    """Trainable energy-routing sigmas still exactly zero (their init). sigma's gradient is nonzero from the first step
    at every site that routes with its energy (every trainable site has >= 2 sources; the first boundary's sigma is
    frozen), so after a few optimizer steps any zero sigma marks a site whose forward skipped the energy. A partial
    skip is the likely failure: a path that drops the energy at some call sites while block-start routes keep it.
    Reads full values (collective on a sharded model)."""
    names: list[str] = []
    for name, p in model.named_parameters():
        if name.endswith("res_energy_sigma") and p.requires_grad and torch.count_nonzero(_full_f32(p)) == 0:
            names.append(name)
    return names


def hm_config(config: dict[str, Any]) -> None:
    """Record run hyperparameters with Scheduler (runs-table columns, group-by, scatter
    axes). Scalars and strings only; merged server-side. No-op outside Scheduler."""
    if not _hm_job_id:
        return
    clean = {k: v for k, v in config.items()
             if v is not None and isinstance(v, (bool, int, float, str))
             and not _SECRETISH.search(k) and not (isinstance(v, float) and not math.isfinite(v))}
    _hm_enqueue(None, clean)


def _upload_checkpoint_to_hf(
    repo_id: str,
    checkpoint_dir: Path,
    step: int,
    tokens_consumed: int,
    config_file: Optional[str] = None,
) -> None:
    """Upload final checkpoint to HuggingFace Hub. Best-effort — never crashes training."""
    try:
        from huggingface_hub import HfApi

        ckpt_name = f"step_{step:08d}"
        candidates = [
            checkpoint_dir / f"{ckpt_name}.pt.zst",
            checkpoint_dir / f"{ckpt_name}.pt",
        ]
        ckpt_path = next((p for p in candidates if p.exists()), None)
        if ckpt_path is None:
            logger.warning("HF upload: final checkpoint not found at %s", checkpoint_dir)
            return

        api = HfApi()
        api.create_repo(repo_id, repo_type="model", exist_ok=True, private=True)
        logger.info("Uploading %s to %s ...", ckpt_path.name, repo_id)
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo=ckpt_path.name,
            repo_id=repo_id,
            commit_message=f"Final checkpoint: step {step}, {tokens_consumed / 1e9:.1f}B tokens",
        )

        if config_file and Path(config_file).exists():
            api.upload_file(
                path_or_fileobj=config_file,
                path_in_repo=Path(config_file).name,
                repo_id=repo_id,
                commit_message="Training config",
            )

        logger.info("HF upload complete: %s", repo_id)
    except Exception:
        logger.exception("HF upload failed (training completed successfully)")


# =============================================================================
# Model configs — one per kotodama.presets shape
# =============================================================================

MODEL_CONFIGS: dict[str, dict[str, Any]] = {name: presets.shape(name) for name in presets.names()}


def _model_flops_per_token(
    param_count: int,
    config: KotodamaModelConfig,
    seq_len: int,
) -> float:
    """Analytic model FLOPs per token, forward + backward (PaLM-style 6N).

    6 × matmul params (embedding lookup is free; the tied lm_head matmul IS
    the embedding matrix, so tied models count param_count as-is) plus the
    attention score/value term at causal average context seq_len/2.
    Doc masking shortens real attention context, so the attention term is a
    mild overestimate (~10% of the total) — reported MFU is comparable across
    runs, which is what matters.
    """
    embed_params = config.vocab_size * config.hidden_size
    if config.tie_word_embeddings:
        n_matmul = param_count  # embed excluded, lm_head included — same matrix
    else:
        n_matmul = param_count - embed_params
    attn_flops = (
        6.0
        * seq_len
        * config.num_layers
        * config.num_attention_heads
        * config.head_dim
    )
    return 6.0 * n_matmul + attn_flops


class _PrefetchIterator:
    """Background-thread batch prefetcher with exact dataset-state tracking.

    Pulls (batch, dataset_state) pairs ahead of the training loop so memmap
    page faults, EOS scanning, and collation overlap GPU compute instead of
    running in the gaps between kernel launches. ``consumed_state`` always
    reflects only batches actually handed to the training loop, so a
    checkpoint saved mid-run resumes with zero skipped / replayed sequences
    — identical semantics to the unprefetched loader.
    """

    def __init__(
        self,
        make_iter: Callable[[], Iterator[Any]],
        dataset: Any,
        depth: int = 2,
    ) -> None:
        self._make_iter = make_iter
        self._dataset = dataset
        self._queue: queue.Queue[Optional[tuple[Any, Optional[dict[str, int]]]]] = (
            queue.Queue(maxsize=max(1, depth))
        )
        self._stop = threading.Event()
        self._exc: Optional[BaseException] = None
        self.consumed_state: Optional[dict[str, Any]] = (
            dataset.state_dict() if hasattr(dataset, "state_dict") else None
        )
        self._thread = threading.Thread(
            target=self._worker, daemon=True, name="data-prefetch"
        )
        self._thread.start()

    def _worker(self) -> None:
        try:
            it = self._make_iter()
            while not self._stop.is_set():
                try:
                    batch = next(it)
                except StopIteration:
                    it = self._make_iter()
                    continue
                state = (
                    self._dataset.state_dict()
                    if hasattr(self._dataset, "state_dict")
                    else None
                )
                while not self._stop.is_set():
                    try:
                        self._queue.put((batch, state), timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # surface to consumer, never die silently
            self._exc = e
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass

    def __iter__(self) -> "_PrefetchIterator":
        return self

    def __next__(self) -> Any:
        while True:
            try:
                item = self._queue.get(timeout=5.0)
            except queue.Empty:
                if self._exc is not None:
                    raise RuntimeError("data prefetch worker failed") from self._exc
                if not self._thread.is_alive():
                    raise RuntimeError("data prefetch worker died without an exception")
                continue
            if item is None:
                raise RuntimeError("data prefetch worker failed") from self._exc
            batch, state = item
            if state is not None:
                self.consumed_state = state
            return batch

    def shutdown(self) -> None:
        self._stop.set()
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=5.0)


# =============================================================================
# Distributed setup
# =============================================================================


class _FlexBlockMaskBuilder:
    """Builds the per-step FlexAttention BlockMask (causal-within-document).

    Built OUTSIDE the compiled model (BlockMask is a graph input, not traced
    construction). Doc ids come from position_ids resets (position 0 = doc
    start — the same signal cu_seqlens encodes). The doc-id tensor is a
    persistent buffer updated with copy_ so the mask_mod closure always sees
    the same tensor object: a fresh closure/tensor identity per step would
    force dynamo to recompile create_block_mask every step.
    """

    def __init__(self, device: torch.device) -> None:
        from torch.nn.attention.flex_attention import create_block_mask

        self._create = create_block_mask
        self._device = device
        self._doc_ids: Optional[torch.Tensor] = None

        def _doc_causal(b, h, q_idx, kv_idx):  # noqa: ANN001
            return (
                self._doc_ids[b, q_idx] == self._doc_ids[b, kv_idx]
            ) & (q_idx >= kv_idx)

        self._mask_mod = _doc_causal

    def build(self, position_ids: torch.Tensor):
        bsz, seq_len = position_ids.shape
        doc_ids = (position_ids == 0).cumsum(dim=1, dtype=torch.int32)
        if self._doc_ids is None or self._doc_ids.shape != doc_ids.shape:
            self._doc_ids = doc_ids.contiguous()
        else:
            self._doc_ids.copy_(doc_ids)
        return self._create(
            self._mask_mod, bsz, None, seq_len, seq_len,
            device=self._device, _compile=True,
        )


def build_model_config(args: argparse.Namespace) -> KotodamaModelConfig:
    """The model config a run trains: its --model_size preset with the run's model flags applied."""
    model_kwargs = MODEL_CONFIGS[args.model_size].copy()
    # The RoPE table covers the training context: positions reset per document, so a document longer than the preset's
    # max_position_embeddings inside a longer --sequence_length would index past it. Growing it leaves every position
    # below the old length unchanged.
    model_kwargs["max_position_embeddings"] = max(model_kwargs.get("max_position_embeddings", 0), args.sequence_length)
    model_kwargs["qk_norm"] = True
    model_kwargs["z_loss_weight"] = args.z_loss_weight
    model_kwargs["activation_checkpointing"] = args.activation_checkpointing
    model_kwargs["use_liger"] = getattr(args, "use_liger", False)
    model_kwargs["attn_res_gain"] = getattr(args, "attnres_res_gain", "learned")
    model_kwargs["attn_res_query_norm"] = getattr(args, "attnres_query_norm", False)
    model_kwargs["attn_res_query_temp_gain"] = getattr(args, "attnres_query_temp_gain", 1.0)
    model_kwargs["liger_rmsnorm_tuned"] = getattr(args, "liger_rmsnorm_tuned", False)
    model_kwargs["liger_rmsnorm_tuned_scope"] = getattr(args, "liger_rmsnorm_tuned_scope", "all")
    model_kwargs["rope_fp32"] = getattr(args, "rope_fp32", False)
    model_kwargs["rope_table_exact"] = getattr(args, "rope_table_exact", False)
    model_kwargs["attn_impl"] = getattr(args, "attn_impl", "auto")
    if getattr(args, "tokenizer", None):
        model_kwargs["tokenizer"] = args.tokenizer
        if args.tokenizer.endswith(".json"):
            _, digest = presets.tokenizer_file(args.tokenizer)
            model_kwargs["tokenizer_sha256"] = digest
        model_kwargs["vocab_size"] = len(presets.load_tokenizer(args.tokenizer))
        if "tokenizer_sha256" in model_kwargs:
            presets.tokenizer_file(args.tokenizer, model_kwargs["tokenizer_sha256"])
    for kind in ("ffn", "attn"):        # pluggable modules (KotodamaModelConfig.ffn_module / attn_module)
        spec = getattr(args, f"{kind}_module", None)
        if spec:
            model_kwargs[f"{kind}_module"] = spec
            layers = getattr(args, f"{kind}_module_layers", "")
            model_kwargs[f"{kind}_module_layers"] = sorted(parse_layer_range(layers)) if layers else None
            opts = getattr(args, f"{kind}_module_options", "")
            model_kwargs[f"{kind}_module_options"] = json.loads(opts) if opts else None
    model_kwargs["attn_res"] = args.attn_res
    if args.attn_res:
        model_kwargs["attnres_eps_fp64_compat"] = _routing_eps_choice(args)
    model_kwargs["attn_res_n_blocks"] = args.attn_res_n_blocks
    model_kwargs["attn_res_freeze_unused"] = getattr(args, "attn_res_freeze_unused", True)
    model_kwargs["attn_res_energy_steps"] = getattr(args, "attn_res_energy_steps", 0)
    model_kwargs["attn_res_energy_rank"] = getattr(args, "attn_res_energy_rank", 32)
    model_kwargs["attn_res_energy_damped"] = getattr(args, "attn_res_energy_damped", False)
    model_kwargs["attn_res_energy_impl"] = getattr(args, "attn_res_energy_impl", "torch")
    if args.attn_res_boundaries:
        model_kwargs["attn_res_boundaries"] = [int(x) for x in args.attn_res_boundaries.split(",")]
    return KotodamaModelConfig(**model_kwargs)


def validate_stream_tokenizers(args: argparse.Namespace, config: KotodamaModelConfig) -> None:
    """Check all active streams against the model before allocation. Full byte verification belongs to stream inspect."""
    from kotodama.data.provenance import stream_policy

    inputs: list[tuple[str, str]] = []
    if not getattr(args, "random_data", False) and getattr(args, "data_path", None):
        inputs.append(("data_path", args.data_path))
        if getattr(args, "mix_data_path", None) and float(getattr(args, "mix_fraction", 0.) or 0.) > 0:
            inputs.append(("mix_data_path", args.mix_data_path))
        if getattr(args, "substitute_source", None):
            _, _, path = args.substitute_source.partition("=")
            if path:
                inputs.append(("substitute_source", path))
    if getattr(args, "eval_data_path", None):
        inputs.append(("eval_data_path", args.eval_data_path))
    if not inputs:
        return

    name = presets.tokenizer_for(config)
    digest = config.tokenizer_sha256
    if name.endswith(".json") and digest is None:
        raise ValueError("A local tokenizer needs a model file digest")
    local = presets.load_tokenizer(name) if digest is not None or name != presets.TOKENIZER_NAME else None
    allow = getattr(args, "allow_unpinned_streams", False)
    for flag, path in inputs:
        policy = stream_policy(Path(path))
        try:
            policy.check_tokenizer(name, digest, allow_unpinned=allow)
            if policy.vocab_size is not None and policy.vocab_size != config.vocab_size:
                raise ValueError("Stream vocabulary size differs from the model tokenizer")
            if local is not None and policy.eos_id != local.eos_token_id:
                raise ValueError("Stream EOS differs from its tokenizer")
            if not getattr(args, "allow_spliced_rows", False):
                policy.check_window(args.sequence_length)
        except ValueError as exc:
            raise ValueError(f"--{flag} ({path}): {exc}") from exc
    if digest is not None:
        presets.tokenizer_file(name, digest)


def setup_distributed() -> tuple[int, int, int]:
    """Initialize NCCL process group.  Returns (rank, world_size, local_rank)."""
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


# =============================================================================
# Logging
# =============================================================================


QUIET_LOGGERS = ("httpx", "httpcore", "flash_attn.cute.cache_utils")


def setup_logging(rank: int) -> None:
    """Configure logging — only rank 0 logs to stdout. Per-request HTTP lines (telemetry posts) and flash-attn's JIT
    cache DEBUG lines (that module sets its own logger to DEBUG when imported) are raised to WARNING."""
    level = logging.INFO if rank == 0 else logging.WARNING
    logging.basicConfig(
        level=level,
        format=f"[rank {rank}] %(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


# =============================================================================
# Training loop
# =============================================================================


def _check_training_launch(args: argparse.Namespace) -> None:
    """Agree on the treatment and collective schedule before creating groups, models or checkpoints.

    A rank whose requested end is already covered can exit while its peers start the next update.
    Compare resolved options so new training switches participate by default. The config's location
    and rank-zero logging labels are local. Staged inputs may use different paths on each host.
    The data loader checks the underlying training stream identities separately.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    local = {"config", "wandb", "wandb_project", "wandb_run_name", "hf_upload_repo"}
    settings = {k: v for k, v in vars(args).items() if not k.startswith("_") and k not in local}
    for key in ("data_path", "mix_data_path", "tokenizer", "eval_data_path", "inloop_uncheatable_path",
                "inloop_nca_gates_dir", "checkpoint_dir", "checkpoint_shm_dir", "profile_dir", "stop_file"):
        if key in settings:
            settings[key] = bool(settings[key])
    if isinstance(settings.get("substitute_source"), str):
        name, _, path = settings["substitute_source"].partition("=")
        settings["substitute_source"] = (name, bool(path))
    try:
        digest = fingerprint(settings)
    except (TypeError, ValueError, OverflowError):
        digest = None
    signatures = _reports(digest)
    if None in signatures:
        raise RuntimeError("A training rank has non-serializable launch options")
    if len(set(signatures)) == 1:
        return
    # Exchange individual digests only on the error path. Do not print option values or paths.
    reports = _reports({k: fingerprint(v) for k, v in settings.items()})
    keys = set().union(*reports)
    changed = sorted(k for k in keys if len({r.get(k) for r in reports}) != 1)
    raise RuntimeError("Training ranks did not agree on launch options: " + ", ".join(changed))


def ddp_compile_context(args: argparse.Namespace, world_size: int) -> AbstractContextManager[Any]:
    """Keep MXFP8 and its input gradients in the same graph as the AttnRes route.

    Dynamo's DDP partitioner can move a routing backward into the forward with a zero upstream
    gradient. This can freeze intermediate queries while the final query still trains. The scope
    must include lazy compilation on the first forward as well as DDP construction.
    """
    if (not getattr(args, "fsdp2", False) and world_size > getattr(args, "tp_size", 1)
            and args.compile and getattr(args, "fp8", False) and getattr(args, "fp8_recipe", None) == "mxfp8"
            and args.attn_res):
        from torch._dynamo import config as dynamo_config

        logger.info("Disabling Dynamo DDP graph partitioning to preserve MXFP8 AttnRes routing gradients")
        return dynamo_config.patch(optimize_ddp=False)
    return nullcontext()


def train(args: argparse.Namespace) -> None:
    validate_fsdp2_args(args)
    rank, world_size, local_rank = setup_distributed()
    _check_training_launch(args)
    setup_logging(rank)
    with ddp_compile_context(args, world_size):
        _train_on_device(args, rank, world_size, local_rank)


def _train_on_device(args: argparse.Namespace, rank: int, world_size: int, local_rank: int) -> None:
    use_fsdp2 = bool(getattr(args, "fsdp2", False))
    device = torch.device(f"cuda:{local_rank}")
    is_main = rank == 0

    # -- Tensor parallelism groups ---------------------------------------------
    tp_size = getattr(args, "tp_size", 1)
    tp_group = None
    dp_group = None
    if tp_size > 1:
        from kotodama.training.tensor_parallel import create_process_groups
        tp_group, dp_group = create_process_groups(world_size, tp_size)
    dp_size = world_size // tp_size

    if is_main:
        logger.info("World size: %d, device: %s", world_size, device)
        if tp_size > 1:
            logger.info("TP=%d, DP=%d", tp_size, dp_size)
        job_id = os.environ.get("KOTODAMA_SCHEDULER_JOB_ID", "local")
        logger.info("Scheduler job ID: %s", job_id)

    # -- Model -----------------------------------------------------------------
    if args.model_size not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model size '{args.model_size}'. "
            f"Choose from: {list(MODEL_CONFIGS.keys())}"
        )

    config = build_model_config(args)
    validate_stream_tokenizers(args, config)

    # Seed the init: without this every run of the same config draws different
    # initial weights (data order is already seeded in the dataset). DDP then
    # broadcasts rank 0's params, so ranks agree either way.
    torch.manual_seed(args.seed)
    model = KotodamaModel(config).to(device=device, dtype=torch.bfloat16)
    init_scheme = getattr(args, "init_scheme", "standard")
    if init_scheme != "standard":
        from kotodama.model.init_schemes import apply_init_scheme
        apply_init_scheme(model, init_scheme)
        if is_main:
            logger.info("Init scheme: %s (applied over the standard init)", init_scheme)
    param_count = sum(p.numel() for p in model.parameters())

    if is_main:
        logger.info(
            "Model: %s (%.1fM params, config estimate: %s)",
            args.model_size,
            param_count / 1e6,
            f"{config.param_count() / 1e6:.1f}M",
        )

    # -- CPT / weight-only resume ------------------------------------------------
    if args.resume_weights:
        resume_path = Path(args.resume_weights)
        if is_main:
            logger.info("Loading weights for CPT: %s", resume_path)
        # A .pt.zst is decompressed once and its temp file removed only after every rank has loaded it.
        weight_state = load_checkpoint_file(resume_path, device, rank)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.barrier()

        check_weight_routing(model, weight_state)
        model_state = weight_state.get("model", weight_state)
        cleaned_state = {k.replace("_orig_mod.", ""): v for k, v in model_state.items()}
        model.load_state_dict(cleaned_state, strict=True)
        if is_main:
            logger.info("CPT weights loaded (step %d, %.2fB tokens from prior run)",
                        weight_state.get("step", -1),
                        weight_state.get("tokens_consumed", 0) / 1e9)
        # A full input can include both optimizers. Only the copied model weights belong to this run.
        del cleaned_state, model_state, weight_state

    # -- Warm resume (model weights only; step, data and schedule reset) ----------
    if getattr(args, "resume_warm", None):
        resume_path = Path(args.resume_warm)
        if is_main:
            logger.info("Warm resume (model weights only; fresh optimizer): %s", resume_path)
        # A .pt.zst is decompressed once and its temp file removed only after every rank has loaded it.
        ckpt = load_checkpoint_file(resume_path, device, rank)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.barrier()

        # Model weights
        check_weight_routing(model, ckpt)
        model_state = ckpt.get("model", ckpt)
        cleaned_state = {k.replace("_orig_mod.", ""): v for k, v in model_state.items()}
        model.load_state_dict(cleaned_state, strict=True)

        # Weights only: optimizer state is NOT restored on a warm resume (fresh
        # Muon/AdamW moments; the schedule restarts from step 0).

        if is_main:
            logger.info(
                "Warm resume loaded (prior step %d, %.2fB tokens). "
                "Step counter reset to 0, data starts from beginning.",
                ckpt.get("step", -1),
                ckpt.get("tokens_consumed", 0) / 1e9,
            )
        del cleaned_state, model_state, ckpt

    # -- NCA → language transition ---------------------------------------------
    # Skip if checkpoint dir already has saves (restart after preemption).
    if args.reset_routing_layers and not args.resume_nca:
        raise ValueError("--reset_routing_layers only applies at the NCA -> language handoff (needs --resume_nca)")
    _has_existing_ckpts = bool(args.resume_nca and args.checkpoint_dir and
                               CheckpointManager.has_checkpoint(Path(args.checkpoint_dir)))
    if args.resume_nca and not _has_existing_ckpts:
        if is_main:
            logger.info("Loading NCA checkpoint: %s", args.resume_nca)
        nca_path = Path(args.resume_nca)
        # A .pt.zst is decompressed once and its temp file removed only after every rank has loaded it.
        nca_state = load_checkpoint_file(nca_path, device, rank)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.barrier()

        nca_model_state = nca_state.get("model", nca_state)

        # Strip _orig_mod. prefix from torch.compile'd checkpoints
        cleaned_state = {k.replace("_orig_mod.", ""): v for k, v in nca_model_state.items()}
        # strict=False: AttnRes params (queries, norms) won't be in NCA checkpoint
        # and stay at their defaults (zero queries = uniform weighting, ones for norms)
        missing, unexpected = model.load_state_dict(cleaned_state, strict=False)
        del cleaned_state, nca_model_state, nca_state
        if is_main:
            if missing:
                logger.info("NCA load — missing keys (expected for AttnRes): %d keys", len(missing))
            if unexpected:
                logger.warning("NCA load — unexpected keys: %s", unexpected[:5])
            logger.info("NCA weights loaded")

        # Reinitialize embeddings to language vocab
        if is_main:
            logger.info(
                "Reinitializing embeddings: NCA vocab → language vocab (%d)",
                config.vocab_size,
            )
        model.reinit_embeddings(new_vocab_size=config.vocab_size)

        # Optionally return named routing points to fresh init (--reset_routing_layers)
        if args.reset_routing_layers:
            _rr_layers, _rr_final = parse_routing_spec(args.reset_routing_layers, config.num_layers)
            _rr_names = model.reset_routing(_rr_layers, final=_rr_final)
            if is_main:
                logger.info("Reset AttnRes routing to fresh init (%s): %d params",
                            args.reset_routing_layers, len(_rr_names))

        # Optionally reinitialize MLPs
        if args.reinit_mlps:
            if is_main:
                logger.info("Reinitializing MLPs (--reinit_mlps set)")
            model.reinit_mlps()
        else:
            if is_main:
                logger.info("Keeping NCA-trained MLPs (embed-only reinit)")

        if is_main:
            logger.info("NCA → language transition complete")
    elif args.resume_nca and _has_existing_ckpts:
        if is_main:
            logger.info("Skipping NCA init — existing checkpoints found (resuming from preemption)")

    # --attnres_res_gain folded: move every routing gain into its query now, after any weights were loaded and before
    # the optimizers take their fp32 masters (fold_attn_res_gains is idempotent; the full-resume load re-applies it).
    if config.attn_res and config.attn_res_gain == "folded":
        _folded = model.fold_attn_res_gains()
        if is_main:
            logger.info("AttnRes res_norm gains folded into the queries (%d sites had a gain != 1); gains frozen",
                        _folded)
    elif config.attn_res and config.attn_res_gain == "frozen" and is_main:
        logger.info("AttnRes res_norm gains frozen at their current values")

    # Enable TF32 for fp32 matmuls outside autocast (grad norm, loss compute)
    torch.set_float32_matmul_precision("high")

    # Tensor parallelism: shard projection weights across TP group
    if tp_group is not None:
        from kotodama.training.tensor_parallel import apply_tensor_parallelism
        apply_tensor_parallelism(model, tp_group)
        if is_main:
            tp_param_count = sum(p.numel() for p in model.parameters())
            logger.info("After TP sharding: %.1fM params per rank", tp_param_count / 1e6)

    bf16_sites, watch_sites = ffn_policy(args, model)
    if is_main and (bf16_sites or watch_sites):
        logger.info("FFN effective positions: keep bf16 %s, monitor MLP Jacobians %s", bf16_sites, watch_sites)

    # FP8 training: convert Linear layers to Float8Linear (before compile)
    if getattr(args, "fp8", False):
        fp8_recipe = getattr(args, "fp8_recipe", "tensorwise")
        if fp8_recipe == "mxfp8":
            # Per-32-element block scales, native B200 format. Gated like any
            # number-format change (see kotodama.model.mxfp8).
            from ..model.mxfp8 import convert_to_mxfp8_training

            convert_to_mxfp8_training(model, keep_bf16=(model.layers[i].ffn for i in bf16_sites))
            if is_main:
                logger.info("FP8 training enabled via torchao (MXFP8Linear)")
        else:
            try:
                from torchao.float8 import convert_to_float8_training, Float8LinearConfig
                fp8_config = Float8LinearConfig()
                convert_to_float8_training(model, config=fp8_config)
                if is_main:
                    logger.info("FP8 training enabled via torchao (Float8Linear)")
            except ImportError:
                raise ImportError(
                    "--fp8 requires torchao. Install with: uv pip install torchao"
                )

    # FSDP2: shard after every weight is loaded (and every requires_grad final) and after the fp8 module swap
    # (MXFP8Linear keeps nn.Parameter weights, so the swapped modules shard like any linear), before compile.
    if use_fsdp2:
        from kotodama.training.fsdp import apply_fsdp2, build_mesh, params_to_fp32

        params_to_fp32(model)
        fsdp_mesh = build_mesh(world_size, getattr(args, "fsdp2_replicas", 1))
        _units = apply_fsdp2(model, fsdp_mesh,
                             reshard_after_forward=getattr(args, "fsdp2_reshard_after_forward", True),
                             layers_per_group=getattr(args, "fsdp2_layers_per_group", 0),
                             reduce_dtype=(torch.bfloat16 if getattr(args, "fsdp2_reduce_dtype", "fp32") == "bf16"
                                           else torch.float32))
        if is_main:
            from kotodama.training.fsdp import fsdp_layer_groups

            _lpg = getattr(args, "fsdp2_layers_per_group", 0)
            _n_groups = len(fsdp_layer_groups(model, _lpg)) if _lpg > 0 else len(_units)
            logger.info("FSDP2: %d shard groups (%s) + root, mesh %s, reshard_after_forward=%s; "
                        "fp32 sharded params, bf16 compute, %s grad reduction",
                        _n_groups, f"{_lpg} unique layer(s) each" if _lpg > 0 else "one per unique attn/ffn",
                        fsdp_mesh,
                        getattr(args, "fsdp2_reshard_after_forward", True),
                        getattr(args, "fsdp2_reduce_dtype", "fp32"))

    # torch.compile for throughput (compile before DDP)
    if args.compile:
        # --attn_impl fa4 is compile-safe with or without --doc_masking: both
        # the dense and varlen paths run through kotodama::fa4_* custom ops
        # (model/fa4_varlen.py), opaque to dynamo.
        compile_mode = getattr(args, "compile_mode", None)
        ac_budget = getattr(args, "ac_budget", 0.0)
        if ac_budget and ac_budget > 0.0:
            # Inductor min-cut partitioner with a memory budget: recompute is
            # chosen optimally per-graph instead of the manual every-sublayer
            # AC policy. Math-identical (recompute-schedule-only).
            # Use with --no_activation_checkpointing — combining both would
            # nest recompute regions.
            if config.activation_checkpointing:
                raise ValueError(
                    "--ac_budget requires manual AC off "
                    "(--no_activation_checkpointing): nesting both recompute "
                    "policies double-recomputes."
                )
            import torch._functorch.config as functorch_config

            functorch_config.activation_memory_budget = ac_budget
            if is_main:
                logger.info(
                    "Inductor activation_memory_budget=%.2f (partitioner-driven "
                    "selective recompute; manual AC off)", ac_budget)
        if use_fsdp2 and getattr(args, "fsdp2_compile_scope", "unit") == "layer":
            from kotodama.training.fsdp import compile_fsdp_layers

            compile_fsdp_layers(model, mode=compile_mode)
            if is_main:
                logger.info("FSDP2 compile: whole AttnRes layers with both routes (one graph per committed-block "
                            "count and boundary; gather hooks around them; mode=%s)", compile_mode)
        elif use_fsdp2 and getattr(args, "fsdp2_compile_scope", "unit") == "sublayer":
            from kotodama.training.fsdp import compile_fsdp_sublayers

            _n_cls = compile_fsdp_sublayers(model, mode=compile_mode)
            if is_main:
                logger.info("FSDP2 compile: whole AttnRes sublayers (%d compiled functions: pre-norm + unit + "
                            "residual; gather hooks around them, routing eager between them; mode=%s)",
                            _n_cls, compile_mode)
        elif use_fsdp2:
            from kotodama.training.fsdp import compile_fsdp_units

            _n_cls = compile_fsdp_units(_units, mode=compile_mode)
            if is_main:
                logger.info("FSDP2 compile: inside the units (%d compiled forwards; gather hooks, routing and "
                            "pre-norms eager between them; mode=%s)", _n_cls, compile_mode)
        elif getattr(args, "compile_regional", False):
            if is_main:
                logger.info("Regional compile: per-%s regions (mode=%s)...",
                            getattr(args, "compile_regional_scope", "sublayer"), compile_mode)
            model.compile_regions(scope=getattr(args, "compile_regional_scope", "sublayer"), mode=compile_mode)
        else:
            if is_main:
                logger.info("Compiling model with torch.compile (mode=%s)...", compile_mode)
            model = torch.compile(model, mode=compile_mode)
        if is_main:
            logger.info("Compilation registered (will compile on first forward)")

    # Wrap in DDP for gradient synchronization across data-parallel ranks.
    # Pure TP (tp_size == world_size): no DDP — all ranks are in the same
    # TP group with identical replicated-param gradients.
    if use_fsdp2:
        pass  # gradients are reduce-scattered by FSDP2 (every micro-step; sharded grads accumulate in fp32)
    elif dp_size > 1:
        # With attn_res_freeze_unused, the only never-used params (first
        # boundary layer's pre-attn routing) have requires_grad=False, so DDP
        # can skip the per-iteration unused-param graph traversal entirely.
        ddp_find_unused = config.attn_res and not config.attn_res_freeze_unused
        ddp_kwargs = ddp_options(args, find_unused=ddp_find_unused)
        model = DDP(model, device_ids=[local_rank], process_group=dp_group, **ddp_kwargs)
        if is_main:
            logger.info("DDP %s", ddp_kwargs)
    else:
        if is_main:
            logger.info("Pure TP mode (TP=%d = world_size) — skipping DDP", tp_size)

    # -- Optimizer -------------------------------------------------------------
    raw_model = model.module if hasattr(model, "module") else model

    # Per-microbatch grad stats + spike capture (opt-in; kotodama.training.grad_stats)
    micro_stats = None
    spike_det = None
    if getattr(args, "micro_grad_stats", False) or getattr(args, "spike_capture_factor", 0.0):
        from kotodama.training.grad_stats import MicroGradStats, SpikeDetector

        _is_ddp = isinstance(model, DDP)
        micro_stats = MicroGradStats(
            [p for p in raw_model.parameters() if p.requires_grad], device, group=dp_group, ddp=_is_ddp,
            out_path=(Path(args.checkpoint_dir) / "micro_grad_stats.jsonl"
                      if is_main and getattr(args, "micro_grad_stats", False) else None))
        if _is_ddp:
            model.register_comm_hook(dp_group, micro_stats.comm_hook)
        if getattr(args, "spike_capture_factor", 0.0):
            spike_det = SpikeDetector(args.spike_capture_factor, window=args.spike_capture_window,
                                      max_captures=args.spike_capture_max)
        if is_main:
            logger.info("micro grad stats on (file=%s); spike capture factor=%s",
                        micro_stats.out_path, getattr(args, "spike_capture_factor", 0.0) or "off")
    _micro_rec = None

    if args.adamw_only:
        # Pure AdamW baseline (no Muon) — all params in one optimizer.
        # MasterAdamW keeps fp32 masters: stock AdamW on a bf16 model freezes
        # every RMSNorm gain at 1.0.
        from kotodama.training.muon import MasterAdamW as TorchAdamW

        all_params = [p for p in raw_model.parameters() if p.requires_grad]
        adamw_opt = TorchAdamW(
            all_params,
            lr=args.adamw_lr,
            betas=(args.adamw_beta1, args.adamw_beta2),
            weight_decay=args.adamw_weight_decay,
        )
        # Create a no-op optimizer stand-in for Muon
        muon_opt = _NoOpOptimizer()
        if is_main:
            total_p = sum(p.numel() for p in all_params)
            logger.info("AdamW-only mode: %d params (%.1fM)", total_p, total_p / 1e6)
    else:
        muon_opt, adamw_opt = build_hybrid_optimizer(
            raw_model,
            muon_lr=args.muon_lr,
            muon_momentum=args.muon_momentum,
            muon_weight_decay=args.muon_weight_decay,
            muon_ns_iterations=args.muon_ns_iterations,
            muon_ns_coefficients=args.muon_ns_coefficients,
            muon_distributed=getattr(args, "muon_distributed", False),
            adamw_lr=args.adamw_lr,
            adamw_betas=(args.adamw_beta1, args.adamw_beta2),
            adamw_weight_decay=args.adamw_weight_decay,
            adamw_no_decay_norms=getattr(args, "adamw_no_decay_norms", False),
            muon_fp32_master=getattr(args, "muon_fp32_master", False),
            attn_group=_attn_lr_scaled(args),
            attn_layers=parse_layer_range(getattr(args, "attn_lr_scale_layers", "")),
            res_query_lr_scale=getattr(args, "attnres_query_lr_scale", 1.0),
            res_query_temp_lr_scale=getattr(args, "attnres_query_temp_lr_scale", 1.0),
        )

    # -- Compute training geometry ---------------------------------------------
    seq_len = args.sequence_length
    micro_batch = args.micro_batch_size
    tokens_per_micro = micro_batch * seq_len  # per GPU
    # Under TP, all ranks in a TP group process the same data.
    # Only data-parallel replicas contribute unique tokens.
    tokens_per_global_micro = tokens_per_micro * dp_size

    if args.total_steps is not None:
        total_steps = args.total_steps
        # Infer total_tokens from steps (useful for smoke tests)
        grad_accum = max(1, args.global_batch_tokens // tokens_per_global_micro)
        total_tokens = total_steps * grad_accum * tokens_per_global_micro
    else:
        total_tokens = args.total_tokens
        grad_accum = max(1, args.global_batch_tokens // tokens_per_global_micro)
        total_steps = total_tokens // (grad_accum * tokens_per_global_micro)

    tokens_per_step = grad_accum * tokens_per_global_micro
    loop_end = _loop_end_step(total_steps, args.stop_at_step)
    if is_main and loop_end < total_steps:
        logger.info("--stop_at_step: exiting after step %d of a %d-step schedule",
                    loop_end - 1, total_steps)

    if is_main:
        logger.info(
            "Training: %d steps, %d grad_accum, %d tokens/step (%.2fM), "
            "%.1fB total tokens",
            total_steps,
            grad_accum,
            tokens_per_step,
            tokens_per_step / 1e6,
            total_tokens / 1e9,
        )

    # -- Scheduler -------------------------------------------------------------
    scheduler = HybridScheduler(
        muon_opt,
        adamw_opt,
        warmup_steps=args.warmup_steps,
        total_steps=total_steps,
        decay_start_pct=args.decay_start_pct,
        decay_type=args.decay_type,
        attn_lr_scale=getattr(args, "attn_lr_scale", 1.0),
        attn_lr_scale_steps=getattr(args, "attn_lr_scale_steps", 0),
    )
    if is_main and _attn_lr_scaled(args):
        logger.info("Attention-projection LR x%.3g for steps < %d", args.attn_lr_scale, args.attn_lr_scale_steps)

    # -- Data ------------------------------------------------------------------
    # Under TP, all ranks in a TP group must see the same data.
    # Partition by dp_rank so TP peers share batches.
    dp_rank = data_parallel_rank(rank, dp_group)
    if config.attnres_eps_fp64_compat and is_main:
        logger.info("AttnRes eps fp64 compat ON: forward routing runs in fp64 under torch.compile (pre-constexpr numerics)")
    if apply_attnres_stack_grad_chain(args) and is_main:
        logger.info("AttnRes stack-gradient chain ON: routes sharing a committed stack sum its gradient in-kernel")
    doc_masking = getattr(args, "doc_masking", False)
    balance_windows = bool(getattr(args, "balance_windows", False))
    if balance_windows and not doc_masking:
        raise ValueError("--balance_windows deals document-masked windows; it needs --doc_masking")
    varlen_dynamic = bool(getattr(args, "varlen_dynamic", True) and args.compile and doc_masking)
    data_seed = training_data_seed(args)
    allow_spliced = getattr(args, "allow_spliced_rows", False)
    if is_main and data_seed != args.seed:
        logger.info("Data order seed %d (init seed %d)", data_seed, args.seed)

    if args.random_data:
        dataset = RandomTokenDataset(
            vocab_size=config.vocab_size,
            seq_len=seq_len,
            seed=data_seed,
            rank=dp_rank,
            doc_masking=doc_masking,
        )
        if is_main:
            logger.info("Using random data (vocab=%d, doc_masking=%s)", config.vocab_size, doc_masking)
    else:
        if not args.data_path:
            raise ValueError("--data_path required when not using --random_data")
        substitute = None
        if getattr(args, "substitute_source", None):
            name, sep, path = args.substitute_source.partition("=")
            if not sep or not name or not path:
                raise ValueError("--substitute_source takes NAME=PATH")
            substitute = (name, path)
        dataset = TokenizedDataset(
            path=args.data_path,
            seq_len=seq_len,
            rank=dp_rank,
            world_size=dp_size,
            seed=data_seed,
            doc_masking=doc_masking,
            eos_id=None,
            substitute=substitute,
            allow_spliced_rows=allow_spliced,
        )
        mix_fraction = float(getattr(args, "mix_fraction", 0.0) or 0.0)
        if getattr(args, "mix_data_path", None) and mix_fraction > 0.0:
            window = mix_window_seqs(getattr(args, "mix_window", None), seq_len * dp_size)
            dataset = MixedTokenDataset(
                dataset,
                TokenizedDataset(path=args.mix_data_path, seq_len=seq_len, rank=dp_rank,
                                 world_size=dp_size, seed=data_seed, doc_masking=doc_masking, eos_id=None,
                                 allow_spliced_rows=allow_spliced),
                mix_fraction,
                window=window,
            )
            if is_main:
                logger.info("Mixing %s at %.2f%% of tokens (token-debt interleave)%s",
                            args.mix_data_path, 100 * mix_fraction,
                            f" inside tokens [{args.mix_window}) = per-rank sequences {window}" if window else "")
        elif getattr(args, "mix_window", None):
            raise ValueError("--mix_window needs --mix_data_path and --mix_fraction > 0")

    def _make_data_iter():
        collate_fn = collate_packed if doc_masking else None
        loader = torch.utils.data.DataLoader(
            dataset,
            generator=torch.Generator().manual_seed(data_seed),
            batch_size=micro_batch,
            num_workers=0,  # IterableDataset handles its own partitioning
            pin_memory=True,
            collate_fn=collate_fn,
        )
        return iter(loader)

    stream_record = data_resume.order_record(dataset)
    fork_step = getattr(args, "fork_data_at_step", None)
    mix_policy = getattr(args, "resume_mix_policy", "require_same")
    data_resume.check_shared({"order": stream_record, "fork_step": fork_step, "mix_policy": mix_policy})
    # -- Eval data (optional held-out set) -------------------------------------
    eval_dataset = None
    eval_iter_fn = None
    eval_every = getattr(args, "eval_every", 0)
    eval_batches = getattr(args, "eval_batches", 20)

    if getattr(args, "eval_data_path", None):
        eval_dataset = TokenizedDataset(
            path=args.eval_data_path,
            seq_len=seq_len,
            rank=dp_rank,
            world_size=dp_size,
            seed=args.seed + 7919,
            doc_masking=doc_masking,
            eos_id=None,
            allow_spliced_rows=allow_spliced,
        )
        def _make_eval_iter():
            collate_fn = collate_packed if doc_masking else None
            loader = torch.utils.data.DataLoader(
                eval_dataset,
                generator=torch.Generator().manual_seed(args.seed + 7919),
                batch_size=micro_batch,
                num_workers=0,
                pin_memory=True,
                collate_fn=collate_fn,
            )
            return iter(loader)
        eval_iter_fn = _make_eval_iter
        if is_main:
            logger.info(
                "Eval data: %s (%.1fM tokens, eval every %d steps, %d batches)",
                args.eval_data_path,
                eval_dataset.total_tokens / 1e6,
                eval_every,
                eval_batches,
            )

    # -- Checkpoint manager ----------------------------------------------------
    if use_fsdp2:
        if getattr(args, "async_checkpoint", False) and is_main:
            logger.warning("--async_checkpoint: FSDP2 saves are synchronous sharded (DCP) checkpoints")
        _node_local = getattr(args, "fsdp2_node_local_checkpoints", False)
        _replica0 = getattr(args, "fsdp2_replica0_checkpoints", False) and fsdp_mesh.ndim == 2
        ckpt_mgr = sharded_checkpoint_manager(args, fsdp_mesh, rank, args.checkpoint_dir, args.keep_checkpoints)
        if _node_local and is_main:
            logger.info("Sharded checkpoints are node-local: each node saves a complete copy into %s on its own disk",
                        args.checkpoint_dir)
        if _replica0 and is_main:
            logger.info("Sharded checkpoints are written by replica 0 only, into %s; every replica resumes from it",
                        args.checkpoint_dir)
    elif getattr(args, "async_checkpoint", False):
        ckpt_mgr = AsyncCheckpointManager(
            checkpoint_dir=args.checkpoint_dir,
            rank=rank,
            keep_last_n=args.keep_checkpoints,
            shm_dir=getattr(args, "checkpoint_shm_dir", "/dev/shm/kotodama-ckpts"),
            compress=getattr(args, "checkpoint_compress", True),
        )
    else:
        ckpt_mgr = CheckpointManager(
            checkpoint_dir=args.checkpoint_dir,
            rank=rank,
            keep_last_n=args.keep_checkpoints,
        )

    # Resume from checkpoint if one exists
    start_step = 0
    tokens_consumed = 0
    ckpt_state = ckpt_mgr.load_latest(model, muon_opt, adamw_opt, device)
    if fork_step is not None and (ckpt_state is None or not ckpt_state.get("rank_rng")):
        raise ValueError("--fork_data_at_step requires a full checkpoint with per-rank random state")
    if fork_step is not None and ckpt_state["step"] == fork_step and loop_end <= fork_step + 1:
        raise ValueError("--fork_data_at_step needs at least one update past its anchor. Check --stop_at_step and the cumulative schedule")
    data_forks = data_resume.restore_training_data(dataset, ckpt_state, stream_record, mix_policy, fork_step)
    if _has_existing_ckpts and ckpt_state is None:
        raise RuntimeError("NCA initialization was skipped for full resume but no checkpoint could be loaded")
    if ckpt_state is not None and config.attn_res and config.attn_res_gain == "folded":
        # A folded run's own checkpoint: a no-op (its gains are already 1).
        fold_attn_res_gains_after_load(raw_model, [muon_opt, adamw_opt])
    if ckpt_state is not None:
        start_step = ckpt_state["step"] + 1
        tokens_consumed = ckpt_state.get("tokens_consumed", 0)
        if start_step >= loop_end:
            if is_main:
                logger.info("Checkpoint step %d covers the requested end step %d. Leaving it in place.",
                            start_step - 1, loop_end - 1)
            if hasattr(ckpt_mgr, "shutdown"):
                ckpt_mgr.shutdown()
            if is_main and start_step == loop_end and getattr(args, "hf_upload_repo", None):
                _upload_checkpoint_to_hf(
                    repo_id=args.hf_upload_repo, checkpoint_dir=Path(args.checkpoint_dir),
                    step=start_step - 1, tokens_consumed=tokens_consumed,
                    config_file=getattr(args, "_config_file", None),
                )
            cleanup_distributed()
            return
        # Restore scheduler position
        scheduler.step(start_step)

    data_iter = _make_data_iter()

    # -- Formation-ladder cadence: weights-only saves + protected full anchors --
    weight_saves: Optional[TokenThresholds] = None
    anchor_saves: Optional[TokenThresholds] = None
    anchor_mgr: Optional[CheckpointManager] = None
    if getattr(args, "save_schedule", None):
        weight_saves = TokenThresholds(parse_save_schedule(args.save_schedule, total_tokens))
        weight_saves.skip_through(tokens_consumed)
        if is_main:
            logger.info("Weights-only save schedule %r: %d thresholds -> %s/weights",
                        args.save_schedule, len(weight_saves), args.checkpoint_dir)
    if getattr(args, "anchor_tokens", None):
        anchor_saves = TokenThresholds(
            [parse_token_count(t) for t in args.anchor_tokens.split(",") if t.strip()])
        anchor_saves.skip_through(tokens_consumed)
        anchor_dir = Path(args.checkpoint_dir) / "anchors"
        anchor_mgr = (sharded_checkpoint_manager(args, fsdp_mesh, rank, anchor_dir, keep_last_n=0) if use_fsdp2
                      else CheckpointManager(checkpoint_dir=anchor_dir, rank=rank, keep_last_n=0))

    # -- SIGTERM handler -------------------------------------------------------
    sigterm = SIGTERMHandler()
    stopping = False  # the stop request every rank has agreed on (any_rank_stopping, once per step)
    stop_file = Path(args.stop_file) if getattr(args, "stop_file", None) else None
    if stop_file is not None:
        # A request (or its marker) left from an earlier stop would end this run at its first step.
        if is_main:
            for _f in (stop_file, stop_saved_marker(stop_file)):
                _f.unlink(missing_ok=True)
        if dist.is_initialized():
            dist.barrier()

    # -- Geometric monitoring (rank 0; every rank with --geo_monitor_sharded) ---
    monitor: Optional[GeometricMonitor] = None
    geo_replica = None  # under FSDP2: a plain copy of the model the monitor runs on (fsdp.MonitorReplica)
    geo_sharded = bool((getattr(args, "geo_monitor_sharded", False) or use_fsdp2) and dist.is_initialized()
                       and dist.get_world_size() > 1)
    if args.geo_monitor and (is_main or geo_sharded):
        geo_schedule_str = getattr(args, "geo_monitor_schedule", None)
        if geo_schedule_str:
            schedule = MonitorSchedule.from_string(geo_schedule_str)
            logger.info("Geo monitor schedule: %s", schedule.phases)
        else:
            schedule = MonitorSchedule.fixed(args.geo_monitor_tier1_every)
            logger.info("Geo monitor fixed cadence: every %d steps", args.geo_monitor_tier1_every)
        monitor_config = MonitorConfig(
            schedule=schedule,
            tier1_every=args.geo_monitor_tier1_every,
            tier2_every=args.geo_monitor_tier2_every,
            sharded=geo_sharded,
            sharpness_split=getattr(args, "geo_sharpness_split", "none"),
            watch_ffn_sites=watch_sites,
        )
        if use_fsdp2:
            from kotodama.training.fsdp import MonitorReplica

            geo_replica = MonitorReplica(model, device)
            monitor = GeometricMonitor(geo_replica.model, monitor_config)
            if is_main:
                logger.info("Geo monitor under FSDP2: runs on a full bf16 replica on every rank, refreshed from the "
                            "shards at each monitor step")
        else:
            monitor = GeometricMonitor(unwrap_ddp(model), monitor_config)

        # Build or restore fixed probe batch for longitudinal monitoring.
        # Restoring from checkpoint ensures metrics are comparable across
        # stop/resume cycles (TwoNN, RankMe are sensitive to input sequences).
        _restored_probe = False
        if ckpt_state is not None and "probe_batch" in ckpt_state:
            monitor.set_probe_batch(ckpt_state["probe_batch"])
            logger.info("Probe batch restored from checkpoint")
            _restored_probe = True

        if not _restored_probe and is_main:
            probe_ids: list[torch.Tensor] = []
            # The probe must not advance the training stream: rank 0 would skip
            # ahead of the other ranks, and the saved (rank-0) data position
            # would then shift every rank on resume.
            _pre_probe_state = dataset.state_dict() if hasattr(dataset, "state_dict") else None
            probe_iter = _make_data_iter()
            probe_tokens_needed = min(
                monitor_config.tier1_probe_size, 64
            )  # sequences, not tokens
            for _ in range(probe_tokens_needed):
                try:
                    sample = next(probe_iter)
                    if isinstance(sample, dict):
                        probe_ids.append(sample["input_ids"])
                    else:
                        probe_ids.append(sample)
                except StopIteration:
                    break
            del probe_iter
            if _pre_probe_state is not None:
                dataset.load_state_dict(_pre_probe_state)
                data_iter = _make_data_iter()
            if probe_ids:
                probe_batch = torch.cat(probe_ids, dim=0)[:probe_tokens_needed]
                monitor.set_probe_batch(probe_batch)
            logger.info("Geometric monitor ready (probe batch: %s)", tuple(probe_batch.shape))
        if geo_sharded:
            # Every rank probes its share of rank 0's probe batch (built above, or restored from the checkpoint).
            _probe_obj = [monitor._probe_batch.cpu() if is_main and monitor._probe_batch is not None else None]
            dist.broadcast_object_list(_probe_obj, src=0)
            if _probe_obj[0] is None:
                raise RuntimeError("--geo_monitor_sharded: rank 0 has no probe batch")
            monitor.set_probe_batch(_probe_obj[0])
            if is_main:
                logger.info("Geo monitor sharded over %d ranks", dist.get_world_size())

    # The model, optimizers, data and probe own their live state. Release the checkpoint's extra device copy.
    recipe = averaging_recipe(config, scheduler, stream_record, vars(args))
    new_order = ckpt_state is not None and fork_step == ckpt_state["step"]
    lineage = start_trajectory(ckpt_state, recipe=recipe,
                               reset=new_order or getattr(args, "reset_rng_on_resume", False))
    resume_rng = ckpt_state.get("rank_rng") if ckpt_state is not None else None
    _energy_tel = (EnergyTelemetry(raw_model, checkpoint=ckpt_state)
                   if getattr(raw_model.config, "attn_res_energy_steps", 0) > 0 else None)
    del ckpt_state

    # The token flag can be superseded by a step count. Keep the resolved schedule distinct from this launch.
    token_plan = _token_plan(total_steps=total_steps, loop_end=loop_end, start_step=start_step,
                             tokens_at_start=tokens_consumed, full_accum=grad_accum,
                             global_micro_tokens=tokens_per_global_micro, initial_fraction=args.batch_ramp_initial,
                             ramp_pct=args.batch_ramp_pct) if is_main else {}

    # -- Wandb logger (rank 0 only) -------------------------------------------
    wb: Optional[WandbLogger] = None
    if is_main and args.wandb:
        wb = WandbLogger(
            project=args.wandb_project,
            run_name=args.wandb_run_name,
            config={
                "model_size": args.model_size,
                "total_tokens": total_tokens,
                **token_plan,
                "total_steps": total_steps,
                "grad_accum": grad_accum,
                "tokens_per_step": tokens_per_step,
                "micro_batch_size": micro_batch,
                "sequence_length": seq_len,
                "world_size": world_size,
                "muon_lr": args.muon_lr,
                "muon_ns_coefficients": args.muon_ns_coefficients or "original",
                "adamw_lr": args.adamw_lr,
                "warmup_steps": args.warmup_steps,
                "precision": "bf16",
                "parallelism": "fsdp2" if use_fsdp2 else (f"tp{tp_size}" if tp_size > 1 else "ddp"),
                "tp_size": tp_size,
                "dp_size": dp_size,
                "activation_checkpointing": args.activation_checkpointing,
                "use_liger": getattr(args, "use_liger", False),
                "attn_impl": getattr(args, "attn_impl", "auto"),
            },
            log_dir=args.checkpoint_dir,
            tags=["pretraining", args.model_size],
        )

    # -- Profiler setup --------------------------------------------------------
    _profiler = None
    _profile_end_step = -1
    if getattr(args, "profile", False) and is_main:
        _profile_dir = Path(args.profile_dir or args.checkpoint_dir) / "profile"
        _profile_dir.mkdir(parents=True, exist_ok=True)
        _profile_start = args.profile_start_step
        _profile_end_step = _profile_start + args.profile_steps
        logger.info(
            "Profiler enabled: steps %d-%d, output: %s",
            _profile_start, _profile_end_step, _profile_dir,
        )

    # -- Eval helper -----------------------------------------------------------
    # Every rank calls it (the loss is all-reduced over the data-parallel group).
    def run_eval(step: int) -> Optional[float]:
        if eval_iter_fn is None or eval_every <= 0:
            return None
        model.eval()
        try:
            result = held_out_loss(model, eval_iter_fn(), eval_batches, device, flex_mask_builder, dp_group)
        finally:
            model.train()
        if result is None:
            return None
        avg, count = result
        if is_main:
            logger.info("  eval: loss=%.4f ppl=%.2f (%d batches over all ranks)", avg, math.exp(min(avg, 20)), count)
            if wb is not None:
                wb.log_custom(step, {"eval/loss": avg, "eval/perplexity": math.exp(min(avg, 20))})
            hm_log(step, **{"eval/loss": avg, "eval/perplexity": math.exp(min(avg, 20))})
        return avg

    # -- In-loop evals (live weights; every rank, deterministic schedule) --------
    inloop: Optional[InloopEvaluator] = None
    _inloop_cfg = InloopConfig.from_args(args)
    if _inloop_cfg.suites:
        if tp_size > 1:
            raise ValueError("--inloop_evals is not supported with --tp_size > 1 "
                             "(prompts are sharded across ranks; TP shards the model)")
        inloop = InloopEvaluator(
            _inloop_cfg, out_dir=args.checkpoint_dir, rank=rank, world_size=world_size,
            device=device, max_seq_len=config.max_position_embeddings,
            vocab_size=config.vocab_size, log_fn=hm_log, tokenizer_name=presets.tokenizer_for(config))
        _cum_tokens = None
        if args.batch_ramp_pct > 0 and args.batch_ramp_initial < 1.0:
            _cum_tokens = list(itertools.accumulate(
                _compute_grad_accum_for_step(s, total_steps, grad_accum,
                                             args.batch_ramp_initial, args.batch_ramp_pct)
                * tokens_per_global_micro for s in range(total_steps)))
        inloop.plan(total_steps, decay_start_step(total_steps, args.decay_start_pct),
                    final_step=loop_end - 1, start_step=start_step, cum_tokens=_cum_tokens)

    # -- Data prefetcher ---------------------------------------------------------
    # Started AFTER resume + probe-batch setup: both iterate the same dataset
    # object, and the prefetch thread must not race their position advances.
    prefetcher: Optional[_PrefetchIterator] = None
    prefetch_depth = getattr(args, "prefetch_batches", 2)
    if prefetch_depth > 0:
        prefetcher = _PrefetchIterator(_make_data_iter, dataset, depth=prefetch_depth)
        data_iter = prefetcher
        if is_main:
            logger.info("Data prefetcher enabled (depth=%d)", prefetch_depth)

    def _current_data_state() -> Optional[dict[str, Any]]:
        """Dataset state for checkpointing — from the prefetcher when active,
        so prefetched-but-unconsumed batches are not skipped on resume."""
        cursor = prefetcher.consumed_state if prefetcher is not None else dataset.state_dict()
        return data_resume.training_state(cursor, stream_record, data_forks)

    def _checkpoint_extra() -> dict[str, Any]:
        # All ranks contribute, including those that do not write the model or its shards.
        extra: dict[str, Any] = {"rank_rng": capture_rank_rng(device), "training_lineage": lineage,
                                 "averaging_recipe": recipe}
        if _energy_tel is not None:
            extra.update(_energy_tel.checkpoint_fields())
        if monitor is not None and monitor._probe_batch is not None:
            extra["probe_batch"] = monitor._probe_batch.cpu()
        return extra

    # -- FlexAttention doc-mask builder -------------------------------------------
    flex_mask_builder: Optional[_FlexBlockMaskBuilder] = None
    if getattr(args, "attn_impl", "auto") == "flex" and doc_masking:
        flex_mask_builder = _FlexBlockMaskBuilder(device)
        if is_main:
            logger.info("FlexAttention BlockMask builder enabled (doc masking)")

    # -- MFU accounting ----------------------------------------------------------
    flops_per_token = _model_flops_per_token(param_count, config, seq_len)
    peak_flops_total = world_size * getattr(args, "peak_tflops_per_gpu", 2250.0) * 1e12
    if is_main:
        logger.info(
            "MFU accounting: %.2e model FLOPs/token, peak %.1f TFLOPs/GPU x %d GPUs",
            flops_per_token, getattr(args, "peak_tflops_per_gpu", 2250.0), world_size,
        )

    # -- Training loop ---------------------------------------------------------
    if is_main:
        logger.info("Starting training from step %d", start_step)
        hm_config({
            **{k: (",".join(map(str, v)) if isinstance(v, (list, tuple)) else v)
               for k, v in vars(args).items()},
            **token_plan,
            "total_steps": total_steps, "grad_accum": grad_accum,
            "tokens_per_step": tokens_per_step, "micro_batch_size": micro_batch,
            "sequence_length": seq_len, "world_size": world_size,
            "dp_size": dp_size, "tp_size": tp_size, "param_count": param_count,
            "parallelism": "fsdp2" if use_fsdp2 else (f"tp{tp_size}" if tp_size > 1 else "ddp"),
            "start_step": start_step,
        })

    model.train()
    step_t0 = time.time()
    interval_start_tokens = tokens_consumed
    log_loss_accum = 0.0
    log_loss_rank0_accum = 0.0
    if is_main:
        logger.info("Logged loss = the step loss averaged over all %d ranks (the whole batch); loss_rank0 = rank 0's "
                    "share alone (what train/loss meant before the all-rank mean)", world_size)
    log_z_loss_accum = 0.0
    log_steps = 0
    log_data_wait = 0.0

    # Pre-allocate loss accumulators on GPU to avoid .item() sync per micro-step
    _loss_accum = torch.zeros(1, device=device)
    _z_loss_accum = torch.zeros(1, device=device)
    # Log-window extremes: loss/grad_norm are logged every log_every steps, so a
    # one-step spike between log steps would otherwise never reach telemetry.
    # Kept on device (no extra sync); read once per log step.
    _gn_win_max = torch.zeros((), device=device)
    _gn_win_clipped = torch.zeros((), device=device)
    _loss_win_max = -math.inf

    # Rank-data guard (check_rank_batches_distinct) for the first --rank_data_guard_steps steps of every launch.
    # KOTODAMA_DEBUG_BATCH_HASH=N also logs every rank's batch digests for steps < N (comparable across runs).
    _guard_steps = int(getattr(args, "rank_data_guard_steps", 20) or 0)
    _fsdp2_defer = bool(getattr(args, "fsdp2_defer_grad_sync", False))
    _hsdp = use_fsdp2 and int(getattr(args, "fsdp2_replicas", 1)) > 1
    _debug_hash_steps = int(os.environ.get("KOTODAMA_DEBUG_BATCH_HASH", "0") or 0)
    _balance_stats: dict[str, float] = {}  # the last step's deal (--balance_windows), logged with the step

    _gc_timer = GcTimer()
    gc.callbacks.append(_gc_timer)
    # Evals, probes and saves are timed apart so perf/tokens_per_sec reads training alone.
    _side = SideTimer(sync=torch.cuda.synchronize if device.type == "cuda" else None)
    _manual_gc = int(getattr(args, "manual_gc_interval", 0) or 0)
    _post_step_modules = post_step_modules(raw_model)
    if _manual_gc > 0:
        # Automatic collections run on each rank's own schedule; in a multi-rank step every collective then waits for
        # whichever rank is mid-collection. Collect on every rank together instead, every N steps.
        gc.disable()
        if is_main:
            logger.info("Manual garbage collection: automatic off, a full collection every %d steps on every rank",
                        _manual_gc)
    last_periodic_step: int | None = None
    # Loader base seeds use dedicated generators, so a prefetch thread cannot race this restore.
    if start_step > 0:
        restore_rank_rng(resume_rng, device, reset=getattr(args, "reset_rng_on_resume", False))

    for step in range(start_step, loop_end):
        # Start profiler at the configured step
        if _profiler is None and is_main and step == getattr(args, "profile_start_step", -1) and getattr(args, "profile", False):
            _profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                with_flops=True,
                profile_memory=True,
            )
            _profiler.__enter__()
            logger.info("Profiler started at step %d", step)
        _loss_accum.zero_()
        _z_loss_accum.zero_()

        # Batch size ramp: dynamically adjust grad_accum
        current_grad_accum = _compute_grad_accum_for_step(
            step, total_steps, grad_accum,
            initial_batch_fraction=args.batch_ramp_initial,
            ramp_pct=args.batch_ramp_pct,
        )

        if micro_stats is not None:
            micro_stats.begin(current_grad_accum)
        def _fetch(micro: int) -> Any:
            nonlocal data_iter, log_data_wait
            _t_data = time.perf_counter()
            try:
                b = next(data_iter)
            except StopIteration:
                data_iter = _make_data_iter()
                b = next(data_iter)
            log_data_wait += time.perf_counter() - _t_data
            if step - start_step < _guard_steps or step < _debug_hash_steps:
                _ids = b["input_ids"] if isinstance(b, dict) else b
                _digests = check_rank_batches_distinct(_ids, dp_group, device, step=step, micro=micro)
                if is_main and step < _debug_hash_steps:
                    logger.info("batch-hash step=%d micro=%d shape=%s digests=%s",
                                step, micro, tuple(_ids.shape), ",".join(f"{d:016x}" for d in _digests))
            return b

        # --balance_windows: the whole step's windows are read up front (each rank's own, as without it; the batch
        # digests above are of those) and dealt across ranks and micro-steps by attention cost.
        _step_batches = (rebalance_step([_fetch(m) for m in range(current_grad_accum)], seq_len, device, dp_group,
                                        eos_id=getattr(dataset, "eos_id", 0), stats=_balance_stats)
                         if balance_windows else None)
        _trained: list[int] = []  # digests of the windows this rank trains this step (KOTODAMA_DEBUG_BATCH_HASH)
        for micro_step in range(current_grad_accum):
            batch = _step_batches[micro_step] if _step_batches is not None else _fetch(micro_step)
            if step < _debug_hash_steps and isinstance(batch, dict):
                _trained.extend(batch_digest(w) for w in batch["input_ids"].reshape(-1, seq_len))

            # Unpack: doc_masking yields dict, legacy yields tensor
            if doc_masking:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                cu_seqlens = batch["cu_seqlens"].to(device, non_blocking=True)
                position_ids = batch["position_ids"].to(device, non_blocking=True)
                max_seqlen_batch = batch["max_seqlen"]
                if varlen_dynamic:
                    # One dynamic compile instead of a static one plus a recompile per varying input: the doc
                    # count is dynamic from the first trace, and max_seqlen is the static upper bound (exact for
                    # the varlen kernels: scripts/utils/fa4_maxseqlen_parity.py) instead of a per-batch int whose
                    # first new value recompiles each rank at a different step.
                    torch._dynamo.maybe_mark_dynamic(cu_seqlens, 0)
                    max_seqlen_batch = seq_len
            else:
                input_ids = batch.to(device, non_blocking=True)
                cu_seqlens = None
                position_ids = None
                max_seqlen_batch = None

            block_mask = (
                flex_mask_builder.build(position_ids)
                if flex_mask_builder is not None and position_ids is not None
                else None
            )

            # Skip gradient sync on all but the last micro-step.
            # no_sync() only exists on DDP-wrapped models; FSDP2 defers its reduce-scatter on request.
            if use_fsdp2 and _fsdp2_defer:
                model.set_requires_gradient_sync(micro_step == current_grad_accum - 1)
            elif use_fsdp2 and _hsdp:
                # HSDP: reduce-scatter inside each replica every micro-step, all-reduce across replicas (the
                # inter-node hop) once per step, on the accumulated shard.
                model.set_requires_all_reduce(micro_step == current_grad_accum - 1)
            sync_ctx = (
                model.no_sync()
                if hasattr(model, "no_sync") and micro_step < current_grad_accum - 1
                else nullcontext()
            )

            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = model(
                        input_ids,
                        labels=input_ids,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen_batch,
                        position_ids=position_ids,
                        block_mask=block_mask,
                    )
                    loss = output["loss"] / current_grad_accum

                loss.backward()

            if micro_stats is not None:
                micro_stats.after_micro(micro_step, output["loss"])
            _loss_accum += output["loss"].detach()
            if "z_loss" in output:
                _z_loss_accum += output["z_loss"].detach()

        if step < _debug_hash_steps and _trained:
            # The multiset of windows the whole step trained (every rank, every micro-step): equal across runs with
            # the same data seed whatever the deal (--balance_windows only moves windows between ranks/micro-steps).
            _pool: list[Any] = [_trained]
            if dist.is_initialized() and dist.get_world_size(dp_group) > 1:
                _pool = [None] * dist.get_world_size(dp_group)
                dist.all_gather_object(_pool, _trained, group=dp_group)
            if is_main:
                _flat = sorted(h for part in _pool for h in part)
                logger.info("step-multiset step=%d windows=%d digest=%016x moved=%.2f", step, len(_flat),
                            batch_digest(torch.tensor(_flat, dtype=torch.int64)) & (2**64 - 1),
                            _balance_stats.get("balance/windows_moved_frac", 0.0))

        # Single GPU→CPU sync after all micro-steps
        step_loss_rank0 = _loss_accum.item() / current_grad_accum  # this rank's share (rank 0's is logged too)
        step_loss, step_z_loss = step_losses(step_loss_rank0, _z_loss_accum.item() / current_grad_accum, step,
                                             device, args.checkpoint_dir)

        grad_norm = finish_step_grads(model, raw_model, tp_group, args.gradient_clip, use_fsdp2,
                                      norm_fp32=getattr(args, "clip_norm_fp32", False))
        if is_dtensor(grad_norm):
            grad_norm = grad_norm.full_tensor()

        _gn_t = grad_norm if isinstance(grad_norm, torch.Tensor) else torch.tensor(float(grad_norm), device=device)
        _gn_win_max = torch.maximum(_gn_win_max, _gn_t.detach().float())
        if args.gradient_clip > 0:
            _gn_win_clipped = _gn_win_clipped + (_gn_t.detach().float() > args.gradient_clip).float()

        # Per-micro grad stats; on a spike, the PRE-update weights + the step's record (before the optimizer step)
        if micro_stats is not None:
            _micro_rec = micro_stats.finish(step, float(_gn_t))
            if is_main:
                micro_stats.write(_micro_rec)
            if spike_det is not None:
                _spike = torch.tensor([float(is_main and spike_det.update(float(_gn_t)))], device=device)
                if dist.is_available() and dist.is_initialized():
                    dist.broadcast(_spike, src=0)  # one decision for every rank (the save below barriers)
                if _spike.item() > 0:
                    _sdir = Path(args.checkpoint_dir) / "spikes"
                    if is_main:
                        logger.warning("grad-norm spike at step %d: %.3f > %.1f x median %.3f — saving pre-step "
                                       "weights to %s", step, float(_gn_t), spike_det.factor,
                                       spike_det.last_median, _sdir)
                        _sdir.mkdir(parents=True, exist_ok=True)
                        (_sdir / f"step_{step:08d}.json").write_text(json.dumps(
                            {**_micro_rec, "median": spike_det.last_median, "factor": spike_det.factor,
                             "tokens_consumed": tokens_consumed}))
                    with _side():
                        save_weights_only(_sdir, step, model, tokens_consumed, rank=rank)

        # Per-layer gradient analysis (before optimizer step clears grads)
        # Readers of sharded parameters are collective: under FSDP2 every rank computes, rank 0 logs.
        if (wb is not None or (use_fsdp2 and args.wandb)) and step % 50 == 0:
            grad_metrics = _per_layer_grad_norms(raw_model)
            if wb is not None:
                wb.log_custom(step, grad_metrics)
        _ng_every_h = getattr(args, "norm_gain_every", 0)
        if (is_main or use_fsdp2) and _ng_every_h > 0 and (step % _ng_every_h == 0 or step == loop_end - 1):
            try:
                _health = _layer_health_metrics(raw_model)
                if is_main:
                    hm_log(step, **_health)
            except Exception as e:  # telemetry must never stop a run (e.g. sharded params)
                if not getattr(_layer_health_metrics, "_warned", False):
                    logger.warning("layer health metrics disabled: %s: %s", type(e).__name__, e)
                    _layer_health_metrics._warned = True  # type: ignore[attr-defined]

        # EoS sharpness (needs live gradients, must be before zero_grad)
        if monitor is not None and monitor.should_monitor(step):
            with _side():
                if geo_replica is not None:
                    geo_replica.refresh(with_grads=True)
                try:
                    eos_metrics = monitor.compute_sharpness(step)
                finally:
                    if geo_replica is not None:
                        geo_replica.drop_grads()
            if eos_metrics and is_main:
                if wb is not None:
                    wb.log_geo(step, eos_metrics)
                hm_log(step, **{k: v for k, v in eos_metrics.items() if isinstance(v, (int, float))})

        # LR for THIS step, set before the optimizer uses it: stepping the
        # scheduler afterwards ran step 0 at the full base LR (an unwarmed step
        # on random init) and every later step one multiplier behind.
        scheduler.step(step)

        # fp8 under DDP can freeze the AttnRes routing (bit-exact zero query gradients; mechanism unexplained): fail fast.
        if (step == FROZEN_ROUTING_CHECK_STEP and not use_fsdp2 and getattr(args, "fp8", False)
                and config.attn_res):
            _frozen = frozen_routing_queries(raw_model)
            if _frozen:
                raise RuntimeError(f"{len(_frozen)} AttnRes routing queries are still exactly zero at step {step} "
                                   f"under DDP + fp8 (their gradients are exactly zero), e.g. {_frozen[:3]}; use --fsdp2 or drop --fp8")

        # Energy routing that no forward path passes is silently the plain router: fail fast.
        if step == FROZEN_ROUTING_CHECK_STEP and getattr(config, "attn_res_energy_steps", 0) > 0 and config.attn_res:
            _dead = frozen_energy_sigmas(raw_model)
            if _dead:
                raise RuntimeError(f"{len(_dead)} energy-routing sigmas are still exactly zero at step {step}, e.g. "
                                   f"{_dead[:3]}: their sites route without the energy (e.g. a compile scope that calls "
                                   f"the router without it)")

        # Optimizer step (--time_optimizer_step: wall time of the two steps on log steps, between device syncs)
        _time_opt = getattr(args, "time_optimizer_step", False) and (
            step % args.log_every == 0 or step == loop_end - 1)
        if _time_opt:
            torch.cuda.synchronize(device)
            _t_opt = time.perf_counter()
        muon_opt.step()
        adamw_opt.step()
        if _time_opt:
            torch.cuda.synchronize(device)
            _opt_step_s = time.perf_counter() - _t_opt
        muon_opt.zero_grad(set_to_none=True)
        adamw_opt.zero_grad(set_to_none=True)
        for _m in _post_step_modules:      # external modules' between-step state (codebooks, balance biases)
            _m.after_optimizer_step(step)
        if _manual_gc and step == start_step:
            # the first step built the compiled graphs; from here a full collection scans only new objects
            _frozen = freeze_long_lived_objects()
            if is_main:
                logger.info("Manual garbage collection: %d long-lived objects frozen after the first step", _frozen)
        elif _manual_gc and (step + 1) % _manual_gc == 0:
            gc.collect()  # every rank at the same step boundary, so no rank's collection stalls the others mid-step

        # Track tokens (use current_grad_accum for accurate counting)
        current_tokens_per_step = current_grad_accum * tokens_per_global_micro
        tokens_consumed += current_tokens_per_step

        # -- Logging -----------------------------------------------------------
        log_loss_accum += step_loss
        log_loss_rank0_accum += step_loss_rank0
        log_z_loss_accum += step_z_loss
        _loss_win_max = max(_loss_win_max, step_loss)
        log_steps += 1

        _log_now = step % args.log_every == 0 or step == loop_end - 1
        _ng_every = getattr(args, "norm_gain_every", 0)
        _norm_gains = (_norm_gain_metrics(raw_model)
                       if (is_main or use_fsdp2) and _log_now and _ng_every > 0
                       and (step % _ng_every == 0 or step == loop_end - 1) else None)
        _energy_stats = (_energy_tel(raw_model, max(log_steps, 1))
                         if _energy_tel is not None and (is_main or use_fsdp2) and _log_now else None)
        if is_main and _log_now:
            elapsed = time.time() - step_t0
            avg_loss = log_loss_accum / max(log_steps, 1)
            avg_z_loss = log_z_loss_accum / max(log_steps, 1)
            # Accumulation can change inside a log window, and the first window after a resume can be short.
            interval_tokens = tokens_consumed - interval_start_tokens
            window_metrics = {"train/log_window_steps": log_steps, "train/log_window_tokens": interval_tokens}
            _rates = _side.rates(interval_tokens, log_steps, elapsed)
            tokens_per_sec, iters_per_sec = _rates["tokens_per_sec"], _rates["iters_per_sec"]
            step_time_s = _rates["step_time_s"]
            window_metrics.update({"perf/tokens_per_sec_wall": _rates["tokens_per_sec_wall"],
                                   "perf/side_s": _rates["side_s"]})
            lrs = scheduler.get_last_lr()
            gpu_mem = torch.cuda.max_memory_allocated(device) / 1e9
            gpu_reserved = torch.cuda.memory_reserved(device) / 1e9  # what the caching allocator holds right now
            _grad_norm_scalar = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm
            _gc_stats = _gc_timer.take()  # gc passes since the last logged step
            mfu = flops_per_token * tokens_per_sec / peak_flops_total
            data_wait_per_step = log_data_wait / max(log_steps, 1)

            logger.info(
                "step=%d/%d | loss=%.4f | loss_rank0=%.4f | z_loss=%.6f | grad_norm=%.3f | "
                "muon_lr=%.6f | adamw_lr=%.6f | tok/s=%.0f (wall %.0f) | it/s=%.2f | "
                "mfu=%.1f%% | data_wait=%.3fs | tokens=%.3fB | gpu_mem=%.1fGB | reserved=%.1fGB | gc2=%d/%.0fms",
                step,
                total_steps,
                avg_loss,
                log_loss_rank0_accum / max(log_steps, 1),
                avg_z_loss,
                _grad_norm_scalar,
                lrs["muon_lr"],
                lrs["adamw_lr"],
                tokens_per_sec,
                _rates["tokens_per_sec_wall"],
                iters_per_sec,
                mfu * 100.0,
                data_wait_per_step,
                tokens_consumed / 1e9,
                gpu_mem,
                gpu_reserved,
                int(_gc_stats["gc/gen2_count"]),
                _gc_stats["gc/gen2_ms"],
            )
            if _time_opt:
                logger.info("  opt_step=%.4fs (%.2f%% of the mean step %.3fs)", _opt_step_s,
                            100.0 * _opt_step_s / max(step_time_s, 1e-9),
                            step_time_s)

            if wb is not None:
                wb.log_step(
                    step=step,
                    loss=avg_loss,
                    z_loss=avg_z_loss,
                    grad_norm=_grad_norm_scalar,
                    muon_lr=lrs["muon_lr"],
                    adamw_lr=lrs["adamw_lr"],
                    tokens_per_sec=tokens_per_sec,
                    iters_per_sec=iters_per_sec,
                    tokens_consumed=tokens_consumed,
                    gpu_mem_gb=gpu_mem,
                    step_time_s=step_time_s,
                )
                wb.log_custom(step, {
                    **window_metrics,
                    "perf/mfu": mfu,
                    "perf/data_wait_s_per_step": data_wait_per_step,
                })

            if is_main:
                _gn_max_s, _gn_clip_s = torch.stack([_gn_win_max, _gn_win_clipped]).tolist()
                hm_log(
                    step,
                    **{"train/loss": avg_loss, "train/grad_norm": _grad_norm_scalar,
                       **window_metrics,
                       "train/loss_rank0": log_loss_rank0_accum / max(log_steps, 1),
                       "train/perplexity": math.exp(min(avg_loss, 20)),
                       "train/loss_max": _loss_win_max,
                       "train/grad_norm_max": _gn_max_s,
                       "train/grad_clip_frac": _gn_clip_s / max(log_steps, 1),
                       "train/z_loss": avg_z_loss,
                       **_gc_stats,
                       **_balance_stats,
                       **(_micro_summary(_micro_rec) if _micro_rec is not None else {}),
                       "train/muon_lr": lrs["muon_lr"],
                       "train/adamw_lr": lrs["adamw_lr"],
                       "tokens_seen": float(tokens_consumed),
                       "perf/tokens_per_sec": tokens_per_sec,
                       "perf/iters_per_sec": iters_per_sec,
                       "perf/step_time_s": step_time_s,
                       "perf/data_wait_s_per_step": data_wait_per_step,
                       "perf/gpu_mem_gb": gpu_mem,
                       "perf/gpu_reserved_gb": gpu_reserved,
                       "perf/mfu": mfu,
                       **({"perf/opt_step_s": _opt_step_s} if _time_opt else {})},
                )

            if _norm_gains is not None:
                hm_log(step, **_norm_gains)
            if is_main and _energy_stats is not None:
                hm_log(step, **_energy_stats)

            # Reset accumulators
            log_loss_accum = 0.0
            log_loss_rank0_accum = 0.0
            log_z_loss_accum = 0.0
            _gn_win_max = torch.zeros((), device=device)
            _gn_win_clipped = torch.zeros((), device=device)
            _loss_win_max = -math.inf
            log_steps = 0
            interval_start_tokens = tokens_consumed
            log_data_wait = 0.0
            step_t0 = time.time()

        # -- Geometric monitoring (rank 0; every rank when sharded) ------------
        if monitor is not None and monitor.should_monitor(step):
            with _side():
                if geo_replica is not None:
                    geo_replica.refresh()
                geo_metrics = monitor.compute_all(step)
            if geo_metrics and is_main:
                if wb is not None:
                    wb.log_geo(step, geo_metrics)
                hm_log(step, **{k: v for k, v in geo_metrics.items() if isinstance(v, (int, float))})
                if step % args.log_every == 0:
                    logger.info(
                        "  geo: RankMe=%.1f, σ_max=%.4f, time=%.1fs",
                        geo_metrics.get("geo/rankme_last", 0),
                        geo_metrics.get("eoc/sigma_max", 0),
                        geo_metrics.get("geo/compute_all_time_s", 0),
                    )

        # -- Profiler step/stop ------------------------------------------------
        if _profiler is not None:
            _profiler.step()
            if step >= _profile_end_step:
                _profiler.__exit__(None, None, None)
                # Write chrome trace
                trace_path = _profile_dir / "chrome_trace.json"
                _profiler.export_chrome_trace(str(trace_path))
                # Write summary table
                summary_path = _profile_dir / "profile_summary.txt"
                summary = _profiler.key_averages().table(
                    sort_by="cuda_time_total", row_limit=60,
                )
                flops = _profiler.key_averages().table(
                    sort_by="flops", row_limit=20,
                )
                with open(summary_path, "w") as f:
                    f.write(summary)
                    f.write("\n\n--- FLOPS ---\n\n")
                    f.write(flops)
                logger.info(
                    "Profiler stopped at step %d. Trace: %s, Summary: %s",
                    step, trace_path, summary_path,
                )
                _profiler = None

        # -- Checkpoint --------------------------------------------------------
        should_save = (
            step > 0
            and args.save_every > 0
            and step % args.save_every == 0
        )

        if should_save:
            _spread = param_checksum_spread(raw_model)
            if is_main:
                hm_log(step, **{"dist/param_checksum_spread": _spread})
                if _spread != 0.0:
                    logger.error("RANK DESYNC at step %d: weight checksum spread %.6e "
                                 "across DDP ranks (replicas must be bitwise identical)",
                                 step, _spread)
            data_state = _current_data_state()
            with _side():
                ckpt_mgr.save(
                    step=step,
                    model=model,
                    muon_opt=muon_opt,
                    adamw_opt=adamw_opt,
                    scheduler=scheduler,
                    tokens_consumed=tokens_consumed,
                    data_state=data_state,
                    extra=_checkpoint_extra(),
                )
            last_periodic_step = step

        if weight_saves is not None and weight_saves.due(tokens_consumed):
            with _side():
                save_weights_only(Path(args.checkpoint_dir) / "weights", step, model,
                                  tokens_consumed, rank=rank, lineage=lineage, phase=scheduler.phase(step))
        if anchor_saves is not None and anchor_mgr is not None and anchor_saves.due(tokens_consumed):
            with _side():
                anchor_mgr.save(
                    step=step, model=model, muon_opt=muon_opt, adamw_opt=adamw_opt,
                    scheduler=scheduler, tokens_consumed=tokens_consumed,
                    data_state=_current_data_state(), extra=_checkpoint_extra(),
                )

        # -- Stop request, agreed by every rank ----------------------------------
        # A SIGTERM reaches each rank (and each node) at its own moment. Every stop decision below reads this one
        # agreed value, so all ranks run the same collectives (evals, the stop save, the final save).
        stopping = stopping or any_rank_stopping(
            sigterm.received or (stop_file is not None and is_main and stop_file.exists()), device)

        # -- In-loop evals (weights == checkpoint step_<step>) -------------------
        if inloop is not None and inloop.due(step):
            with _side(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                _il = inloop.run(step, model, tokens_consumed, stop_requested=stopping)
            if _il and wb is not None:
                wb.log_custom(step, _il)

        # -- Eval on held-out data ---------------------------------------------
        if eval_every > 0 and step > 0 and step % eval_every == 0:
            with _side(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                run_eval(step)

        # Commit wandb step (after all log calls including eval)
        if wb is not None:
            wb.commit(step)

        # -- Stop request (SIGTERM or --stop_file) -------------------------------
        if stopping:
            if args.save_every <= 0:
                if is_main:
                    logger.info("Stop request — exiting, checkpoint skipped (save_every<=0)")
                break
            if should_save:  # this step's periodic save already holds it (the same on every rank)
                if is_main:
                    logger.info("Stop request — exiting; step %d was just saved", step)
                break
            if is_main:
                logger.info("Stop request — saving checkpoint at step %d", step)
            data_state = _current_data_state()
            # Use blocking save for SIGTERM (async may not finish before SIGKILL)
            save_fn = (
                ckpt_mgr.save_blocking
                if hasattr(ckpt_mgr, "save_blocking")
                else ckpt_mgr.save
            )
            save_fn(
                step=step,
                model=model,
                muon_opt=muon_opt,
                adamw_opt=adamw_opt,
                scheduler=scheduler,
                tokens_consumed=tokens_consumed,
                data_state=data_state,
                extra=_checkpoint_extra(),
            )
            break

    # -- Final -----------------------------------------------------------------
    # All ranks must participate in save (it contains a barrier).
    # save_every <= 0 disables ALL saves (benchmark/canary runs): a 7B final
    # checkpoint is ~30GB+, more than a small root filesystem holds, and an
    # ENOSPC on that final save crashes a run that already completed.
    # A periodic save can already own the final step, including its data cursor and probe.
    if not stopping and args.save_every > 0 and start_step < loop_end and last_periodic_step != loop_end - 1:
        data_state = _current_data_state()
        ckpt_mgr.save(
            step=loop_end - 1,
            model=model,
            muon_opt=muon_opt,
            adamw_opt=adamw_opt,
            scheduler=scheduler,
            tokens_consumed=tokens_consumed,
            data_state=data_state,
            extra=_checkpoint_extra(),
        )

    # Stop the prefetch thread before teardown
    if prefetcher is not None:
        prefetcher.shutdown()

    # Flush async checkpoint queue before shutting down
    if hasattr(ckpt_mgr, "shutdown"):
        ckpt_mgr.shutdown()
    if stopping:
        mark_stop_saved(stop_file, is_main)

    if is_main and not stopping:
        completed_steps = max(start_step, loop_end)
        logger.info(
            "Training complete: %d steps%s, %.2fB tokens%s",
            completed_steps,
            f" (stopped early, schedule {total_steps})" if completed_steps < total_steps else "",
            tokens_consumed / 1e9,
            " (no checkpoint — save_every<=0)" if args.save_every <= 0 else "",
        )

    # Upload final checkpoint to HuggingFace
    if is_main and not stopping and getattr(args, "hf_upload_repo", None):
        _upload_checkpoint_to_hf(
            repo_id=args.hf_upload_repo,
            checkpoint_dir=Path(args.checkpoint_dir),
            step=loop_end - 1,
            tokens_consumed=tokens_consumed,
            config_file=getattr(args, "_config_file", None),
        )

    if wb is not None:
        wb.finish()
    sigterm.restore()
    cleanup_distributed()


def parse_routing_spec(spec: str, num_layers: int) -> tuple[list[int], bool]:
    """Parse a ``--reset_routing_layers`` spec: comma-separated layer indices,
    inclusive ranges ``a-b``, and ``final`` (the final readout). E.g.
    ``"24-27,final"`` -> ([24, 25, 26, 27], True)."""
    layers: set[int] = set()
    final = False
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if tok == "final":
            final = True
            continue
        try:
            if "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo > hi:
                    raise ValueError
                layers.update(range(lo, hi + 1))
            else:
                layers.add(int(tok))
        except ValueError:
            raise ValueError(f"--reset_routing_layers: bad token {tok!r} in {spec!r}") from None
    bad = sorted(i for i in layers if not 0 <= i < num_layers)
    if bad:
        raise ValueError(f"--reset_routing_layers: layers out of range 0..{num_layers - 1}: {bad}")
    if not layers and not final:
        raise ValueError(f"--reset_routing_layers: empty spec {spec!r}")
    return sorted(layers), final


def _loop_end_step(total_steps: int, stop_at_step: Optional[int]) -> int:
    """Exclusive end of the step loop. ``--stop_at_step N`` runs steps < N (final
    checkpoint saved as step N-1) while the LR/batch schedule still spans
    ``total_steps`` — unlike ``--total_steps``, which redefines the schedule."""
    if stop_at_step is None:
        return total_steps
    if stop_at_step <= 0:
        raise ValueError(f"--stop_at_step must be > 0, got {stop_at_step}")
    return min(total_steps, stop_at_step)


def _compute_grad_accum_for_step(
    step: int,
    total_steps: int,
    base_grad_accum: int,
    initial_batch_fraction: float,
    ramp_pct: float,
) -> int:
    """
    Compute gradient accumulation steps with batch size ramp.

    Starts at ``base_grad_accum * initial_batch_fraction`` and linearly
    ramps to ``base_grad_accum`` over the first ``ramp_pct`` of training.

    Spec: 512K → 2M tokens over first 5% (initial_batch_fraction=0.25, ramp_pct=0.05).
    """
    if ramp_pct <= 0 or initial_batch_fraction >= 1.0:
        return base_grad_accum

    ramp_steps = int(total_steps * ramp_pct)
    if step >= ramp_steps:
        return base_grad_accum

    # Linear ramp from initial to full
    progress = step / max(ramp_steps, 1)
    fraction = initial_batch_fraction + (1.0 - initial_batch_fraction) * progress
    return max(1, int(base_grad_accum * fraction))


def _token_plan(*, total_steps: int, loop_end: int, start_step: int, tokens_at_start: int, full_accum: int,
                global_micro_tokens: int, initial_fraction: float, ramp_pct: float) -> dict[str, int]:
    """Token counts for the full schedule and the portion this launch plans to run, before any interruption.

    The saved counter determines the starting point. A schedule change can put that counter somewhere other
    than the current schedule's nominal prefix. Only the batch ramp needs a step-by-step count.
    """
    scheduled = total_steps * full_accum
    remaining = max(0, loop_end - start_step) * full_accum
    for step in range(total_steps):
        actual = _compute_grad_accum_for_step(step, total_steps, full_accum, initial_fraction, ramp_pct)
        if actual == full_accum:
            break  # accumulation stays at the full batch once reached
        scheduled -= full_accum - actual
        if start_step <= step < loop_end:
            remaining -= full_accum - actual
    planned = remaining * global_micro_tokens
    return {
        "scheduled_tokens": scheduled * global_micro_tokens,
        "tokens_at_start": tokens_at_start,
        "planned_run_tokens": planned,
        "planned_end_tokens": tokens_at_start + planned,
    }


class _NoOpOptimizer:
    """Dummy optimizer that does nothing. Used when --adamw_only is set."""

    param_groups: list[dict[str, Any]] = []
    defaults: dict[str, Any] = {"lr": 0.0}

    def step(self, closure: Any = None) -> None:
        pass

    def zero_grad(self, set_to_none: bool = False) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass


def sharded_checkpoint_manager(args: argparse.Namespace, fsdp_mesh: Any, rank: int, checkpoint_dir: str | Path,
                               keep_last_n: int) -> ShardedCheckpointManager:
    """The FSDP2 checkpoint manager for ``checkpoint_dir`` in the run's layout: world-wide by default, over each
    replica's shard group with ``--fsdp2_node_local_checkpoints``, and over replica 0's shard group with replica 0 the
    only writer with ``--fsdp2_replica0_checkpoints`` (both layouts need an HSDP, 2-D mesh). The run's checkpoints and
    its anchors are built here alike."""
    hsdp = fsdp_mesh is not None and fsdp_mesh.ndim == 2
    node_local = getattr(args, "fsdp2_node_local_checkpoints", False) and hsdp
    replica0 = getattr(args, "fsdp2_replica0_checkpoints", False) and hsdp
    return ShardedCheckpointManager(
        checkpoint_dir=checkpoint_dir,
        rank=rank,
        keep_last_n=keep_last_n,
        group=fsdp_mesh["shard"].get_group() if node_local or replica0 else None,
        writer=fsdp_mesh["replicate"].get_local_rank() == 0 if replica0 else True,
    )


def finish_step_grads(model: torch.nn.Module, raw_model: torch.nn.Module, tp_group: Any, gradient_clip: float,
                      use_fsdp2: bool, norm_fp32: bool = False) -> Any:
    """Finish the step's gradients after the last backward and return their total norm (:func:`step_grad_norm`).

    Under TP (``tp_group`` set) every TP peer first sums the grads of the replicated params that see sharded heads
    (the QK norms: each peer's grad holds only its local heads' share). The sum runs with or without data
    parallelism: DDP averages over the data-parallel group only, never over the TP group. Collective under TP and
    FSDP2."""
    if tp_group is not None:
        from kotodama.training.tensor_parallel import sync_tp_replicated_grads
        sync_tp_replicated_grads(raw_model, tp_group)
    return step_grad_norm(model, gradient_clip, tp_group=tp_group, sharded=use_fsdp2, norm_fp32=norm_fp32)


def step_grad_norm(model: torch.nn.Module, gradient_clip: float, tp_group: Any = None,
                   sharded: bool = False, norm_fp32: bool = False) -> Any:
    """The step's total gradient norm, taken before any clipping. ``gradient_clip > 0`` also clips the gradients to it.
    ``gradient_clip == 0`` measures only and leaves every gradient as it is, a non-finite one included. Under
    ``tp_group`` the norm is always the TP-aware one (without clipping its bound is infinite, which never scales);
    ``sharded`` (FSDP2) takes the norm over the sharded gradients (a DTensor result). ``norm_fp32`` (unsharded, no
    TP) takes each gradient's norm in fp32 instead of the gradients' bf16, then clips with that norm."""
    if norm_fp32 and tp_group is None and not sharded:
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads:
            return torch.tensor(0.0)
        total = torch.stack(torch._foreach_norm(grads, 2.0, dtype=torch.float32)).square().sum().sqrt()
        if gradient_clip > 0:
            torch.nn.utils.clip_grads_with_norm_(model.parameters(), gradient_clip, total)
        return total
    if tp_group is not None:
        from kotodama.training.tensor_parallel import tp_clip_grad_norm
        return tp_clip_grad_norm(model, gradient_clip if gradient_clip > 0 else math.inf, tp_group)
    if gradient_clip > 0:
        return torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    if sharded:
        return torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
    return _compute_grad_norm(model.parameters())


def _compute_grad_norm(params: Any) -> torch.Tensor:
    """Compute total gradient norm on GPU (single sync when .item() is called)."""
    norms = [p.grad.data.float().norm() for p in params if p.grad is not None]
    if not norms:
        return torch.tensor(0.0)
    return torch.stack(norms).square().sum().sqrt()


def param_checksum_spread(model: torch.nn.Module) -> float:
    """max - min over replicas of a float64 weight checksum. Replicas must be bitwise identical, so anything but
    0.0 is a silent rank desync (e.g. an in-place weight perturbation that does not restore exactly). DDP: every
    rank is a replica. FSDP2: each rank checksums its own shards and compares them with its HSDP replicas (a plain
    1-D shard has no replicas: 0.0). 0.0 when not distributed. Collective: every rank must call it."""
    params = list(model.parameters())
    if not params or not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() < 2:
        return 0.0
    group = None
    if is_dtensor(params[0]):
        group = replicate_group(params[0])
        total = torch.zeros((), dtype=torch.float64, device=params[0].to_local().device)
        for p in params:
            total = total + p.to_local().detach().double().sum()
        if group is None:
            return 0.0
        dev = total.device
    else:
        total = torch.zeros((), dtype=torch.float64)
        for p in params:
            total = total + p.detach().double().sum().cpu()
        dev = params[0].device
    hi = total.to(dev).clone()
    lo = total.to(dev).clone()
    dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
    dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
    spread = hi - lo
    if group is not None:  # one answer on every rank: the worst replica set
        dist.all_reduce(spread, op=dist.ReduceOp.MAX)
    return spread.item()


def _full_f32(p: torch.Tensor) -> torch.Tensor:
    """A parameter's full value in fp32 (a collective for a sharded DTensor)."""
    return (p.full_tensor() if is_dtensor(p) else p).detach().float()


class EnergyTelemetry:
    """Energy-routing parameters as telemetry: sigma and U.

    sigma starts at exactly 0 and is the gate of the whole mechanism, so its trajectory is logged from step 0:
    ``energy/sigma_abs_mean`` / ``_max`` over every trainable site, ``energy/sigma_step_abs_mean`` (mean |change| per
    step since the last log), ``energy/sigma_update_ratio`` (that step over the mean |sigma|; 0 while sigma is 0),
    ``energy/u_drift`` from the launch and ``energy/u_drift_traj`` from the first known initialization.
    Both divide the distance by the reference norm (or one if it is zero). A full resume keeps the original
    projection across data forks and cooldowns. A weight-only start defines a new reference. A full checkpoint
    without that reference leaves trajectory drift absent. The per-site keys are ``energy/sigma_abs/layer_{i}/{attn,mlp}``
    (+ ``energy/sigma_abs/final``). One host sync per call. Reads full values, so on a sharded model every rank calls it
    (a collective), as with ``_norm_gain_metrics``."""

    _ORIGIN = "energy_u_origin"

    def __init__(self, model: torch.nn.Module, *, checkpoint: dict[str, Any] | None = None) -> None:
        self.sites = [(n, p) for n, p in model.named_parameters() if n.endswith("res_energy_sigma") and p.requires_grad]
        self.keys: list[str] = []
        for n, _p in self.sites:
            m = _LAYER_RE.search(n)
            kind = "attn" if ".attn_res_energy" in n else "mlp"
            self.keys.append(f"energy/sigma_abs/layer_{m.group(1)}/{kind}" if m else "energy/sigma_abs/final")
        self.prev = torch.cat([_full_f32(p).flatten() for _n, p in self.sites]).clone()
        U = _full_f32(model.attn_res_energy_U)
        self.u0 = U.clone()
        self.u0_norm = float(U.norm()) or 1.0
        self._origin_host = self._initial_projection(checkpoint)
        self._origin: torch.Tensor | None = None
        self._origin_norm = 1.0
        if self._origin_host is not None:
            self._origin = self.u0 if checkpoint is None else self._origin_host.to(U.device)
            self._origin_norm = float(self._origin.norm()) or 1.0
        elif not dist.is_initialized() or dist.get_rank() == 0:
            logger.warning("Full checkpoint lacks the initial energy projection. Omitting energy/u_drift_traj.")

    def _initial_projection(self, checkpoint: dict[str, Any] | None) -> torch.Tensor | None:
        """Agree on a detached CPU snapshot once at startup, before the first distributed update."""
        saved = self.u0 if checkpoint is None else checkpoint.get(self._ORIGIN)
        host = None
        if checkpoint is not None and self._ORIGIN not in checkpoint:
            status = "missing"
        elif (not isinstance(saved, torch.Tensor) or is_dtensor(saved) or saved.layout != torch.strided
              or saved.is_meta or saved.dtype != torch.float32 or saved.shape != self.u0.shape):
            status = "invalid"
        else:
            host = saved.detach().to("cpu", copy=True).contiguous()
            status = hashlib.sha256(host.numpy().tobytes()).hexdigest() if torch.isfinite(host).all() else "invalid"
        # Every rank participates even on a local metadata error. Only a short digest is exchanged.
        if len(set(_reports(status))) != 1 or status == "invalid":
            raise ValueError("Invalid or inconsistent initial energy projection across ranks")
        return host

    def checkpoint_fields(self) -> dict[str, torch.Tensor]:
        """Only full saves carry the original unsharded projection."""
        return {} if self._origin_host is None else {self._ORIGIN: self._origin_host.clone()}

    @torch.no_grad()
    def __call__(self, model: torch.nn.Module, steps_since: int) -> dict[str, float]:
        full = [_full_f32(p) for _n, p in self.sites]
        cur = torch.cat([f.flatten() for f in full])
        per_site = torch.stack([f.abs().mean() for f in full])
        step_abs = (cur - self.prev).abs().mean() / steps_since
        abs_mean = cur.abs().mean()
        projection = _full_f32(model.attn_res_energy_U)
        u_drift = (projection - self.u0).norm() / self.u0_norm
        readings = [abs_mean, cur.abs().max(), step_abs, u_drift]
        if self._origin is not None:
            readings.append(u_drift if self._origin is self.u0 else
                            (projection - self._origin).norm() / self._origin_norm)
        vals = torch.stack(readings).tolist()
        self.prev = cur.clone()
        out = {"energy/sigma_abs_mean": vals[0], "energy/sigma_abs_max": vals[1],
               "energy/sigma_step_abs_mean": vals[2],
               "energy/sigma_update_ratio": vals[2] / vals[0] if vals[0] > 0 else 0.0,
               "energy/u_drift": vals[3]}
        if self._origin is not None:
            out["energy/u_drift_traj"] = vals[4]
        out.update(zip(self.keys, per_site.tolist()))
        return out


def _norm_gain_metrics(model: torch.nn.Module) -> dict[str, float]:
    """Mean/std of every RMSNorm/QK-norm gain, as telemetry layer families:
    ``norm_gain/layer_{i}/{kind}`` (mean) and ``norm_gain_std/layer_{i}/{kind}``.
    Non-layer norms land under ``norm_gain/{kind}``. One host sync; collective on a sharded model
    (every rank calls it, rank 0 logs)."""
    wheres: list[str] = []
    gains: list[torch.Tensor] = []
    for name, p in model.named_parameters():
        if p.ndim != 1 or not name.endswith("norm.weight"):
            continue
        kind = name.split(".")[-2]
        m = _LAYER_RE.search(name)
        wheres.append(f"layer_{m.group(1)}/{kind}" if m else ("final_norm" if kind == "norm" else kind))
        gains.append(p)
    out: dict[str, float] = {}
    for where, (s, ss, n) in zip(wheres, tensor_stats(gains)):
        mean = s / n
        out[f"norm_gain/{where}"] = mean
        out[f"norm_gain_std/{where}"] = math.sqrt(max(ss - s * mean, 0.0) / (n - 1)) if n > 1 else 0.0
    return out


def _layer_health_metrics(model: torch.nn.Module) -> dict[str, float]:
    """Per-layer weight scale, gradient norms and AttnRes router health; one host sync (collective on a sharded
    model: every rank calls it, rank 0 logs).

    Call after backward (and clipping) and before ``zero_grad`` — it reads ``.grad``.

    - ``weight_rms/layer_{i}/{q,k,v,o,gate,up,down}_proj`` (+ ``weight_rms/embed``): the
      Muon weight-decay equilibrium read (without live WD, weights grow and act as an
      implicit LR anneal).
    - ``grad/layer_{i}/{attn,mlp}``: grad norm of the sublayer's projection matrices
      (post-clip; the routing queries are counted under ``router/``, not here).
    - ``router/layer_{i}/{attn,mlp}/{query_norm,grad_norm}`` and ``router/final/…``:
      the AttnRes routing queries. ``grad_norm == 0`` exactly is the dead-router signature;
      ``router/dead_sites`` counts them (queries with no ``.grad`` — frozen or
      structurally unused, like layer 0's pre-attn — are not sites); ``router/dead_sites/{attn,mlp,final}``
      split them by site kind (a frozen pre-MLP routing, e.g., shows as ``…/mlp`` alone).
    """
    # (key, how, tensor index); how: "norm" = sqrt(sum sq), "rms" = sqrt(mean sq), "sq" = summed into a grad key.
    reads: list[tuple[str, str, int]] = []
    tensors: list[torch.Tensor] = []
    router_grad_keys: dict[str, None] = {}  # ordered set: one key per routing site

    def _read(key: str, how: str, t: torch.Tensor) -> None:
        reads.append((key, how, len(tensors)))
        tensors.append(t)

    for name, p in model.named_parameters():
        m = _LAYER_RE.search(name)
        rq = _ROUTER_RE.search(name)
        if rq:
            where = f"layer_{m.group(1)}/{rq.group(1)}" if m and rq.group(1) != "final" else "final"
            # A unit-norm query's magnitude is its temperature (|q| of the direction is not a routing quantity).
            if rq.group(2) != ".original":
                _read(f"router/{where}/query_norm", "norm", p)
            if p.grad is not None:
                # A site's grad norm covers all of its parts (a unit-norm query: direction and temperature).
                _read(f"router/{where}/grad_norm", "sq", p.grad)
                router_grad_keys[f"router/{where}/grad_norm"] = None
            continue
        if p.ndim != 2:
            continue
        if m and is_layer_projection(name, p):
            leaf = name.removesuffix(".weight").rsplit(".", 1)[-1]
            _read(f"weight_rms/layer_{m.group(1)}/{leaf}", "rms", p)
            if p.grad is not None:
                _read(f"grad/layer_{m.group(1)}/{'attn' if '.attn.' in name else 'mlp'}", "sq", p.grad)
        elif name.endswith("embed_tokens.weight"):
            _read("weight_rms/embed", "rms", p)
    stats = tensor_stats(tensors)
    out: dict[str, float] = {}
    grad_sq: dict[str, float] = {}
    for key, how, i in reads:
        _s, ss, n = stats[i]
        if how == "sq":
            grad_sq[key] = grad_sq.get(key, 0.0) + ss
        else:
            out[key] = math.sqrt(ss / n if how == "rms" else ss)
    for key, ss in grad_sq.items():
        out[key] = math.sqrt(ss)
    if router_grad_keys:
        out["router/dead_sites"] = float(sum(out[k] == 0.0 for k in router_grad_keys))
        for kind in ("attn", "mlp", "final"):  # pre-attn / pre-MLP / final readout
            keys = [k for k in router_grad_keys
                    if (k == "router/final/grad_norm" if kind == "final" else k.endswith(f"/{kind}/grad_norm"))]
            out[f"router/dead_sites/{kind}"] = float(sum(out[k] == 0.0 for k in keys))
    return out


def _per_layer_grad_norms(model: torch.nn.Module) -> dict[str, float]:
    """Gradient norms per transformer layer (attn vs MLP split), every 4th layer and the last; collective on a
    sharded model."""
    metrics: dict[str, float] = {}

    if not hasattr(model, "layers"):
        return metrics

    picks: list[tuple[int, str]] = []
    grads: list[torch.Tensor] = []
    for i, layer in enumerate(model.layers):
        if i % 4 != 0 and i != len(model.layers) - 1:
            continue
        for name, param in layer.named_parameters():
            if param.grad is None:
                continue
            if "attn" in name:
                picks.append((i, "attn"))
            elif "ffn" in name:
                picks.append((i, "mlp"))
            else:
                continue
            grads.append(param.grad)
    sq: dict[tuple[int, str], float] = {}
    for key, (_s, ss, _n) in zip(picks, tensor_stats(grads)):
        sq[key] = sq.get(key, 0.0) + ss
    for i in sorted({i for i, _ in picks}):
        attn_total = math.sqrt(sq.get((i, "attn"), 0.0))
        mlp_total = math.sqrt(sq.get((i, "mlp"), 0.0))
        metrics[f"grad/layer_{i}/attn"] = attn_total
        metrics[f"grad/layer_{i}/mlp"] = mlp_total
        if mlp_total > 1e-10:
            metrics[f"grad/layer_{i}/attn_mlp_ratio"] = attn_total / (mlp_total + 1e-10)

    return metrics


# =============================================================================
# CLI
# =============================================================================


from kotodama.yaml_config import ConfigError  # noqa: E402,F401  (re-exported for config callers)
from kotodama.yaml_config import load_yaml_config as _load_yaml_config  # noqa: E402


def post_step_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    """The modules with between-step state (an external FFN's balance bias, an external attention's codebook), each
    once: the trainer calls ``after_optimizer_step(step)`` on them after every optimizer step. A module that keeps
    that state per rank all-reduces it there itself."""
    seen: set[int] = set()
    out = []
    for mod in model.modules():
        if callable(getattr(mod, "after_optimizer_step", None)) and id(mod) not in seen:
            seen.add(id(mod))
            out.append(mod)
    return out


def parse_layer_range(spec: Optional[str]) -> Optional[set[int]]:
    """``"0-6,20"`` -> {0..6, 20}; empty/None -> None (all layers)."""
    if not spec:
        return None
    out: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            if b < a:
                raise ValueError(f"bad layer range {part!r}")
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return out


def ffn_policy(args: argparse.Namespace, model: torch.nn.Module) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return effective positions to keep in bf16 and watch. CLI indices count each FFN once in first-use order."""
    def indices(flag: str) -> set[int]:
        value = getattr(args, flag, "")
        if value is None or value == "":
            return set()
        try:
            result = parse_layer_range(str(value))
        except ValueError as exc:
            raise ValueError(f"--{flag} expects comma-separated unique FFN indices or ranges") from exc
        if not result:
            raise ValueError(f"--{flag} has no unique FFN indices")
        return result

    keep = indices("mxfp8_bf16_ffns")
    watch = indices("geo_watch_ffns")
    if not keep and not watch:
        return (), ()
    if keep and not (getattr(args, "fp8", False) and getattr(args, "fp8_recipe", "") == "mxfp8"):
        raise ValueError("--mxfp8_bf16_ffns requires --fp8 --fp8_recipe mxfp8")
    if watch and not getattr(args, "geo_monitor", False):
        raise ValueError("--geo_watch_ffns requires --geo_monitor")
    order: dict[int, int] = {}
    physical = [order.setdefault(id(layer.ffn), len(order)) for layer in model.layers]
    if max(keep | watch) >= len(order):
        raise ValueError(f"unique FFN indices must be in 0..{len(order) - 1}")
    if getattr(args, "geo_monitor", False):
        watch.update(keep)
    return (tuple(i for i, j in enumerate(physical) if j in keep),
            tuple(i for i, j in enumerate(physical) if j in watch))


def _attn_lr_scaled(args: argparse.Namespace) -> bool:
    """True iff the run scales the attention projections' LR for a window (needs their own Muon group)."""
    return (getattr(args, "attn_lr_scale", 1.0) != 1.0 and getattr(args, "attn_lr_scale_steps", 0) > 0)


def training_data_seed(args: argparse.Namespace) -> int:
    """The training-data order seed: ``--data_seed`` if given, else ``--seed`` (tied by default)."""
    ds = getattr(args, "data_seed", None)
    return int(args.seed if ds is None else ds)


def _routing_eps_choice(args: argparse.Namespace | None = None) -> bool:
    choice = getattr(args, "attnres_eps_fp64_compat", None)
    return os.environ.get("KOTODAMA_ATTNRES_EPS_FP64_COMPAT") == "1" if choice is None else bool(choice)


def apply_attnres_eps_compat(args: argparse.Namespace) -> bool:
    """``--attnres_eps_fp64_compat``: the AttnRes forward kernels add the runtime eps, which inductor types as fp64
    inside a compiled graph (rms / logits / softmax in fp64), instead of the constexpr one (fp32 under any launcher).
    KOTODAMA_ATTNRES_EPS_FP64_COMPAT=1 supplies the default when neither the config nor the command line
    states a choice. Returns whether compat is on."""
    from kotodama.model.flash_attn_res.ops import phase_1 as p1ops
    from kotodama.model.flash_attn_res.ops import phase_2 as p2ops

    p1ops.EPS_FP64_COMPAT = p2ops.EPS_FP64_COMPAT = _routing_eps_choice(args)
    return p1ops.EPS_FP64_COMPAT


def apply_attnres_stack_grad_chain(args: argparse.Namespace) -> bool:
    """``--attnres_stack_grad_chain``: the sublayer routes sharing a committed AttnRes stack pass its gradient along
    a chain (each route's backward adds its contribution in-kernel) instead of each returning a full stack gradient
    that autograd sums. Same math; the sum's order and rounding differ, so a lineage keeps the choice it started
    with. Also enabled by KOTODAMA_ATTNRES_STACK_GRAD_CHAIN=1. Returns whether the chain is on."""
    from kotodama.model import llama

    if getattr(args, "attnres_stack_grad_chain", False):
        llama._STACK_GRAD_CHAIN = True
    return bool(llama._STACK_GRAD_CHAIN)


def _micro_summary(rec: dict[str, Any]) -> dict[str, float]:
    """grad_stats.summarize, never raising (telemetry must not stop a run)."""
    from kotodama.training.grad_stats import summarize

    try:
        return summarize(rec)
    except (ValueError, ZeroDivisionError, KeyError) as e:
        logger.debug("micro grad summary skipped: %s", e)
        return {}


def validate_fsdp2_args(args: argparse.Namespace) -> None:
    """Refuse flag combinations --fsdp2 does not support (each would deadlock, double-shard, or read sharded
    parameters as whole tensors)."""
    if not getattr(args, "fsdp2", False):
        if getattr(args, "fsdp2_replicas", 1) != 1:
            raise ValueError("--fsdp2_replicas needs --fsdp2")
        if getattr(args, "fsdp2_node_local_checkpoints", False):
            raise ValueError("--fsdp2_node_local_checkpoints needs --fsdp2")
        if getattr(args, "fsdp2_replica0_checkpoints", False):
            raise ValueError("--fsdp2_replica0_checkpoints needs --fsdp2")
        return
    unsupported = {
        "--tp_size > 1": getattr(args, "tp_size", 1) > 1,
        "--fp8 other than --fp8_recipe mxfp8": getattr(args, "fp8", False) and getattr(
            args, "fp8_recipe", "tensorwise") != "mxfp8",
        "--micro_grad_stats (a DDP comm hook)": getattr(args, "micro_grad_stats", False),
        "--spike_capture_factor (needs --micro_grad_stats)": bool(getattr(args, "spike_capture_factor", 0.0)),
    }
    bad = [name for name, on in unsupported.items() if on]
    if bad:
        raise ValueError("--fsdp2 does not support: " + "; ".join(bad))
    if getattr(args, "fsdp2_replicas", 1) < 1:
        raise ValueError("--fsdp2_replicas must be >= 1")
    if getattr(args, "fsdp2_node_local_checkpoints", False) and getattr(args, "fsdp2_replica0_checkpoints", False):
        raise ValueError("--fsdp2_node_local_checkpoints and --fsdp2_replica0_checkpoints are two different layouts; "
                         "pick one")
    scope = getattr(args, "fsdp2_compile_scope", "unit")
    if scope != "unit" and not getattr(args, "attn_res", True):
        raise ValueError(f"--fsdp2_compile_scope {scope} compiles AttnRes regions; it needs --attn_res")
    if scope == "layer" and getattr(args, "fsdp2_layers_per_group", 0) < 1:
        raise ValueError("--fsdp2_compile_scope layer gathers a layer's attn and ffn together; it needs "
                         "--fsdp2_layers_per_group >= 1")


def ddp_options(args: argparse.Namespace, find_unused: bool) -> dict[str, Any]:
    """DistributedDataParallel keyword options from the run flags.

    ``broadcast_buffers`` is off under ``--ddp_no_broadcast_buffers``: the model's buffers (RoPE tables, AttnRes
    masks) are constants built identically on every rank, so the per-forward rank-0 broadcast is redundant.
    ``bucket_cap_mb`` is set only when ``--ddp_bucket_cap_mb`` is given (else DDP's own default)."""
    opts: dict[str, Any] = dict(
        gradient_as_bucket_view=True,
        find_unused_parameters=find_unused,
        broadcast_buffers=not getattr(args, "ddp_no_broadcast_buffers", False),
    )
    if getattr(args, "ddp_bucket_cap_mb", None):
        opts["bucket_cap_mb"] = float(args.ddp_bucket_cap_mb)
    return opts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="kotodama distributed training")

    # Config file (YAML defaults, CLI overrides)
    p.add_argument(
        "--config", type=str, default=None,
        help="YAML config file. CLI flags override config values.",
    )

    # Model
    p.add_argument(
        "--model_size",
        type=str,
        default="proxy",
        choices=list(MODEL_CONFIGS.keys()),
        help="Model size preset",
    )
    p.add_argument("--z_loss_weight", type=float, default=1e-5)
    p.add_argument(
        "--activation_checkpointing",
        action="store_true",
        help="Enable activation checkpointing (saves memory, required for full 3B)",
    )
    p.add_argument(
        "--no_activation_checkpointing", dest="activation_checkpointing",
        action="store_false",
        help="Disable activation checkpointing even when the YAML enables it "
             "(needed for --ac_budget arms)",
    )

    # Block Attention Residuals (Moonshot, 2026)
    p.add_argument(
        "--attn_res",
        action="store_true",
        help="Enable Block Attention Residuals (learned depth-wise routing)",
    )
    p.add_argument(
        "--no_attn_res", dest="attn_res", action="store_false",
        help="Turn off AttnRes set by a config: a plain residual stack of the same shape (controls).",
    )
    p.add_argument(
        "--attn_res_n_blocks",
        type=int,
        default=7,
        help="Number of AttnRes blocks (default 7 for 28 layers = blocks of 4)",
    )
    p.add_argument(
        "--attn_res_boundaries",
        type=str,
        default=None,
        help="Explicit block boundary layers as comma-separated ints (e.g. '0,3,7,12,21,25'). Overrides --attn_res_n_blocks.",
    )
    p.add_argument(
        "--attn_res_freeze_unused", action="store_true", default=True,
        help="Freeze the first boundary layer's never-used pre-attn routing params "
             "so DDP can run with find_unused_parameters=False (default: on)",
    )
    p.add_argument(
        "--attn_res_energy_steps", type=int, default=0,
        help="Energy routing (kotodama.model.energy_route): mirror-descent steps per AttnRes site on a learned energy "
             "over the mixture of sources. 0 = the one-softmax router",
    )
    p.add_argument(
        "--attn_res_energy_rank", type=int, default=32,
        help="Energy routing: width of the shared source projection U",
    )
    p.add_argument(
        "--attn_res_energy_damped", action="store_true", default=False,
        help="Energy routing: take each mirror-descent step with the per-token size 1 / max(L, 1) "
             "(kotodama.model.energy_route), which keeps the energy decreasing when a sigma is negative. Off: the "
             "unit step. The checkpoint records the choice, and loaders enable it from the weights",
    )
    p.add_argument(
        "--attn_res_energy_impl", choices=["torch", "fused", "fused_block"], default="torch",
        help="How energy routing's committed/partial route runs: torch (kotodama.model.energy_route) or fused "
             "(Triton kernels, kotodama.model.energy_fused: same op, fp32 accumulation, saves only small per-token "
             "state; falls back to torch outside its shape support). fused_block: fused, with every site's terms "
             "against the committed sources computed once per AttnRes block in training forwards (one GEMM per "
             "block; holds those terms, fp32, from the forward to the backward) outside a whole-model compile.",
    )
    p.add_argument(
        "--no_attn_res_freeze_unused", dest="attn_res_freeze_unused", action="store_false",
        help="Disable routing-param freeze — required when resuming a checkpoint whose "
             "optimizer state was saved without it (AdamW param-count mismatch otherwise)",
    )

    # Training scale
    p.add_argument("--total_tokens", type=int, default=6_000_000_000)
    p.add_argument(
        "--total_steps",
        type=int,
        default=None,
        help="Override total_tokens with explicit step count",
    )
    p.add_argument(
        "--stop_at_step",
        type=int,
        default=None,
        help="Exit (final checkpoint) after step N-1 WITHOUT changing the LR/batch "
             "schedule (--total_steps redefines it) — short arms of a long recipe",
    )
    p.add_argument("--sequence_length", type=int, default=2048)
    p.add_argument("--micro_batch_size", type=int, default=8)
    p.add_argument(
        "--global_batch_tokens",
        type=int,
        default=2_097_152,
        help="Global batch size in tokens (default 2M)",
    )
    p.add_argument("--gradient_clip", type=float, default=1.0)

    # Batch size ramp (e.g. 512K → 2M over the first 5%)
    p.add_argument(
        "--batch_ramp_initial",
        type=float,
        default=1.0,
        help="Initial batch size as fraction of full (0.25 = 1/4, 1.0 = no ramp)",
    )
    p.add_argument(
        "--batch_ramp_pct",
        type=float,
        default=0.0,
        help="Fraction of training to ramp over (0.05 = first 5%%, 0.0 = no ramp)",
    )

    # Optimizer mode
    p.add_argument(
        "--adamw_only",
        action="store_true",
        help="Use pure AdamW (no Muon) — for baseline comparison",
    )

    # Muon optimizer
    p.add_argument("--muon_lr", type=float, default=0.03)
    p.add_argument("--muon_momentum", type=float, default=0.95)
    p.add_argument("--muon_weight_decay", type=float, default=0.01)
    p.add_argument("--muon_ns_iterations", type=int, default=5)
    p.add_argument(
        "--muon_ns_coefficients", type=str, default=None,
        choices=["original", "gram_ns", "polar_express"],
        help="NS coefficient preset. 'original': fixed MoonshotAI coefficients. "
             "'gram_ns': per-iteration optimized (Dao-AILab Gram-Newton-Schulz). "
             "'polar_express': conservative per-iteration (Dao-AILab). "
             "Default: original.",
    )
    p.add_argument(
        "--muon_distributed", action="store_true",
        help="Partition Newton-Schulz across DDP ranks and broadcast results "
             "(exact same math, ~1/world_size the NS compute). No effect on "
             "single GPU or with TP.",
    )

    # AdamW optimizer
    p.add_argument("--adamw_lr", type=float, default=6e-4)
    p.add_argument("--adamw_beta1", type=float, default=0.9)
    p.add_argument("--adamw_beta2", type=float, default=0.95)
    p.add_argument("--adamw_weight_decay", type=float, default=0.1)
    p.add_argument(
        "--norm_gain_every", type=int, default=0,
        help="Log RMSNorm/QK-norm gain mean/std per layer to the scheduler telemetry every N "
             "steps (checked on log steps; 0 = off).",
    )
    p.add_argument(
        "--rope_fp32", action="store_true",
        help="Rotate RoPE in fp32 with fp32-typed tables; their values are bf16-rounded by the bf16 cast unless "
             "--rope_table_exact.",
    )
    p.add_argument(
        "--clip_norm_fp32", action="store_true",
        help="Take the gradient norm (logged and used by the clip) in fp32 rather than in the gradients' bf16. "
             "Unsharded runs without TP.",
    )
    p.add_argument(
        "--rope_table_exact", action="store_true",
        help="With --rope_fp32: RoPE tables computed in fp64 and kept exact in fp32 through the bf16 cast.",
    )
    p.add_argument(
        "--muon_fp32_master", action="store_true",
        help="Muon keeps fp32 master weights + fp32 momentum (weight decay and updates "
             "applied in fp32). Without it, bf16 Muon weight decay is a no-op. Cannot "
             "resume a checkpoint made without it losslessly (masters rebuilt from params).",
    )
    p.add_argument(
        "--adamw_no_decay_norms", action="store_true",
        help="Exclude RMSNorm/QK-norm gains from AdamW weight decay (second "
             "param group, wd=0). Cannot resume a checkpoint made without it.",
    )

    # Schedule
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--decay_start_pct", type=float, default=0.90)
    p.add_argument("--decay_type", type=str, default="sqrt")

    # Data
    p.add_argument("--tokenizer", type=str, default=None,
                   help="Hugging Face tokenizer ID or tokenizer.json file used for the data. Sets the model's "
                        "vocabulary size and is recorded in its checkpoints.")
    p.add_argument("--allow_spliced_rows", action="store_true", default=argparse.SUPPRESS,
                   help="Throughput benchmarks only. Permit a row to cross a recorded shuffle boundary. "
                        "The resulting context can join unrelated documents. CLI only.")
    p.add_argument("--allow_unpinned_streams", action="store_true",
                   help="Allow a local tokenizer with legacy streams that have no file digest. Verify those inputs "
                        "independently before use. An explicit tokenizer mismatch always fails.")
    p.add_argument("--substitute_source", type=str, default=None,
                   help="NAME=PATH reads a named source from another token stream while preserving batch order.")
    p.add_argument("--data_path", type=str, default="")
    p.add_argument("--fork_data_at_step", type=int, default=None, metavar="S",
                   help="At full checkpoint step S (zero-based), start the requested file streams at their beginning. "
                        "Keep training progress, optimizer and RNG. Further restarts continue the new cursor. "
                        "The recorded number of data-parallel ranks (dp_size) must stay the same.")
    p.add_argument("--resume_mix_policy", choices=("require_same", "restart"), default="require_same",
                   help="On full resume, require the recorded mix fraction and window. With restart, a changed or "
                        "unrecorded policy starts at the fork with fresh counters and both file cursors retained. "
                        "A matching policy always continues its counters. Neither option remaps a recorded cursor "
                        "to a different data-parallel size (dp_size).")
    p.add_argument("--mix_data_path", type=str, default=None,
                   help="Secondary token bin interleaved into --data_path "
                        "(e.g. the dyadic bin of configs/ladder-a4.yaml).")
    p.add_argument("--mix_fraction", type=float, default=0.0,
                   help="Exact token fraction of --mix_data_path (token-debt interleave).")
    p.add_argument("--mix_window", type=str, default=None,
                   help="Confine the mix to global tokens START:END (e.g. '0:2.5B', '2.5B:5B'); the "
                        "fraction applies inside the window, the primary runs alone outside it.")
    p.add_argument(
        "--random_data",
        action="store_true",
        help="Use random tokens (for testing)",
    )
    p.add_argument(
        "--manual_gc_interval", type=int, default=50,
        help="N > 0 (default 50): turn the automatic garbage collector off and run a full collection on every rank "
             "at the same step boundary every N steps, so one rank's collection never stalls the others' "
             "collectives mid-step (gc/gen2_* in the telemetry show the passes). After the first step every object "
             "alive is frozen (gc.freeze), so those collections scan only objects made since. 0: the automatic "
             "collector.",
    )
    p.add_argument(
        "--balance_windows", action="store_true",
        help="With --doc_masking and several data-parallel ranks: every optimizer step, the ranks pool the step's "
             "windows (all ranks, all micro-steps) and deal them out again so cost-alike windows share a micro-step "
             "and each micro-step's attention cost (sum of squared document lengths) is level across ranks; every "
             "rank keeps micro_batch windows per micro-step and the step trains the same windows "
             "(kotodama.training.balance).",
    )
    p.add_argument(
        "--doc_masking",
        action="store_true",
        help="Enable document-boundary attention masking via EOS detection. "
             "Uses flash_attn_varlen_func to prevent cross-document attention.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init_scheme", type=str, default="standard",
                   choices=list(_INIT_SCHEMES),
                   help="Weight init applied over the standard init (kotodama.model.init_schemes). "
                        "'standard' = unchanged.")
    p.add_argument(
        "--attn_lr_scale", type=float, default=1.0,
        help="Multiply the attention projections' (q/k/v/o) Muon LR by this for the first "
             "--attn_lr_scale_steps steps (e.g. 0.1 or 0 to protect NCA-formed attention through the "
             "handoff while embeddings/MLPs learn the interface). Puts them in their own Muon group.",
    )
    p.add_argument("--attn_lr_scale_steps", type=int, default=0,
                   help="Steps (from 0) during which --attn_lr_scale applies.")
    p.add_argument("--attn_lr_scale_layers", type=str, default="",
                   help="Restrict --attn_lr_scale to these layers' attention, e.g. '0-6' (default: all layers).")
    p.add_argument(
        "--data_seed", type=int, default=None,
        help="Seed for the training-data order (shuffle) only; default = --seed. Lets init and data order vary "
             "independently (init x data-order studies); --seed alone keeps both tied.",
    )

    # Eval (held-out data for overfit detection)
    p.add_argument(
        "--eval_data_path", type=str, default=None,
        help="Path to held-out eval binary (same format as data_path)",
    )
    p.add_argument(
        "--eval_every", type=int, default=0,
        help="Run eval every N steps (0 = disabled)",
    )
    p.add_argument(
        "--eval_batches", type=int, default=20,
        help="Number of micro-batches per eval pass",
    )

    # In-loop evals (kotodama.training.inloop): small suites on the live weights
    p.add_argument(
        "--inloop_evals", type=str, default=None,
        help="Comma list of in-loop eval suites scored on the live weights: riders "
             "(riders-lite), setbind (needs --inloop_setbind_items), induction, "
             "uncheatable (needs --inloop_uncheatable_path), "
             "nca_gates (needs --inloop_nca_gates_dir). Unset/empty = off.",
    )
    p.add_argument(
        "--inloop_schedule", type=str, default="0:0.025,decay:0.005",
        help="In-loop cadence as START:INTERVAL token fractions; START = fraction or "
             "'decay' (LR decay start). Default: every 2.5%%, every 0.5%% in the decay; "
             "first and final steps always.",
    )
    p.add_argument("--inloop_max_batch", type=int, default=64,
                   help="In-loop: prompts per forward")
    p.add_argument("--inloop_max_batch_tokens", type=int, default=8192,
                   help="In-loop: summed prompt tokens per forward (bounds logits memory)")
    p.add_argument("--inloop_riders_items", type=str, default=None,
                   help="Rider items.jsonl (default: generate the standard battery in-process)")
    p.add_argument("--inloop_riders_shots", type=str, default=None,
                   help="Rider shots.json (with --inloop_riders_items)")
    p.add_argument("--inloop_riders_n", type=int, default=200,
                   help="Rider items per register (balanced over the std (n,m) cells)")
    p.add_argument("--inloop_riders_seed", type=int, default=0,
                   help="Seed of the rider item selection")
    p.add_argument("--inloop_riders_relet", action="store_true", default=True,
                   help="Also score 3-shot with re-lettered exemplar shots (default on)")
    p.add_argument("--no_inloop_riders_relet", dest="inloop_riders_relet",
                   action="store_false", help="Skip the 3shot_relet condition")
    p.add_argument("--inloop_riders_top_n", type=int, default=5,
                   help="Full-vocab top-n tokens kept per rider row")
    p.add_argument("--inloop_setbind_items", type=str, default=None,
                   help="Bindprobes items.jsonl for the setbind suite (its static setbind items are scored "
                        "3-shot; the bp-v3.1 battery gives the benchmark's set-binding k1 read)")
    p.add_argument("--inloop_induction_n_seqs", type=int, default=32)
    p.add_argument("--inloop_induction_len", type=int, default=128,
                   help="Random prefix length (sequence = 2x + EOS)")
    p.add_argument("--inloop_uncheatable_path", type=str, default=None,
                   help="Uncheatable data (domain files / parquet dir) for the uncheatable suite")
    p.add_argument("--inloop_uncheatable_docs", type=int, default=8,
                   help="Leading documents scored per Uncheatable domain")
    p.add_argument("--inloop_nca_gates_dir", type=str, default=None,
                   help="NCA eval dir (eval_ledger*.jsonl + meta.json) for the nca_gates suite")
    p.add_argument("--inloop_nca_gates_max_items", type=int, default=256,
                   help="Leading items scored per ledger file")

    # Checkpointing
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument(
        "--stop_file", type=str, default=None,
        help="A path that, once it exists, asks the run to stop like SIGTERM does: at the next step boundary every "
             "rank saves a checkpoint and exits, then rank 0 writes <stop_file>.saved. A scheduler's pre-stop hook "
             "(an on-preempt hook) creates the file and waits for the marker, so the stop save never races a "
             "signal or the launcher's own shutdown timeout (torchrun kills workers 30 s after its SIGTERM). Rank 0 "
             "checks it and the per-step stop agreement carries the request to every rank, so only rank 0's node "
             "needs to see it. Cleared at startup.",
    )
    p.add_argument("--keep_checkpoints", type=int, default=5)
    p.add_argument(
        "--save_schedule", type=str, default=None,
        help="Weights-only saves on a piecewise token cadence, e.g. "
             "'250M:4B,1B:10B,5B:end' -> <checkpoint_dir>/weights/ (never pruned).",
    )
    p.add_argument(
        "--anchor_tokens", type=str, default=None,
        help="Comma list of token counts (e.g. '10B') for protected FULL "
             "checkpoints in <checkpoint_dir>/anchors/ (branch-cooldown fork points).",
    )
    p.add_argument(
        "--async_checkpoint", action="store_true",
        help="Async checkpointing: CPU clone + background SHM write + zstd",
    )
    p.add_argument(
        "--checkpoint_shm_dir", type=str, default="/dev/shm/kotodama-ckpts",
        help="SHM directory for async checkpoint temp storage",
    )
    p.add_argument(
        "--checkpoint_compress", action="store_true", default=True,
        help="Compress checkpoints with zstd (default: True)",
    )
    p.add_argument(
        "--no_checkpoint_compress", dest="checkpoint_compress", action="store_false",
        help="Disable zstd compression for async checkpoints",
    )

    # Data prefetch
    p.add_argument(
        "--prefetch_batches", type=int, default=2,
        help="Background-thread batch prefetch depth (0 = disabled). "
             "Overlaps memmap reads / EOS scans / collation with GPU compute; "
             "checkpoint data-state tracks consumed batches exactly.",
    )

    # Logging
    p.add_argument(
        "--log_every", type=int, default=10,
        help="Steps per logged point. loss (the log line and train/loss) is the step loss averaged over every rank, "
             "i.e. the whole batch; loss_rank0 (train/loss_rank0) is rank 0's share alone, which is what train/loss "
             "meant in runs before the all-rank mean: compare an older run's train/loss to a newer one's "
             "train/loss_rank0.",
    )
    p.add_argument(
        "--peak_tflops_per_gpu", type=float, default=2250.0,
        help="Per-GPU peak TFLOPs for MFU reporting (default: 2250 = B200 dense BF16). "
             "Reported MFU is on the BF16 basis regardless of FP8 use — comparable across runs.",
    )

    # Profiling
    p.add_argument(
        "--profile", action="store_true",
        help="Enable torch.profiler for kernel-level tracing",
    )
    p.add_argument(
        "--profile_start_step", type=int, default=50,
        help="Step to start profiling (skip JIT warmup)",
    )
    p.add_argument(
        "--profile_steps", type=int, default=20,
        help="Number of steps to profile",
    )
    p.add_argument(
        "--profile_dir", type=str, default=None,
        help="Directory for profiler trace output (default: checkpoint_dir/profile)",
    )

    # Geometric monitoring
    p.add_argument(
        "--geo_monitor",
        action="store_true",
        help="Enable geometric health monitoring (rank 0 only)",
    )
    p.add_argument(
        "--no_geo_monitor", dest="geo_monitor", action="store_false",
        help="Turn off --geo_monitor set by a config.",
    )
    p.add_argument(
        "--geo_monitor_sharded",
        action="store_true",
        default=True,
        help="(default on) Split each geometric probe over the DDP ranks instead of rank 0 computing it while the "
             "others wait (same metric definitions: token means and Gram matrices summed over ranks; random-sample "
             "metrics use rank 0's draw).",
    )
    p.add_argument(
        "--no_geo_monitor_sharded",
        dest="geo_monitor_sharded",
        action="store_false",
        help="Compute the geometric probes on rank 0 only (the pre-sharding behaviour).",
    )
    p.add_argument(
        "--geo_sharpness_split", choices=SHARPNESS_SPLITS, default="none",
        help="With --geo_monitor, split the directional sharpness probe into layer projection matrices or the "
             "final AttnRes query and the remaining parameters. Both keep the full gradient normalization. "
             "Logs both differences, their interaction and the final query's squared gradient share. "
             "Costs four extra probe forwards when both parts have gradients.",
    )
    p.add_argument("--geo_monitor_schedule", type=str, default=None,
                   help="Decaying cadence as 'step:interval,...' e.g. "
                        "'0:25,2000:50,10000:200,50000:500'. "
                        "Overrides tier1/tier2/eoc cadence args.")
    p.add_argument("--geo_monitor_tier1_every", type=int, default=500,
                   help="Fixed cadence fallback when --geo_monitor_schedule is not set")
    p.add_argument("--geo_monitor_tier2_every", type=int, default=5000,
                   help="(Legacy) tier2 cadence, ignored when schedule is set")
    p.add_argument("--geo_monitor_eoc_every", type=int, default=0,
                   help="(Legacy) EoC cadence, ignored when schedule is set")

    p.add_argument("--reset_rng_on_resume", action="store_true",
                   help="On every full resume, keep the launch RNG states instead of the saved per-rank Torch "
                        "states. This can change stochastic updates. Weights-only starts always use launch states.")

    # NCA → language transition
    p.add_argument(
        "--resume_nca",
        type=str,
        default=None,
        help="Path to NCA checkpoint — loads weights, reinitializes embeddings",
    )
    p.add_argument(
        "--reset_routing_layers",
        type=str,
        default=None,
        help="With --resume_nca: return these layers' AttnRes routing (query + key-norm "
             "gain, pre-attn and pre-MLP) to fresh init at the handoff; spec like "
             "'24-27,final' ('final' = final readout)",
    )
    # CPT / weight-only resume (no optimizer, no step, no embedding reinit)
    p.add_argument(
        "--resume_weights",
        type=str,
        default=None,
        help="Path to checkpoint — loads model weights only for continued pretraining",
    )
    p.add_argument(
        "--resume_warm",
        type=str,
        default=None,
        help="Path to checkpoint — loads model weights and resets step counter, tokens "
             "consumed, data position, and scheduler. Optimizer moments start FRESH (weights "
             "only; no optimizer state is restored).",
    )
    p.add_argument(
        "--reinit_mlps",
        action="store_true",
        help="Also reinitialize MLPs after NCA (default: keep NCA-trained MLPs)",
    )

    # FP8 training
    p.add_argument(
        "--fp8",
        action="store_true",
        help="Enable FP8 training via torchao (Linear layers only, Muon NS stays fp16)",
    )
    p.add_argument(
        "--fp8_recipe",
        type=str,
        default="tensorwise",
        choices=["tensorwise", "mxfp8"],
        help="FP8 scaling recipe: tensorwise (Float8Linear, production) or "
        "mxfp8 (per-32-block scales, B200-native; validate before production use)",
    )

    p.add_argument(
        "--mxfp8_bf16_ffns", default="", type=str,
        help="With --fp8 --fp8_recipe mxfp8, leave these FFNs in bf16. Comma-separated zero-based indices or "
             "ranges count unique FFNs in order of first use. With --geo_monitor each call gets an MLP Jacobian.",
    )
    p.add_argument(
        "--geo_watch_ffns", default="", type=str,
        help="With --geo_monitor, also measure MLP Jacobians at every call to these unique FFNs, indexed as "
             "for --mxfp8_bf16_ffns. Works independently of precision and preserves the aggregate sample.",
    )

    # Liger fused kernels
    p.add_argument(
        "--use_liger",
        action="store_true",
        help="Enable Liger fused kernels (RMSNorm, SwiGLU, CrossEntropy)",
    )
    p.add_argument(
        "--liger_rmsnorm_tuned",
        action="store_true",
        help="With --use_liger: launch Liger's RMSNorm kernels with B200-tuned grids (same kernels and math; the "
             "weight gradient's partial sums are grouped differently, so new runs only). +4.3%% tok/s on the 1B "
             "tsumugi shape; to 2.5B tokens the loss tracks the default launch (mean delta +0.0003) and the "
             "induction / rider gauges converge (an induction-formation timing shift around step 476 closes).",
    )
    p.add_argument(
        "--liger_rmsnorm_tuned_scope", choices=["all", "qk"], default="all",
        help="With --liger_rmsnorm_tuned: 'all' norms (default), or 'qk' = the QK-norms only (dX bitwise Liger's; "
             "only their weight gradient's partial-sum grouping differs) - a minimal numerics perturbation for "
             "sensitivity controls, not a throughput setting.",
    )

    # Attention implementation
    p.add_argument(
        "--attn_impl", type=str, default="auto",
        choices=["auto", "fa2", "fa4", "flex", "sdpa"],
        help="Attention backend. 'auto': FA2 if available, else SDPA. "
             "'fa2': Flash Attention 2. 'fa4': CuTeDSL SM100 (lazy import; compile-safe custom ops). "
             "'flex': FlexAttention + BlockMask doc masking (Inductor-fused). "
             "'sdpa': PyTorch SDPA.",
    )
    for kind, what in (("ffn", "FFN"), ("attn", "attention")):
        p.add_argument(f"--{kind}_module", type=str, default=None,
                       help=f"An external {what}: 'package.module:factory', built per layer as factory(config, "
                            f"layer_idx, **options) (kotodama.model.llama.load_external_module); its package must "
                            f"be on PYTHONPATH. Training and the reference forward only")
        p.add_argument(f"--{kind}_module_layers", type=str, default="",
                       help=f"Layers that take --{kind}_module (e.g. '25-27' or '0,4,8'); empty = every layer")
        p.add_argument(f"--{kind}_module_options", type=str, default="",
                       help=f"JSON object of keyword options for --{kind}_module's factory")


    # Tensor parallelism
    p.add_argument(
        "--tp_size",
        type=int,
        default=1,
        help="Tensor parallelism degree (1 = DDP only, 8 = full TP on 8 GPUs)",
    )

    # FSDP2 (kotodama.training.fsdp)
    p.add_argument(
        "--fsdp2", action="store_true",
        help="Shard parameters, gradients and optimizer state with FSDP2 (fully_shard) instead of DDP: fp32 sharded "
             "parameters (the optimizer masters) computed in bf16, gradients reduced in fp32, Muon orthogonalizing "
             "each matrix on one owner rank. Checkpoints become step_*.dcp directories.",
    )
    p.add_argument(
        "--fsdp2_replicas", type=int, default=1,
        help="With --fsdp2: HSDP with this many replicas (each a world_size/replicas-way shard). 1 = plain FSDP. "
             "Gradients are reduce-scattered within a replica every micro-step and all-reduced across replicas "
             "once per step.",
    )
    p.add_argument(
        "--fsdp2_reshard_after_forward", action="store_true", default=True,
        help="(default on) With --fsdp2: free each unit's gathered weights after its forward and gather them again "
             "for backward (ZeRO-3). Off keeps them gathered from forward to backward (ZeRO-2: more memory, less "
             "communication).",
    )
    p.add_argument(
        "--no_fsdp2_reshard_after_forward", dest="fsdp2_reshard_after_forward", action="store_false",
        help="Turn off --fsdp2_reshard_after_forward.",
    )
    p.add_argument(
        "--fsdp2_layers_per_group", type=int, default=0,
        help="With --fsdp2: shard this many consecutive unique layers' attention and FFN as one group (gathered and "
             "resharded together; groups stay inside or outside the looped core). 0 = one unit per attn / ffn "
             "module. Fewer groups = fewer hook calls and collectives, more weights gathered at once.",
    )
    p.add_argument(
        "--fsdp2_reduce_dtype", choices=("fp32", "bf16"), default="fp32",
        help="With --fsdp2: the dtype gradients are reduce-scattered (and their shards accumulated) in. fp32 "
             "(default) is exact to the fp32 sum; bf16 halves the gradient traffic and rounds like DDP's bf16 "
             "all-reduce.",
    )
    p.add_argument(
        "--fsdp2_compile_scope", choices=("unit", "sublayer", "layer"), default="unit",
        help="With --fsdp2 --compile: 'unit' compiles each attn / ffn unit's forward (pre-norms and residual adds "
             "eager between units); 'sublayer' compiles each whole AttnRes sublayer (pre-norm + unit + residual) "
             "with the FSDP hooks around it; 'layer' compiles each whole layer with both AttnRes routes (needs "
             "--fsdp2_layers_per_group >= 1). AttnRes models only.",
    )
    p.add_argument(
        "--fsdp2_node_local_checkpoints", action="store_true",
        help="With --fsdp2 --fsdp2_replicas > 1: each node (replica) saves a complete sharded checkpoint into "
             "--checkpoint_dir on its own disk (a node-local path, the same on every node), and resume reads each "
             "node's own copy; without it the checkpoint dir must be one filesystem every rank sees.",
    )
    p.add_argument(
        "--fsdp2_replica0_checkpoints", action="store_true",
        help="With --fsdp2 --fsdp2_replicas > 1: only replica 0 (node 0) writes, a complete sharded checkpoint into "
             "--checkpoint_dir over its own ranks, and every replica resumes from that same directory; the other "
             "nodes need only read access to it (e.g. a read-only mount of node 0's disk).",
    )
    p.add_argument(
        "--fsdp2_defer_grad_sync", action="store_true",
        help="With --fsdp2: reduce-scatter gradients only on a step's last micro-step (like DDP's no_sync): one "
             "collective round per step instead of one per micro-step, at the cost of holding unsharded "
             "gradients (accumulated in the compute dtype) across the micro-steps.",
    )
    p.add_argument(
        "--time_optimizer_step", action="store_true",
        help="On log steps, time the optimizer step between device syncs: perf/opt_step_s and an opt_step= field "
             "in the log line.",
    )
    p.add_argument(
        "--rank_data_guard_steps", type=int, default=20,
        help="For the first N steps of every launch, check that every data-parallel rank trains on a different "
             "micro-batch (one tiny all-gather per micro-step; a repeat raises). 0 disables.",
    )

    # torch.compile
    p.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile for throughput",
    )
    p.add_argument(
        "--no_compile", dest="compile", action="store_false",
        help="Turn off --compile set by a config (eager).",
    )
    p.add_argument(
        "--compile_mode",
        type=str,
        default=None,
        choices=[None, "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
        help="torch.compile mode (default: None = PyTorch default)",
    )
    p.add_argument(
        "--compile_regional",
        action="store_true",
        help="With --compile: compile each layer's attention / MLP sublayer (one compiled function shared by "
             "every layer, KotodamaModel.compile_regions) instead of the whole model — a few small graphs "
             "instead of the unrolled depth; AttnRes models only.",
    )
    p.add_argument(
        "--compile_regional_scope", choices=["sublayer", "layer"], default="sublayer",
        help="With --compile_regional: 'sublayer' compiles attention / MLP sublayers with the AttnRes routes eager "
             "between them; 'layer' compiles each whole layer with both routes (one graph per committed-block count "
             "and boundary).",
    )
    p.add_argument(
        "--attnres_eps_fp64_compat", action="store_true", default=_routing_eps_choice(),
        help="AttnRes forward kernels use the runtime eps (fp64 inside a compiled graph) instead of the constexpr "
             "(fp32): reproduces the routing numerics of runs trained before the constexpr existed.",
    )
    p.add_argument(
        "--no_attnres_eps_fp64_compat", dest="attnres_eps_fp64_compat", action="store_false",
        help="Turn off --attnres_eps_fp64_compat set by a config (fp32 AttnRes routing).",
    )
    p.add_argument(
        "--attnres_res_gain", choices=["learned", "frozen", "folded"], default="learned",
        help="AttnRes routing gain (res_norm.weight, which only ever multiplies the routing query): 'learned' trains "
             "both (default; the lineage before this flag); 'frozen' keeps the gain fixed (1 for a fresh run); "
             "'folded' moves it into the query (q <- q*g, g <- 1; outputs unchanged) and keeps it fixed. A run "
             "switching mode must start from --resume_weights (the optimizer state no longer matches).",
    )
    p.add_argument(
        "--attnres_query_norm", action="store_true",
        help="AttnRes routing queries as temperature * q / |q| (a learned per-site sharpness and a unit direction; "
             "the temperature starts at 0, so routing starts uniform as with zero-init queries). New runs only; needs "
             "--attnres_res_gain folded or frozen.",
    )
    p.add_argument(
        "--attnres_query_temp_gain", type=float, default=1.0,
        help="With --attnres_query_norm: constant gain on each routing temperature (effective sharpness = gain x "
             "temperature). AdamW moves the scalar temperature by ~lr per step, a plain query's norm by ~lr*sqrt(D); "
             "sqrt(hidden_size) (39.19 at 1536) matches the plain query's rate. The gain also multiplies the "
             "temperature's gradient, which enters the global clip norm; --attnres_query_temp_lr_scale gives the same "
             "rate without that.",
    )
    p.add_argument(
        "--attnres_query_temp_lr_scale", type=float, default=1.0,
        help="With --attnres_query_norm: AdamW LR multiplier for the routing temperatures alone (on top of "
             "--attnres_query_lr_scale). sqrt(hidden_size) matches a plain query's sharpening rate like "
             "--attnres_query_temp_gain does, but leaves the gradient (and so the global clip) unscaled. A run with "
             "a scale != 1 cannot resume a checkpoint built without it.",
    )
    p.add_argument(
        "--attnres_query_lr_scale", type=float, default=1.0,
        help="AdamW LR multiplier for the AttnRes routing queries (their own group; the temperatures of "
             "--attnres_query_norm included). A run with a scale != 1 cannot resume a checkpoint built without it "
             "(the AdamW group count differs).",
    )
    p.add_argument(
        "--attnres_stack_grad_chain", action="store_true",
        help="AttnRes routes sharing a committed stack chain its gradient through a single-query backward kernel "
             "(summed in-kernel, one round per partial sum) instead of autograd summing a full stack gradient per "
             "route. +3%% tok/s on the 1B tsumugi shape; the sum's order and rounding differ (loss +0.002 after "
             "an early +0.01 bump that closes by ~300 steps), so use it for new runs only.",
    )
    p.add_argument(
        "--ddp_bucket_cap_mb", type=float, default=None,
        help="DDP gradient bucket size in MB (default: DDP's own, 25). Comm granularity only.",
    )
    p.add_argument(
        "--ddp_no_broadcast_buffers", action="store_true",
        help="DDP broadcast_buffers=False: skip the per-forward rank-0 broadcast of the model's constant buffers.",
    )
    p.add_argument(
        "--micro_grad_stats", action="store_true",
        help="Per step, per DP rank and micro-step: the micro-batch loss and the accumulated local squared grad norm "
             "(last micro read by a DDP comm hook before the all-reduce) -> <checkpoint_dir>/micro_grad_stats.jsonl, "
             "plus gradstats/* telemetry. Localizes a spike to (rank, micro). One small all-gather per step.",
    )
    p.add_argument(
        "--spike_capture_factor", type=float, default=0.0,
        help="When > 1: a step whose grad norm exceeds this x the running median saves its PRE-update weights and "
             "its micro record to <checkpoint_dir>/spikes/ (re-score the batch offline against the exact state).",
    )
    p.add_argument("--spike_capture_window", type=int, default=200,
                   help="Steps in the running-median window for --spike_capture_factor.")
    p.add_argument("--spike_capture_max", type=int, default=5,
                   help="At most this many spike captures per run (each is a full weights-only save).")
    p.add_argument(
        "--varlen_dynamic",
        action="store_true", default=True,
        help="On by default; applies with --compile --doc_masking: mark cu_seqlens' length dynamic from the first "
             "trace and pass max_seqlen = --sequence_length (an exact upper bound), so there is one compile at "
             "startup. Without it each rank recompiles on its first new document count and max length, at a "
             "different step, and the other ranks wait in their next collective.",
    )
    p.add_argument(
        "--no_varlen_dynamic", dest="varlen_dynamic", action="store_false",
        help="Static varlen shapes: the per-batch max_seqlen and a recompile per new shape.",
    )
    p.add_argument(
        "--ac_budget",
        type=float,
        default=0.0,
        help=(
            "Inductor activation_memory_budget in (0,1]: partitioner-driven "
            "selective recompute. Requires --compile and manual AC "
            "off. 0 = disabled (default). 1.0 = save everything eligible; "
            "lower = recompute more."
        ),
    )

    # Wandb
    p.add_argument(
        "--wandb",
        action="store_true",
        help="Enable wandb logging (rank 0 only)",
    )
    p.add_argument("--wandb_project", type=str, default="kotodama")
    p.add_argument("--wandb_run_name", type=str, default=None)

    # HuggingFace upload
    p.add_argument(
        "--hf_upload_repo", type=str, default=None,
        help="HF repo (e.g. '<org>/model-name') — upload final checkpoint on completion",
    )

    # First parse to check for --config
    args = p.parse_args()

    # If config file provided, load YAML as defaults and re-parse
    # so CLI flags take precedence over YAML values
    if args.config is not None:
        config = _load_yaml_config(args.config)
        if "allow_spliced_rows" in config:
            p.error("--allow_spliced_rows is a command-line benchmark option and cannot be set in a config")
        # Warn about unknown keys (likely typos)
        known_args = {a.dest for a in p._actions}
        unknown = set(config.keys()) - known_args
        if unknown:
            logger.warning(
                "Unknown keys in %s (ignored): %s",
                args.config, ", ".join(sorted(unknown)),
            )
            for k in unknown:
                del config[k]
        p.set_defaults(**config)
        args = p.parse_args()
        args._config_file = args.config

    if args.fork_data_at_step is not None:
        if args.fork_data_at_step < 0:
            p.error("--fork_data_at_step needs a nonnegative checkpoint step")
        if (args.resume_weights or args.resume_warm or args.resume_nca or args.resume_mix_policy != "require_same"
                or args.random_data or args.reset_rng_on_resume):
            p.error("--fork_data_at_step requires a full file-backed resume with the original random state")
    if args.geo_sharpness_split != "none" and not args.geo_monitor:
        p.error("--geo_sharpness_split requires --geo_monitor")
    if args.geo_sharpness_split != "none" and args.tp_size > 1:
        p.error("--geo_sharpness_split needs full gradients on the monitor replica (--tp_size 1)")
    if args.stop_at_step is not None and args.stop_at_step <= 0:
        p.error(f"--stop_at_step must be > 0, got {args.stop_at_step}")
    return args


def main() -> None:
    args = parse_args()
    try:
        train(args)
    except Exception:
        logger.exception("Training failed")
        cleanup_distributed()
        raise


if __name__ == "__main__":
    main()
