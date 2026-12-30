"""
Checkpoint management with SIGTERM handling for Scheduler compatibility.

Scheduler sends SIGTERM with a 2-second grace period before SIGKILL on cancel.
Our strategy: save periodically during training, and on SIGTERM set a flag
to exit cleanly at the next step boundary. We accept losing at most
``save_every_steps`` steps of work.

For timeout (estimated_minutes exceeded), Scheduler sends SIGTERM only
(no follow-up SIGKILL), so we have unlimited time to save.

Async mode (AsyncCheckpointManager):
  Synchronous CPU clone (~0.5s) + background torch.save to /dev/shm.
  Optional zstd compression in background. Backpressure: if queue > 2,
  skip compression and keep raw in SHM.
"""

from __future__ import annotations

import logging
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import Full, Queue
from typing import Any, Optional, TypeVar

import torch
import torch.distributed as dist

from kotodama.ckpt import (
    RECORDED_NUMERICS_FIELDS, ROUTING_EPS_FIELD, TrainingLineage, checked_model_record, config_digest,
    match_routing, recorded_numerics, recorded_positions, recorded_routing, snapshot_metadata, training_lineage,
)
from kotodama.training.fsdp import full_model_state_dict, is_dtensor, is_fsdp2
from kotodama.training.tensor_parallel import has_tp_shards, tp_full_states, tp_local_states

logger = logging.getLogger(__name__)


_TOKEN_SUFFIX = {"K": 10**3, "M": 10**6, "B": 10**9, "T": 10**12}


def parse_token_count(text: str) -> int:
    """``"250M"`` -> 250_000_000; plain integers pass through."""
    s = text.strip().upper()
    if not s:
        raise ValueError("empty token count")
    mult = _TOKEN_SUFFIX.get(s[-1])
    num = s[:-1] if mult else s
    try:
        value = float(num) * (mult or 1)
    except ValueError as e:
        raise ValueError(f"bad token count {text!r}") from e
    if value <= 0:
        raise ValueError(f"token count must be positive: {text!r}")
    return int(round(value))


def parse_save_schedule(spec: str, total_tokens: int) -> list[int]:
    """Piecewise token cadence -> sorted save thresholds (tokens).

    ``"250M:4B,1B:10B,5B:end"`` = every 250M up to 4B, every 1B up to 10B,
    every 5B to the end of training. Each segment starts where the previous
    stopped; ``end`` = ``total_tokens``. Bounds are included when they land
    on the cadence.
    """
    thresholds: list[int] = []
    start = 0
    for seg in (s.strip() for s in spec.split(",") if s.strip()):
        try:
            every_s, until_s = seg.split(":")
        except ValueError as e:
            raise ValueError(f"save_schedule segment {seg!r} is not EVERY:UNTIL") from e
        every = parse_token_count(every_s)
        until = total_tokens if until_s.strip().lower() == "end" else parse_token_count(until_s)
        if until <= start:
            raise ValueError(f"save_schedule segment {seg!r} ends before it starts ({start})")
        t = start + every
        while t <= min(until, total_tokens):
            thresholds.append(t)
            t += every
        start = until
    return sorted(set(thresholds))


class TokenThresholds:
    """Fires once per crossed threshold set; resume-safe via ``skip_through``."""

    def __init__(self, thresholds: list[int]) -> None:
        self._t = sorted(thresholds)
        self._i = 0

    def skip_through(self, tokens: int) -> None:
        while self._i < len(self._t) and self._t[self._i] <= tokens:
            self._i += 1

    def due(self, tokens: int) -> bool:
        """True if ``tokens`` crossed >=1 pending threshold (all crossed ones consumed)."""
        if self._i < len(self._t) and self._t[self._i] <= tokens:
            self.skip_through(tokens)
            return True
        return False

    def __len__(self) -> int:
        return len(self._t)


def require_finite_params(model: torch.nn.Module, what: str) -> None:
    """Refuse to save non-finite weights, on every rank at once.

    Every save calls this first, before writing or rotating anything, so a run whose weights went NaN/inf cannot
    write them over (or rotate out) the last good checkpoint. Counts non-finite elements in each rank's own
    parameters (its shards under FSDP2) and all-reduces the count, so all ranks raise together. Collective."""
    raw = _unwrap(model)
    params = list(raw.parameters())
    if not params:
        return
    first = params[0].to_local() if is_dtensor(params[0]) else params[0]
    bad = torch.zeros((), dtype=torch.int64, device=first.device)
    for p in params:
        t = p.to_local() if is_dtensor(p) else p
        bad += (~torch.isfinite(t.detach())).sum()
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(bad)
    if bad.item() > 0:
        raise RuntimeError(f"refusing to save {what}: {int(bad.item())} non-finite parameter values "
                           "(the existing checkpoints are untouched)")


_T = TypeVar("_T")


def _reports(value: _T) -> list[_T]:
    """Exchange small checkpoint status messages on the whole world, including read-only replicas."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [value]
    received: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(received, value)
    return received


@contextmanager
def _publication(phase: str) -> Iterator[None]:
    """All ranks finish the local file operation or learn of the failed write before proceeding."""
    failure: str | None = None
    try:
        yield
    except Exception as exc:
        if not dist.is_initialized() or dist.get_world_size() == 1:
            raise
        failure = f"{phase} failed on rank {dist.get_rank()}: {exc}"
        logger.exception(failure)
    for error in _reports(failure):
        if error is not None:
            raise RuntimeError(error)


EXTERNAL_MODULE_FIELDS = ("ffn_module", "ffn_module_layers", "ffn_module_options", "attn_module",
                          "attn_module_layers", "attn_module_options", "embed_module", "embed_module_options")


def capture_rank_rng(device: torch.device) -> dict[str, Any]:
    """Collect the default Torch generator states on every rank before a full save.

    The state is indexed by global rank, including non-writing replicas. Bytes remain on the host even
    when the rest of a checkpoint is mapped to an accelerator. Only the CUDA device this process trains
    on is relevant. A generator on another visible device must not initialize a new context here.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    cpu = bytes(torch.get_rng_state().tolist())
    cuda = bytes(torch.cuda.get_rng_state(device).tolist()) if device.type == "cuda" else None
    ranks = _reports({"rank": rank, "cpu": cpu, "cuda": cuda})
    return {"version": 1, "ranks": ranks}


def _checked_rank_rng(record: Any, device: torch.device, rank: int, world: int) -> dict[str, torch.Tensor]:
    if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1:
        raise ValueError("Unknown per-rank RNG record")
    ranks = record.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != world:
        raise ValueError("The checkpoint RNG world size differs from the training world size")
    if any(not isinstance(item, dict) or type(item.get("rank")) is not int or item["rank"] != i
           for i, item in enumerate(ranks)):
        raise ValueError("The checkpoint RNG rank mapping is invalid")
    local = ranks[rank]
    if "cuda" not in local or (local["cuda"] is not None) != (device.type == "cuda"):
        raise ValueError("The checkpoint and training process use different RNG device types")

    states = {}
    for target in (torch.device("cpu"), device) if device.type == "cuda" else (torch.device("cpu"),):
        raw = local.get(target.type)
        if not isinstance(raw, bytes) or not raw:
            raise ValueError(f"Invalid {target.type} generator state on rank {rank}")
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        torch.Generator(device=target).set_state(buf)  # check before touching either default generator
        states[target.type] = buf
    return states


def restore_rank_rng(record: Any, device: torch.device, *, reset: bool = False) -> None:
    """Restore after setup and before the first resumed training step. A missing record keeps launch states."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    error = None
    states = {}
    if not reset and record is not None:
        try:
            states = _checked_rank_rng(record, device, rank, world)
        except (ValueError, RuntimeError, TypeError) as exc:
            error = str(exc)
    reports = _reports((reset, record is None, error))
    if len({choice[:2] for choice in reports}) != 1:
        raise ValueError("Ranks disagree on whether to restore checkpoint RNG state")
    for _, _, message in reports:
        if message is not None:
            raise ValueError(f"{message}. Use --reset_rng_on_resume only to start a different random sequence.")
    if reset or record is None:
        if rank == 0:
            why = "--reset_rng_on_resume set" if reset else "Checkpoint has no per-rank RNG state"
            logger.warning("%s. Retaining launch RNG states. Stochastic updates can differ after resume.", why)
        return
    torch.set_rng_state(states["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(states["cuda"], device)


def _vocabulary(config: Any) -> dict[str, Any]:
    """Capture the bytes of an explicit local tokenizer even for directly constructed models."""
    from kotodama import presets
    from kotodama.ckpt import recorded_tokenizer

    result = recorded_tokenizer(vars(config))
    name = result.get("tokenizer")
    if name and name.endswith(".json") and "tokenizer_sha256" not in result:
        _, result["tokenizer_sha256"] = presets.tokenizer_file(name)
    return result


def model_record(config: Any) -> dict[str, Any]:
    """Settings a preset cannot supply include routing geometry, the active pluggable modules and numerical
    switches (``RECORDED_NUMERICS_FIELDS``). The epsilon bit describes compiled Triton AttnRes routing.
    Eager Triton and the functional decode engine have their own arithmetic. The rotary table length
    can grow beyond a preset. Loaders need it and the frequency base to reconstruct the table."""
    if config is None:
        return {}
    out = {f: getattr(config, f) for f in EXTERNAL_MODULE_FIELDS if getattr(config, f, None) is not None}
    out.update(recorded_positions(vars(config)))
    if getattr(config, "tokenizer", None):
        out.update(_vocabulary(config))
    if getattr(config, "attn_res", False):
        from kotodama.model.llama import routing_eps_compat

        out.update(recorded_routing(vars(config)))
        out[ROUTING_EPS_FIELD] = routing_eps_compat(config)
    out.update({f: True for f in RECORDED_NUMERICS_FIELDS if getattr(config, f, False)})
    return out


def _add_model_record(payload: dict[str, Any], raw_model: torch.nn.Module) -> dict[str, Any]:
    config = getattr(raw_model, "config", None)
    rec = model_record(config)
    # Full saves distinguish a known default policy from files without numerical settings.
    if "scheduler" in payload:
        rec.update({k: bool(getattr(config, k)) for k in RECORDED_NUMERICS_FIELDS
                    if k != ROUTING_EPS_FIELD and hasattr(config, k)})
    if rec:
        payload["model_record"] = rec
    return payload


def check_weight_routing(raw_model: torch.nn.Module, state: dict[str, Any]) -> dict[str, Any]:
    """Weight imports keep the saved routing function even when training uses a fresh optimizer."""
    from kotodama.ckpt import match_tokenizer

    record = checked_model_record(state)
    config = getattr(raw_model, "config", None)
    if "rope_theta" in record and record["rope_theta"] != getattr(config, "rope_theta", None):
        raise ValueError("Weight import needs the recorded rope_theta")
    if "max_position_embeddings" in record:
        before, after = record["max_position_embeddings"], getattr(config, "max_position_embeddings", None)
        if before != after:
            # A length curriculum can resize the tables. Frequencies on the shared prefix stay fixed.
            logger.warning("Resizing the rotary table from %s to %s positions for training", before, after)
    current = _vocabulary(config) if getattr(config, "tokenizer", None) else {}
    match_tokenizer(record, {"tokenizer": None, "tokenizer_sha256": None, **current})
    if recorded_routing(record):
        if config is None:
            raise ValueError("AttnRes model_record requires a model config")
        from kotodama.model.llama import routing_eps_compat

        match_routing(record, {**vars(config), ROUTING_EPS_FIELD: routing_eps_compat(config)})
    return record


def _check_resume_record(raw_model: torch.nn.Module, saved: dict[str, Any], *, sharded: bool = False) -> None:
    """Check a full resume before loading any parameters. A module-only record has no numerical information."""
    error = None
    try:
        rec = check_weight_routing(raw_model, saved)
        if any(k in rec for k in RECORDED_NUMERICS_FIELDS):
            recorded = recorded_numerics(rec)
            current = recorded_numerics(model_record(getattr(raw_model, "config", None)))
            mismatch = [k for k in RECORDED_NUMERICS_FIELDS if (k != ROUTING_EPS_FIELD or k in rec)
                        and current.get(k, False) != recorded.get(k, False)]
            if mismatch:
                error = (f"Full resume needs matching numerical settings for {', '.join(mismatch)}. "
                         f"Checkpoint {recorded}, model {current}")
    except (ValueError, OSError) as exc:
        error = str(exc)
    # A sharded load is collective. One mismatch must stop every rank before any enters the load.
    if sharded:
        error = next((message for message in _reports(error) if message is not None), None)
    if error:
        raise ValueError(error)


def averaging_recipe(config: Any, scheduler: Any, stream: dict[str, Any] | None,
                     options: dict[str, Any]) -> str:
    """Settings whose change at a full restart starts a separate series of weight snapshots."""
    from kotodama.data.curation.manifest import fingerprint

    fields = {"global_batch_tokens", "micro_batch_size", "sequence_length", "gradient_clip", "clip_norm_fp32",
              "batch_ramp_initial", "batch_ramp_pct", "doc_masking", "balance_windows"}
    if stream is None:
        fields.update(("data_seed", "seed"))
    knobs = {k: v for k, v in options.items() if k in fields or
             k.startswith(("adamw_", "muon_", "attn_lr_", "attnres_query_"))}
    return fingerprint({"config": config_digest(config), "schedule": _scheduler_state(scheduler),
                        "input": stream, "settings": knobs})


def start_trajectory(restored: dict[str, Any] | None, *, recipe: str | None = None,
                     reset: bool = False) -> TrainingLineage:
    """A full restart can extend a compatible history. A new treatment starts at the resume point.

    Segment IDs use the OS random source, independent of the model and sampler. A checkpoint
    without history can resume but cannot establish continuity with any earlier snapshot.
    """
    origin = None
    if restored is not None:
        origin = {k: restored.get(k) for k in ("step", "tokens_consumed", "training_lineage", "averaging_recipe")}
    reports = _reports((uuid.uuid4().hex, origin, recipe, reset))
    if any(report[1:] != (origin, recipe, reset) for report in reports):
        raise ValueError("Cannot continue from different training lineage or settings across ranks")
    segment = reports[0][0]
    if origin is None:
        return ((segment, 0, 0),)
    compatible = not reset and recipe == origin["averaging_recipe"] and origin["training_lineage"] is not None
    history = training_lineage(origin) if compatible else ()
    return (*history, (segment, origin["step"] + 1, origin["tokens_consumed"] or 0))


def save_weights_only(
    directory: str | Path,
    step: int,
    model: torch.nn.Module,
    tokens_consumed: int,
    rank: int = 0,
    *,
    lineage: TrainingLineage | None = None,
    phase: str | None = None,
) -> Optional[Path]:
    """Model-only checkpoint in the ``kotodama.ckpt`` format (``{"model", "step",
    "tokens_consumed"}``) — the formation-ladder cadence save. Never pruned.
    All ranks must call (barrier); rank 0 writes. A sharded (FSDP2) model is gathered first (collective) and
    written as bf16, the same file the unsharded path writes. A TP model is gathered too (collective), and written
    unsharded in its own dtype."""
    require_finite_params(model, f"weights at step {step}")
    path: Optional[Path] = None
    raw = model.module if hasattr(model, "module") else model
    raw = getattr(raw, "_orig_mod", raw)
    full_sd: Optional[dict[str, torch.Tensor]] = None
    if is_fsdp2(raw):
        full_sd = full_model_state_dict(raw, dtype=torch.bfloat16)
    elif has_tp_shards(raw):
        gathered = tp_full_states(raw, [], keep=rank == 0)
        full_sd = gathered[0] if gathered is not None else None
    with _publication("Weights save"):
        if rank == 0:
            d = Path(directory)
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"step_{step:08d}.pt"
            t0 = time.time()
            tmp = path.with_suffix(".tmp")
            saved = {"model": full_sd if full_sd is not None else raw.state_dict(), "step": step,
                     "tokens_consumed": tokens_consumed}
            if lineage is not None:
                if phase is None:
                    raise ValueError("A scheduled snapshot needs its learning-rate phase")
                saved["training_lineage"] = lineage
                saved["snapshot"] = snapshot_metadata(raw, phase)
            torch.save(_add_model_record(saved, raw), tmp)
            tmp.rename(path)
            logger.info("Weights saved: %s (%.1fs, %.2fB tokens)",
                        path, time.time() - t0, tokens_consumed / 1e9)
    return path


class SIGTERMHandler:
    """
    Cooperative SIGTERM handler for Scheduler integration.

    Install once at the start of training.  Check ``handler.received``
    in the training loop to know when to checkpoint and exit.
    """

    def __init__(self) -> None:
        self.received: bool = False
        self._original_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum: int, frame: Any) -> None:
        self.received = True
        logger.warning(
            "SIGTERM received — will checkpoint and exit at next step boundary"
        )

    def restore(self) -> None:
        """Restore the original SIGTERM handler."""
        signal.signal(signal.SIGTERM, self._original_handler)


def checkpoint_files(checkpoint_dir: Path) -> list[tuple[int, Path]]:
    """Published numeric steps only. Omit staging files, backups, unrelated names and directories."""
    found = []
    for path in checkpoint_dir.glob("step_*.pt*"):
        match = re.fullmatch(r"step_(\d+)\.pt(?:\.zst)?", path.name)
        if match and path.is_file():
            found.append((int(match[1]), path))
    return sorted(found, key=lambda pair: (pair[0], pair[1].suffix != ".zst", pair[1].name))


def load_checkpoint_file(path: Path, device: torch.device | str, rank: int = 0) -> dict[str, Any]:
    """Load a shared training checkpoint on every rank. Only rank zero expands a compressed file.

    The temporary file has a private name beside the source, visible to peers on shared storage.
    The final barrier keeps the file in place until every reader has opened and loaded it.
    """
    def read(source: Path) -> dict[str, Any]:
        state = torch.load(source, map_location=device, weights_only=False)
        checked_model_record(state)
        return state

    path = Path(path)
    if path.suffix != ".zst":
        return read(path)

    distributed = dist.is_initialized() and dist.get_world_size() > 1
    with ExitStack() as cleanup:
        status: list[str | None] = [None, None]
        if not distributed or rank == 0:
            try:
                tmp = cleanup.enter_context(tempfile.NamedTemporaryFile(
                    dir=path.parent, prefix=".kotodama-", suffix=".decomp"))
                subprocess.run(["zstd", "-d", "-q", "-c", str(path)], check=True, stdout=tmp, stderr=subprocess.PIPE)
                status[0] = Path(tmp.name).name
            except (OSError, subprocess.CalledProcessError) as exc:
                status[1] = f"Cannot decompress {path}: {exc}"
        if distributed:
            dist.broadcast_object_list(status, src=0)
        name, error = status
        if error or not name:
            raise RuntimeError(error or f"Missing temporary file for {path}")
        try:
            return read(path.with_name(name))
        finally:
            _barrier()


def _save_states(raw_model: torch.nn.Module, muon_opt: Any, adamw_opt: Any,
                 rank: int) -> Optional[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    """The model, Muon and AdamW state dicts that a checkpoint holds: on rank 0, None on the other ranks. A TP model's
    states are unsharded first (:func:`tp_full_states`, collective over rank 0's TP group), so a TP checkpoint holds
    the same full tensors as one written without TP. Every rank calls this."""
    if has_tp_shards(raw_model):
        full = tp_full_states(raw_model, [muon_opt, adamw_opt], keep=rank == 0)
        if full is None:
            return None
        model_sd, (muon_sd, adamw_sd) = full
        return model_sd, muon_sd, adamw_sd
    if rank != 0:
        return None
    return raw_model.state_dict(), muon_opt.state_dict(), adamw_opt.state_dict()


def _load_states(raw_model: torch.nn.Module, muon_opt: Any, adamw_opt: Any, state: dict[str, Any]) -> None:
    """Load a checkpoint's model and optimizer states (``_orig_mod.`` key prefixes stripped). A TP model takes its
    own rank's shards of the checkpoint's full tensors (:func:`tp_local_states`)."""
    _check_resume_record(raw_model, state)
    model_state = state["model"]
    if any(k.startswith("_orig_mod.") for k in model_state):
        model_state = {
            k.replace("_orig_mod.", ""): v for k, v in model_state.items()
        }
    muon_sd, adamw_sd = state["muon_optimizer"], state["adamw_optimizer"]
    if has_tp_shards(raw_model):
        model_state, (muon_sd, adamw_sd) = tp_local_states(raw_model, model_state, [muon_opt, adamw_opt],
                                                           [muon_sd, adamw_sd])
    raw_model.load_state_dict(model_state)
    muon_opt.load_state_dict(muon_sd)
    adamw_opt.load_state_dict(adamw_sd)


class CheckpointManager:
    """
    Save and load training checkpoints.

    Only rank 0 writes checkpoint files.  All ranks call :meth:`save`
    and exchange publication status so that no rank races ahead while
    rank 0 is writing. A TP model is saved unsharded and each rank
    loads its own shards (:func:`_save_states`, :func:`_load_states`).
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        rank: int = 0,
        keep_last_n: int = 5,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.rank = rank
        self.keep_last_n = keep_last_n

        if rank == 0:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # -- Save / Load -----------------------------------------------------------

    def save(
        self,
        step: int,
        model: torch.nn.Module,
        muon_opt: torch.optim.Optimizer,
        adamw_opt: torch.optim.Optimizer,
        scheduler: Any,
        tokens_consumed: int = 0,
        data_state: Optional[dict[str, Any]] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> Optional[Path]:
        """
        Save a checkpoint.  Returns the path on rank 0, None on other ranks. Refuses non-finite weights
        (:func:`require_finite_params`) before writing or rotating anything.
        """
        require_finite_params(model, f"checkpoint step {step}")
        destination = self.checkpoint_dir / f"step_{step:08d}.pt"
        path: Optional[Path] = None

        # Unwrap DDP and torch.compile to get clean state dict
        raw_model = model.module if hasattr(model, "module") else model
        if hasattr(raw_model, "_orig_mod"):
            raw_model = raw_model._orig_mod
        states = _save_states(raw_model, muon_opt, adamw_opt, self.rank)

        with _publication("Checkpoint save"):
            if self.rank == 0:
                if states is None:
                    raise RuntimeError("checkpoint save: rank 0 collected no model state")
                self._check_encoding(destination, step)
                path = destination
                model_sd, muon_sd, adamw_sd = states

                state: dict[str, Any] = {
                    "step": step,
                    "tokens_consumed": tokens_consumed,
                    "model": model_sd,
                    "muon_optimizer": muon_sd,
                    "adamw_optimizer": adamw_sd,
                    "scheduler": _scheduler_state(scheduler),
                }
                _add_model_record(state, raw_model)

                if data_state is not None:
                    state["data"] = data_state
                if extra is not None:
                    state.update(extra)

                t0 = time.time()
                # Save to temp file first, then rename for atomicity
                tmp_path = path.with_suffix(".tmp")
                torch.save(state, tmp_path)
                tmp_path.rename(path)
                elapsed = time.time() - t0

                logger.info("Checkpoint saved: %s (%.1fs)", path, elapsed)
                self._cleanup_old(keep=self.keep_last_n)

        return path

    @staticmethod
    def has_checkpoint(directory: Path) -> bool:
        """Agree on whether full resume takes precedence over an initialization checkpoint."""
        _check_replacements(directory)
        found = bool(checkpoint_files(directory)) or any(
            _DCP_NAME.match(p.name) and (p / ShardedCheckpointManager.META).is_file()
            for p in directory.glob("step_*.dcp"))
        if len(set(_reports(found))) != 1:
            raise RuntimeError("Checkpoint visibility differs across ranks before initialization")
        return found

    def _check_encoding(self, path: Path, step: int) -> None:
        """Do not create two independently loadable representations of one step."""
        for other_step, other in checkpoint_files(self.checkpoint_dir):
            if other_step == step and other != path:
                raise RuntimeError(f"Step {step} already exists as {other.name}. Cannot also write {path.name}.")

    def load_latest(
        self,
        model: torch.nn.Module,
        muon_opt: torch.optim.Optimizer,
        adamw_opt: torch.optim.Optimizer,
        device: torch.device,
    ) -> Optional[dict[str, Any]]:
        """
        Load the most recent checkpoint, ``step_*.pt`` or ``step_*.pt.zst`` (:func:`load_checkpoint_file`).  Returns
        the full state dict (including ``step``, ``tokens_consumed``, ``data``) or None if no checkpoint exists.

        Only checkpoint_dir (durable storage) is searched, never an async manager's SHM directory: SHM is ephemeral
        scratch, and checkpoints there may belong to other runs or be partially written.
        """
        _check_replacements(self.checkpoint_dir)
        files = checkpoint_files(self.checkpoint_dir)
        latest_step = max((step for step, _ in files), default=-1)
        matches = [path for step, path in files if step == latest_step]
        sharded = [d.name for d in self.checkpoint_dir.glob("step_*.dcp")
                   if (m := _DCP_NAME.match(d.name)) and int(m[1]) >= latest_step]
        choices = _reports((tuple(sorted(p.name for p in matches)), tuple(sorted(sharded))))
        if len(set(choices)) != 1:
            raise RuntimeError(f"Checkpoint candidates differ across ranks: {choices}")
        if sharded:
            raise RuntimeError(f"{sharded} indicate a sharded checkpoint. Resume it with --fsdp2.")
        if not files:
            return None
        if len(matches) != 1:
            raise RuntimeError(f"Multiple checkpoints for step {latest_step} in {self.checkpoint_dir}: {matches}")
        latest = matches[0]
        logger.info("Loading checkpoint: %s", latest)

        # Unwrap DDP and torch.compile to get the base model
        raw_model = model.module if hasattr(model, "module") else model
        # torch.compile wraps in OptimizedModule with _orig_mod attribute
        if hasattr(raw_model, "_orig_mod"):
            raw_model = raw_model._orig_mod

        # A TP rank slices its shards out of the full tensors on the CPU (load_state_dict copies them to the device)
        state = load_checkpoint_file(latest, "cpu" if has_tp_shards(raw_model) else device, self.rank)
        if state.get("step") != latest_step:
            raise ValueError(f"{latest.name} contains step {state.get('step')}, expected {latest_step}")
        _load_states(raw_model, muon_opt, adamw_opt, state)

        step = state["step"]
        tokens = state.get("tokens_consumed", 0)
        logger.info("Resumed from step %d (%.2fB tokens)", step, tokens / 1e9)

        return state

    # -- Helpers ---------------------------------------------------------------

    def _prune_files(self, directory: Path, keep: int, protect: int | None = None) -> None:
        """Count distinct numeric steps across encodings. Unmanaged and partial files are left alone."""
        if keep <= 0:
            return
        files = checkpoint_files(directory)
        retained = set(sorted({step for step, _ in files})[-keep:])
        for step, path in files:
            if step not in retained and step != protect:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Failed to remove rotated checkpoint %s: %s", path, exc)

    def _cleanup_old(self, keep: int = 5) -> None:
        self._prune_files(self.checkpoint_dir, keep)


def _scheduler_state(scheduler: Any) -> dict[str, Any]:
    """Extract serializable state from HybridScheduler."""
    return {
        "muon_base_lr": scheduler.muon_base_lr,
        "adamw_base_lr": scheduler.adamw_base_lr,
        "warmup_steps": scheduler.warmup_steps,
        "total_steps": scheduler.total_steps,
        "decay_start_step": scheduler.decay_start_step,
        "decay_type": scheduler.decay_type,
    }


# ── Sentinel for async worker shutdown ────────────────────────────────────────
_SHUTDOWN = object()


def _deep_cpu(obj: Any) -> Any:
    """Recursively clone tensors to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone().cpu()
    if isinstance(obj, dict):
        return {k: _deep_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_deep_cpu(v) for v in obj)
    return obj


class AsyncCheckpointManager(CheckpointManager):
    """Async checkpoint saving: CPU clone + background SHM write + zstd compression.

    Architecture:
      save() (training thread):
        1. Unwrap model, clone all state dicts to CPU (synchronous, ~0.5s)
        2. Barrier so all ranks sync after CPU clone
        3. Enqueue snapshot for background serialization

      _bg_worker (daemon thread):
        1. torch.save to /dev/shm (RAM bandwidth, ~300 GB/s)
        2. Optionally compress with zstd
        3. Copy and rename on disk, then rotate by distinct step

      save_blocking():
        SIGTERM path — synchronous save, no background thread.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        rank: int = 0,
        keep_last_n: int = 5,
        shm_dir: str = "/dev/shm/kotodama-ckpts",
        compress: bool = True,
    ) -> None:
        super().__init__(checkpoint_dir, rank, keep_last_n)
        # Scope SHM dir per run using the full resolved checkpoint_dir path
        # to prevent cross-contamination. Two runs with different absolute paths
        # but the same basename (e.g. /a/checkpoints vs /b/checkpoints) get
        # different SHM directories.
        import hashlib
        resolved = str(Path(checkpoint_dir).resolve())
        run_hash = hashlib.sha256(resolved.encode()).hexdigest()[:12]
        run_label = f"{Path(checkpoint_dir).resolve().name}_{run_hash}"
        self.shm_dir = Path(shm_dir) / run_label
        self.compress = compress
        self._queue: Queue[Any] = Queue(maxsize=5)
        self._worker: Optional[threading.Thread] = None
        self._failure: str | None = None
        self._failed_copy: tuple[int, str] | None = None
        self._rotation_lock = threading.Lock()
        self._has_zstd: Optional[bool] = None

        if rank == 0:
            self.shm_dir.mkdir(parents=True, exist_ok=True)
            self._worker = threading.Thread(
                target=self._bg_worker, name="async-ckpt", daemon=True
            )
            self._worker.start()
            logger.info(
                "Async checkpoint: SHM=%s, compress=%s, keep=%d",
                self.shm_dir, compress, keep_last_n,
            )

    def _check_zstd(self) -> bool:
        """Check if zstd CLI is available."""
        if self._has_zstd is None:
            try:
                subprocess.run(
                    ["zstd", "--version"], capture_output=True, timeout=5,
                )
                self._has_zstd = True
            except (FileNotFoundError, subprocess.TimeoutExpired):
                self._has_zstd = False
        return self._has_zstd

    def save(
        self,
        step: int,
        model: torch.nn.Module,
        muon_opt: torch.optim.Optimizer,
        adamw_opt: torch.optim.Optimizer,
        scheduler: Any,
        tokens_consumed: int = 0,
        data_state: Optional[dict[str, Any]] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> Optional[Path]:
        """Synchronous CPU clone + async SHM write (non-finite weights refused first, on every rank). A TP model
        is unsharded first, a collective that every rank joins (:func:`_save_states`)."""
        require_finite_params(model, f"checkpoint step {step}")
        t0 = time.time()
        raw_model = model.module if hasattr(model, "module") else model
        if hasattr(raw_model, "_orig_mod"):
            raw_model = raw_model._orig_mod
        states = _save_states(raw_model, muon_opt, adamw_opt, self.rank)
        if self.rank != 0:
            self._check_worker()
            return None
        if states is None:
            raise RuntimeError("checkpoint save: rank 0 collected no model state")
        model_sd, muon_sd, adamw_sd = states

        # ── Synchronous: clone state to CPU ──
        state: dict[str, Any] = {
            "step": step,
            "tokens_consumed": tokens_consumed,
            "model": _deep_cpu(model_sd),
            "muon_optimizer": _deep_cpu(muon_sd),
            "adamw_optimizer": _deep_cpu(adamw_sd),
            "scheduler": _scheduler_state(scheduler),
        }
        _add_model_record(state, raw_model)
        if data_state is not None:
            state["data"] = data_state
        if extra is not None:
            state.update(extra)

        clone_time = time.time() - t0

        # The clone is complete. All ranks also learn of any earlier disk failure here.
        self._check_worker()

        # ── Warn on backpressure ──
        queue_depth = self._queue.qsize()
        if queue_depth > 1:
            logger.warning(
                "Async checkpoint backpressure: queue=%d at step %d",
                queue_depth, step,
            )

        # ── Enqueue for background thread ──
        self._queue.put((step, state))
        logger.info(
            "Checkpoint step %d: CPU clone %.2fs, queued for background save",
            step, clone_time,
        )
        return self.checkpoint_dir / f"step_{step:08d}.pt"

    def save_blocking(
        self,
        step: int,
        model: torch.nn.Module,
        muon_opt: torch.optim.Optimizer,
        adamw_opt: torch.optim.Optimizer,
        scheduler: Any,
        tokens_consumed: int = 0,
        data_state: Optional[dict[str, Any]] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> Optional[Path]:
        """SIGTERM path: synchronous save, no background thread."""
        return super().save(
            step, model, muon_opt, adamw_opt, scheduler,
            tokens_consumed, data_state, extra,
        )

    def _check_worker(self) -> None:
        """Collective at save and shutdown. A background error invalidates the save on every rank."""
        errors = [self._failure]
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.broadcast_object_list(errors, src=0)
        if errors[0] is not None:
            raise RuntimeError(errors[0])

    def _bg_worker(self) -> None:
        """Drain the queue even after failure so a producer cannot get stuck behind a dead worker."""
        while True:
            item = self._queue.get()
            if item is _SHUTDOWN:
                return
            if self._failure is None:
                try:
                    self._process_item(item)
                except Exception as exc:
                    self._failure = f"Async checkpoint step {item[0]} failed: {exc}"
                    logger.exception(self._failure)
            del item  # release the CPU snapshot while waiting for the next save

    def _persist_to_disk(self, src: Path, step: int) -> None:
        """Publish on disk before counting this step toward retention. Keep the scratch copy on failure."""
        dest = self.checkpoint_dir / src.name
        self._check_encoding(dest, step)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        try:
            shutil.copy2(str(src), str(tmp))
            tmp.rename(dest)
        except OSError as exc:
            message = f"Failed to persist step {step} to disk: {exc}. The new checkpoint is in scratch only."
            logger.error(message)
            self._failed_copy = (step, message)
            # A changed retention limit must not retire any durable copy on a failed publication.
            with self._rotation_lock:
                self._prune_files(self.shm_dir, self.keep_last_n, protect=step)
            return
        else:
            if self._failed_copy is not None and step >= self._failed_copy[0]:
                self._failed_copy = None
            logger.info("Checkpoint step %d: persisted to %s", step, dest)
        finally:
            tmp.unlink(missing_ok=True)
        self._cleanup_old(keep=self.keep_last_n)

    def _process_item(self, item: tuple[int, dict[str, Any]]) -> None:
        """Write checkpoint to SHM, optionally compress, then persist to disk."""
        step, state = item
        t0 = time.time()

        shm_path = self.shm_dir / f"step_{step:08d}.pt"
        shm_tmp = shm_path.with_suffix(".tmp")

        try:
            torch.save(state, shm_tmp)
            shm_tmp.rename(shm_path)
        finally:
            shm_tmp.unlink(missing_ok=True)

        save_time = time.time() - t0
        file_size = shm_path.stat().st_size

        # Backpressure: if queue is backing up, skip compression
        skip_compress = self._queue.qsize() > 2

        if self.compress and not skip_compress and self._check_zstd():
            t1 = time.time()
            zst_path = self.shm_dir / f"step_{step:08d}.pt.zst"
            try:
                subprocess.run(
                    ["zstd", "-3", "-T0", "-f", str(shm_path), "-o", str(zst_path)],
                    check=True, capture_output=True,
                )
                zst_size = zst_path.stat().st_size
                compress_time = time.time() - t1
                logger.info(
                    "Checkpoint step %d: %.0f MB → %.0f MB (%.0f%%) in SHM, "
                    "save=%.1fs compress=%.1fs",
                    step, file_size / 1e6, zst_size / 1e6,
                    100 * zst_size / file_size, save_time, compress_time,
                )
                shm_path.unlink()
                shm_path = zst_path
            except (subprocess.CalledProcessError, OSError) as e:
                logger.warning(
                    "Compression failed for step %d: %s. Keeping uncompressed.", step, e,
                )
                zst_path.unlink(missing_ok=True)
        else:
            if skip_compress and self.compress:
                logger.info(
                    "Checkpoint step %d: %.0f MB in SHM (backpressure, skipped compress), "
                    "save=%.1fs",
                    step, file_size / 1e6, save_time,
                )
            else:
                logger.info(
                    "Checkpoint step %d: %.0f MB in SHM, save=%.1fs",
                    step, file_size / 1e6, save_time,
                )

        self._persist_to_disk(shm_path, step)

    def _cleanup_old(self, keep: int = 5) -> None:
        """Count distinct, published steps across both encodings, including blocking stop saves."""
        if keep <= 0:
            return
        with self._rotation_lock:
            super()._cleanup_old(keep)
            protect = self._failed_copy[0] if self._failed_copy is not None else None
            self._prune_files(self.shm_dir, keep, protect)

    def shutdown(self) -> None:
        """Drain queued saves and report any error to all ranks before acknowledging a stop."""
        if self._worker is not None and self._worker.is_alive():
            try:
                self._queue.put(_SHUTDOWN, timeout=120)
            except Full:
                self._failure = self._failure or "Async checkpoint queue did not drain within timeout"
            else:
                self._worker.join(timeout=120)
                if self._worker.is_alive():
                    self._failure = self._failure or "Async checkpoint worker did not finish within timeout"
        # A later successful copy or blocking stop save can supersede a transient disk error.
        if self._failure is None and self._failed_copy is not None:
            step, message = self._failed_copy
            if not any(s > step for s, _ in checkpoint_files(self.checkpoint_dir)):
                self._failure = message
        self._check_worker()


_DCP_NAME = re.compile(r"^step_(\d{8})\.dcp$")


def _check_replacements(directory: Path) -> None:
    """A failed replacement can leave the only good generation under its backup name."""
    here = [p.name for p in directory.glob("step_*.dcp.old") if _DCP_NAME.fullmatch(p.stem)]
    backups = {name for names in _reports(here) for name in names}
    if backups:
        raise RuntimeError(f"Unresolved sharded checkpoint replacement: {sorted(backups)}. "
                           "Reconcile the complete generation on every replica before resuming.")


class ShardedCheckpointManager(CheckpointManager):
    """Checkpoints of an FSDP2-sharded run, as torch.distributed.checkpoint (DCP) directories.

    ``step_XXXXXXXX.dcp/`` holds the sharded model and both optimizers (every rank writes its own shards, so the
    checkpoint directory must be one filesystem all ranks see) plus the :attr:`META` file (step, tokens, scheduler, data
    position and the run's extras, written by rank 0). A save goes to ``<name>.tmp`` and is renamed only once every
    rank has finished, so an interrupted save is never mistaken for a checkpoint; a save of a step that is already on
    disk replaces it. Resume reshards on load, so the
    world size may change between save and resume.

    Node-local checkpoints (``group`` = the HSDP shard group, the ranks of one replica): each replica saves a complete
    copy of the model and optimizers over its own group into ``checkpoint_dir`` as its node sees it (a node-local path:
    the same string on every node, a different disk). DCP's dedup of replicated shards then never crosses replicas, so
    every node's directory alone restores the run; the group's first rank writes the META file and renames. Resume
    loads the newest step present on every node, over each node's own directory. A node that did not save (e.g. a new
    one after a world-size change) needs a copy of a checkpoint directory first.

    Replica-0 checkpoints (``group`` = the shard group, ``writer`` true on replica 0 only): replica 0 saves the complete
    copy over its group into ``checkpoint_dir`` and is the only one that writes anything; every replica resumes from
    that same directory. The other nodes then need only read access to it (e.g. a read-only mount of node 0's disk)."""

    META = "meta.pt"

    def __init__(
        self,
        checkpoint_dir: str | Path,
        rank: int = 0,
        keep_last_n: int = 5,
        group: Optional[Any] = None,
        writer: bool = True,
    ) -> None:
        self.group = group
        self.writer = writer
        self.leader = writer and ((dist.get_rank(group) == 0) if group is not None else rank == 0)
        super().__init__(checkpoint_dir, rank=rank, keep_last_n=keep_last_n)  # rank 0 is always in replica 0
        if self.leader:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        step: int,
        model: torch.nn.Module,
        muon_opt: torch.optim.Optimizer,
        adamw_opt: torch.optim.Optimizer,
        scheduler: Any,
        tokens_consumed: int = 0,
        data_state: Optional[dict[str, Any]] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> Optional[Path]:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict

        require_finite_params(model, f"sharded checkpoint step {step}")
        path = self.checkpoint_dir / f"step_{step:08d}.dcp"
        _check_replacements(self.checkpoint_dir)
        occupied = _reports(path.exists())
        replacing = all(occupied)
        if any(occupied) and not replacing:
            raise RuntimeError(f"Sharded checkpoint {path.name} already exists on only some replicas. "
                               "Reconcile the saved generations before retrying this step.")
        if replacing and path not in self._common_steps():
            raise RuntimeError(f"Cannot replace an incomplete sharded checkpoint: {path}")
        generation = _reports(uuid.uuid4().hex if self.rank == 0 else None)[0]
        tmp = path.with_name(path.name + ".tmp")
        with _publication("Sharded checkpoint setup"):
            if self.leader and tmp.exists():
                shutil.rmtree(tmp)  # an earlier interrupted save of this very step
        t0 = time.time()
        with _publication("Sharded checkpoint write"):
            if self.writer:
                raw = _unwrap(model)
                msd, osd = get_state_dict(raw, _stateful(muon_opt, adamw_opt))
                try:
                    dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(tmp), process_group=self.group)
                except dcp.CheckpointException as exc:
                    # This exception derives directly from BaseException. Inform the non-writing replicas too.
                    raise RuntimeError(str(exc)) from exc
            if self.leader:
                meta: dict[str, Any] = {
                    "step": step,
                    "tokens_consumed": tokens_consumed,
                    "scheduler": _scheduler_state(scheduler),
                    "ns_coefficients": getattr(muon_opt, "_ns_coefficients", None),
                    "world_size": dist.get_world_size() if dist.is_initialized() else 1,
                    "generation_id": generation,
                }
                if data_state is not None:
                    meta["data"] = data_state
                if extra is not None:
                    meta.update(extra)
                _add_model_record(meta, _unwrap(model))
                torch.save(meta, tmp / self.META)
        self._publish(tmp, path, replacing)
        if self.leader:
            logger.info("Sharded checkpoint saved: %s (%.1fs)", path, time.time() - t0)
        if self.keep_last_n > 0:
            published = self._common_steps()
            if path not in published:
                raise RuntimeError(f"Sharded checkpoint {path.name} is missing after publication")
            if self.leader:
                self._retire_common([p for p in published if p.name <= path.name], self.keep_last_n)
        _barrier()
        return path if self.leader else None

    def save_blocking(self, **kwargs: Any) -> Optional[Path]:
        return self.save(**kwargs)

    def _publish(self, tmp: Path, path: Path, replacing: bool) -> None:
        """Keep the prior generation until all replicas can see the replacement.

        Live peers roll back together on an I/O error. A crash during the
        exchange leaves a visible backup marker that blocks an unsafe relaunch.
        """
        old = path.with_name(path.name + ".old")
        try:
            if replacing:
                with _publication("Sharded checkpoint backup"):
                    if self.leader:
                        path.rename(old)
            with _publication("Sharded checkpoint rename"):
                if self.leader:
                    tmp.rename(path)
            with _publication("Sharded checkpoint visibility"):
                if not (path / self.META).is_file() or not (path / ".metadata").is_file():
                    raise RuntimeError(f"Missing metadata after publication of {path.name}")
        except Exception:
            if replacing:
                with _publication("Sharded checkpoint rollback"):
                    if self.leader and old.exists():
                        if path.exists():
                            path.rename(tmp)
                        old.rename(path)
            raise
        if replacing:
            with _publication("Sharded checkpoint backup retirement"):
                if self.leader:
                    shutil.rmtree(old)

    def _common_steps(self) -> list[Path]:
        """Complete steps available on every replica, in step order. A partial publish cannot evict a shared step."""
        _check_replacements(self.checkpoint_dir)
        candidates = sorted(d for d in self.checkpoint_dir.glob("step_*.dcp") if _DCP_NAME.match(d.name))
        found = [d for d in candidates if (d / self.META).is_file() and (d / ".metadata").is_file()]
        mine = {d.name for d in found}
        partial = [d.name for d in candidates if d.name not in mine]
        reports = _reports((sorted(mine), partial))
        incomplete = sorted({name for _, errors in reports for name in errors})
        if incomplete:
            raise RuntimeError(f"Sharded checkpoint directories are missing metadata: {incomplete}")
        everyone = [names for names, _ in reports]
        common = set(mine).intersection(*[set(e) for e in everyone])
        if not common and any(everyone):
            raise RuntimeError("Distributed checkpoints exist but have no common step across replicas. "
                               "Restore one complete step on every node before resuming.")
        if common != mine:
            logger.warning("Node-local checkpoints differ across nodes. Newest common step: %s", max(common))
        return [d for d in found if d.name in common]

    def latest(self) -> Optional[Path]:
        """Newest complete sharded checkpoint present on all nodes, or None for a fresh run."""
        steps = self._common_steps()
        return steps[-1] if steps else None

    def load_latest(
        self,
        model: torch.nn.Module,
        muon_opt: torch.optim.Optimizer,
        adamw_opt: torch.optim.Optimizer,
        device: torch.device,
    ) -> Optional[dict[str, Any]]:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

        latest = self.latest()
        expected = int(latest.stem.removeprefix("step_")) if latest else -1
        plain = max((s for s, _ in checkpoint_files(self.checkpoint_dir)), default=-1)
        newest = max(_reports(plain))
        if newest >= 0 and newest >= expected:
            raise RuntimeError(f"{self.checkpoint_dir} has an unsharded checkpoint at step {newest}. "
                               "An FSDP2 run resumes only from step_*.dcp.")
        if latest is None:
            return None
        logger.info("Loading sharded checkpoint: %s", latest)
        meta = torch.load(latest / self.META, map_location="cpu", weights_only=False)
        versions = _reports((meta.get("step"), meta.get("tokens_consumed"), meta.get("generation_id")))
        if len(set(versions)) != 1 or versions[0][0] != expected:
            raise ValueError(f"{latest.name} has inconsistent checkpoint metadata across replicas: {versions}")
        raw = _unwrap(model)
        _check_resume_record(raw, meta, sharded=True)
        optimizers = _stateful(muon_opt, adamw_opt)
        msd, osd = get_state_dict(raw, optimizers)
        # get_state_dict gives a fresh optimizer state for every trainable parameter; a parameter that had no gradient
        # before the save had none, and is loaded without it.
        unsaved = _drop_unsaved_optim_state(osd, latest)
        state = {"model": msd, "optim": osd}
        dcp.load(state, checkpoint_id=str(latest), process_group=self.group)
        set_state_dict(raw, optimizers, model_state_dict=state["model"], optim_state_dict=state["optim"],
                       options=StateDictOptions(strict=not unsaved))
        if unsaved:
            params = dict(raw.named_parameters(remove_duplicate=False))
            for fqn in unsaved:
                param = params.get(fqn)
                for opt in optimizers if param is not None else ():
                    opt.state.pop(param, None)
            logger.info("%d parameters had no optimizer state at the save and resume without it", len(unsaved))
        ns = meta.get("ns_coefficients")
        if ns is not None and getattr(muon_opt, "_ns_coefficients", ns) != ns:
            logger.warning("Muon ns_coefficients mismatch: checkpoint has %r, CLI has %r. Using the checkpoint's.",
                           ns, muon_opt._ns_coefficients)
            muon_opt._ns_coefficients = ns
        logger.info("Resumed from step %d (%.2fB tokens; saved at world size %s)", meta["step"],
                    meta.get("tokens_consumed", 0) / 1e9, meta.get("world_size"))
        return meta

    def _retire_common(self, found: list[Path], keep: int) -> None:
        """Only retire checkpoint directories acknowledged by all replicas."""
        for old in found[:-keep]:
            if old.parent != self.checkpoint_dir or not old.is_dir() or not (old / ".metadata").exists():
                logger.warning("Not removing %s: not a complete sharded checkpoint", old)
                continue
            try:
                shutil.rmtree(old)
            except OSError as e:
                logger.warning("Failed to remove %s: %s", old, e)


def _stateful(*optimizers: Any) -> list[torch.optim.Optimizer]:
    """The optimizers a sharded checkpoint holds: the ``torch.optim.Optimizer`` ones. The ``--adamw_only`` Muon
    stand-in is not one and has no state, so it is left out."""
    return [o for o in optimizers if isinstance(o, torch.optim.Optimizer)]


def _drop_unsaved_optim_state(osd: dict[str, Any], checkpoint: Path) -> set[str]:
    """Remove from ``osd`` (a ``get_state_dict`` optimizer state dict, keyed by parameter name) the parameters whose
    state the DCP checkpoint does not hold, and return their names."""
    from torch.distributed.checkpoint import FileSystemReader

    saved = FileSystemReader(str(checkpoint)).read_metadata().state_dict_metadata
    state = osd.get("state", {})
    unsaved = {fqn for fqn, entries in state.items()
               if isinstance(fqn, str) and not any(f"optim.state.{fqn}.{k}" in saved for k in entries)}
    for fqn in unsaved:
        del state[fqn]
    return unsaved


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    raw = model.module if hasattr(model, "module") else model
    return getattr(raw, "_orig_mod", raw)


def _barrier() -> None:
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()
