"""Bind a consumed training cursor to its input order, independently of file location and rank.

One checkpoint carries the same position for all data ranks. Check the partition count and shuffle,
never the rank number. The stream digest comes from curation. The bounded sample also works on
unlabelled files and detects some same-size changes, but cannot replace full verification at staging.
"""
from __future__ import annotations

import hashlib
import logging
import math
from typing import Any, Literal

import numpy as np
import torch.distributed as dist

from kotodama.data.curation.manifest import fingerprint
from kotodama.data.dataset import _LOADER_SALT, MixedTokenDataset, RandomTokenDataset, TokenizedDataset
from kotodama.data.provenance import StreamPolicy

logger = logging.getLogger(__name__)

Dataset = TokenizedDataset | MixedTokenDataset | RandomTokenDataset
MixPolicy = Literal["require_same", "restart"]
Record = dict[str, Any]


def _file(data: np.ndarray, policy: StreamPolicy) -> Record:
    # Hash complete small inputs and at most 64 KiB across a large one. All reads use the existing mapping.
    raw = memoryview(data).cast("B")
    digest = hashlib.sha256()
    if len(raw) <= 65536:
        digest.update(raw)
    else:
        for i in range(16):
            start = (len(raw) - 4096) * i // 15
            digest.update(raw[start:start + 4096])
    return {"bytes": len(raw), "sample_sha256": digest.hexdigest(), "stream_sha256": policy.stream_sha256,
            "tokenizer_file_sha256": policy.file_sha256, "backend": policy.backend, "eos_id": policy.eos_id}


def _partition(ds: TokenizedDataset) -> Record:
    sub = None
    if ds.substitution is not None:
        name, policy = ds.substitution
        assert ds._sub_mask is not None and ds._sub_data is not None
        sub = {"source": name, "mask_sha256": hashlib.sha256(ds._sub_mask).hexdigest(),
               "replacement": _file(ds._sub_data, policy)}
    return {"input": _file(ds.data, ds.policy), "substitution": sub, "seed": ds.seed, "salt": _LOADER_SALT,
            "dp_size": ds.world_size, "seq_len": ds.seq_len, "doc_masking": ds.doc_masking}


def order_record(dataset: Dataset) -> Record | None:
    """Construct once, before starting prefetch. Random test data has no file cursor."""
    if isinstance(dataset, RandomTokenDataset):
        return None
    record: Record = {"version": 1, "primary": None, "secondary": None, "mix": None}
    if isinstance(dataset, MixedTokenDataset):
        record.update(primary=_partition(dataset.primary), secondary=_partition(dataset.secondary),
                      mix={"fraction": dataset.fraction,
                           "window": list(dataset.window) if dataset.window is not None else None})
    else:
        record["primary"] = _partition(dataset)
    return record


def check_shared(record: Record | None) -> None:
    """One global cursor requires identical input records, including all data and tensor parallel peers."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    local = fingerprint(record)
    received: list[tuple[int, str] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(received, (dist.get_rank(), local))
    if any(item != (rank, local) for rank, item in enumerate(received)):
        raise RuntimeError("Training ranks did not agree on the input order and mix policy")


def training_state(consumed: Record | None, record: Record | None,
                   forks: tuple[Record, ...] = ()) -> Record | None:
    """Attach the static record to the consumer's cursor without consulting the running producer."""
    if record is None:
        return consumed
    if not isinstance(consumed, dict):
        raise ValueError("Refusing to checkpoint a file stream without a consumed cursor")
    data = {**consumed, "stream_record": record}
    if forks:
        data["forks"] = list(forks)
    return data


def _cursor(state: Record, capacity: int) -> None:
    if (not isinstance(state, dict) or type(state.get("position")) is not int or
            type(state.get("epoch")) is not int or not 0 <= state["position"] <= capacity or state["epoch"] < 0):
        raise ValueError("Cannot resume with an invalid data cursor")


def _validate_mix(mix: Record) -> None:
    if not isinstance(mix, dict) or set(mix) != {"fraction", "window"}:
        raise ValueError("Cannot resume with an incomplete mix policy")
    fraction, window = mix["fraction"], mix["window"]
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Cannot resume with an invalid mix fraction")
    if window is not None and not (isinstance(window, list) and len(window) == 2 and
                                   all(type(x) is int for x in window) and 0 <= window[0] < window[1]):
        raise ValueError("Cannot resume with an invalid mix window")


def _record(state: Record) -> Record:
    old = state.get("stream_record")
    mixed = "primary" in state
    if (not isinstance(old, dict) or type(old.get("version")) is not int or old["version"] != 1 or
            set(old) != {"version", "primary", "secondary", "mix"} or not isinstance(old["primary"], dict) or
            mixed != (old["secondary"] is not None) or mixed != (old["mix"] is not None)):
        raise ValueError("Cannot resume from an unknown or inconsistent stream record")
    if mixed:
        _validate_mix(old["mix"])
    return old


def _counters(state: Record, legacy: bool) -> None:
    n, secondary = state.get("n_total"), state.get("n_secondary")
    window = state.get("n_window", n if legacy else None)
    if not all(type(v) is int for v in (n, secondary, window)) or not 0 <= secondary <= window <= n:
        raise ValueError("Cannot resume with invalid mix counters")


def restore_position(dataset: Dataset, state: Record, record: Record | None, policy: MixPolicy) -> None:
    """Resume a compatible cursor. A deliberate mix change starts its own accounting at this point.

    A following restart with the same recipe keeps the new counters, even if its launch flags still
    include the fork option. Introducing a secondary stream to a plain cursor already starts fresh.
    """
    if policy not in ("require_same", "restart"):
        raise ValueError(f"Unknown resume mix policy {policy!r}")
    if not isinstance(state, dict):
        raise ValueError("Cannot resume from malformed data state")
    mixed = "primary" in state
    legacy = "stream_record" not in state
    restart = False
    if not legacy:
        old = _record(state)
        if record is not None and old["primary"].get("dp_size") != record["primary"]["dp_size"]:
            raise ValueError(f"Cannot resume the primary partition from dp_size={old['primary'].get('dp_size')} "
                             f"at dp_size={record['primary']['dp_size']}. The saved cursor needs the original "
                             "number of data-parallel ranks.")
        if record is None or old["primary"] != record["primary"]:
            raise ValueError("Cannot resume with a different primary input, partition or data order")
        if mixed:
            if old["secondary"] != record["secondary"]:
                raise ValueError("Cannot resume with a missing or different secondary stream")
            if old["mix"] != record["mix"]:
                if policy != "restart":
                    raise ValueError("Changed mix fraction or window on resume. Use --resume_mix_policy restart "
                                     "to keep both file cursors and start the requested policy at the fork.")
                restart = True
    elif record is not None:
        logger.warning("Checkpoint has no stream record. Input order and mix policy are unverified on resume.")
        restart = mixed and policy == "restart"

    if mixed:
        if not isinstance(dataset, MixedTokenDataset):
            raise ValueError("Cannot resume a mixed cursor without a secondary stream")
        _cursor(state["primary"], len(dataset.primary))
        _cursor(state.get("secondary"), len(dataset.secondary))
        _counters(state, legacy)
        if restart:
            state = {**state, "n_total": 0, "n_secondary": 0, "n_window": 0}
            logger.info("Continuing both file cursors with fresh mix counters at resume")
    elif isinstance(dataset, (TokenizedDataset, MixedTokenDataset)):
        _cursor(state, len(dataset.primary if isinstance(dataset, MixedTokenDataset) else dataset))
    dataset.load_state_dict(state)


def _validate_position(state: Record, token_delta: int) -> Record:
    """Validate the cursor against its original partitions, before any fresh partition is selected."""
    from kotodama.data.provenance import BYTES_PER_TOKEN

    order = _record(state)
    total = 0
    for slot in ("primary", "secondary"):
        part = order[slot]
        if part is None:
            continue
        keys = {"input", "substitution", "seed", "salt", "dp_size", "seq_len", "doc_masking"}
        if (not isinstance(part, dict) or set(part) != keys or not isinstance(part["input"], dict)
                or not isinstance(part["input"].get("sample_sha256"), str)):
            raise ValueError("Malformed parent stream partition")
        n, world, seq = part["input"].get("bytes"), part.get("dp_size"), part.get("seq_len")
        if (not all(type(k) is int and k > 0 for k in (n, world, seq))
                or n % BYTES_PER_TOKEN or n < BYTES_PER_TOKEN * world * seq):
            raise ValueError("Invalid parent stream or partition size")
        position = state.get(slot) if "primary" in state else state
        if not isinstance(position, dict):
            raise ValueError("Missing parent stream cursor")
        capacity = n // (BYTES_PER_TOKEN * world * seq)
        _cursor(position, capacity)
        total += (position["epoch"] * capacity + position["position"]) * world * seq
    if total != token_delta:
        raise ValueError(f"Data cursors cover {total} tokens since the last fork, expected {token_delta}")
    if "primary" in state:
        _counters(state, False)
        n = state["n_total"]
        opening = order["mix"]["window"]
        window = n if opening is None else max(0, min(n, opening[1]) - opening[0])
        if state["n_window"] != window or state["n_secondary"] != math.ceil(order["mix"]["fraction"] * window):
            raise ValueError("Mix counters do not match the recorded fraction and window")
    return order


def _history(state: Record, step: int, tokens: int) -> tuple[Record, ...]:
    events = state.get("forks", [])
    if not isinstance(events, list):
        raise ValueError("Invalid data fork history")
    last, base = -1, 0
    for entry in events:
        if (not isinstance(entry, dict) or type(entry.get("step")) is not int
                or not last < entry["step"] < step or type(entry.get("tokens_consumed")) is not int
                or not base < entry["tokens_consumed"] < tokens or not isinstance(entry.get("parent_data"), dict)
                or not isinstance(entry.get("initial_order"), str) or len(entry["initial_order"]) != 64
                or any(c not in "0123456789abcdef" for c in entry["initial_order"])):
            raise ValueError("Invalid data fork history entry")
        _validate_position(entry["parent_data"], entry["tokens_consumed"] - base)
        last, base = entry["step"], entry["tokens_consumed"]
    return tuple(events)


def restore_training_data(dataset: Dataset, checkpoint: Record | None, record: Record | None,
                          policy: MixPolicy, fork_step: int | None) -> tuple[Record, ...]:
    """Restore the consumed cursor, or begin a new file order exactly at the specified parent checkpoint.

    The parent must have a stream record. Its saved step is zero-based. A later checkpoint of the child
    resumes its own cursor even if the launcher still names the parent step. The data history is separate
    from the cursor so a prefetcher cannot rewind it or copy it into a nested parent.
    """
    if fork_step is not None and (type(fork_step) is not int or fork_step < 0 or policy != "require_same"):
        raise ValueError("A data fork needs a nonnegative step and the default mix resume policy")
    if checkpoint is None or "data" not in checkpoint:
        if fork_step is not None:
            raise ValueError("A data fork requires a full checkpoint with a data cursor")
        return ()
    state = checkpoint["data"]
    if not isinstance(state, dict):
        raise ValueError("Invalid checkpoint data state")
    step = checkpoint["step"]
    tokens = checkpoint.get("tokens_consumed", 0)
    if type(step) is not int or step < 0 or type(tokens) is not int or tokens < 0:
        raise ValueError("Invalid step or token count on data resume")
    forks = _history(state, step, tokens)
    if fork_step is not None or forks:
        if "tokens_consumed" not in checkpoint or tokens <= 0:
            raise ValueError("A data fork needs a positive cumulative token count")
        old = _validate_position(state, tokens - (forks[-1]["tokens_consumed"] if forks else 0))
    if fork_step is None or (forks and forks[-1]["step"] == fork_step):
        if forks and policy == "require_same" and record and old["secondary"] != record["secondary"]:
            raise ValueError("Cannot resume a data fork with a different secondary stream")
        restore_position(dataset, state, record, policy)
        return forks
    if step != fork_step:
        raise ValueError(f"Expected a data fork at checkpoint step {fork_step}, found step {step}")
    if record is None or not isinstance(dataset, (TokenizedDataset, MixedTokenDataset)):
        raise ValueError("A data fork requires file-backed inputs")
    for key in ("dp_size", "seq_len", "doc_masking"):
        if old["primary"].get(key) != record["primary"][key]:
            raise ValueError(f"A data fork cannot change {key}")
    for key in ("tokenizer_file_sha256", "backend", "eos_id"):
        a, b = old["primary"]["input"].get(key), record["primary"]["input"].get(key)
        if a is not None and b is not None and a != b:
            raise ValueError(f"A data fork cannot change {key}")
    event = {"step": step, "tokens_consumed": tokens, "initial_order": fingerprint(record),
             "parent_data": {k: v for k, v in state.items() if k != "forks"}}
    zero = {"epoch": 0, "position": 0}
    if isinstance(dataset, MixedTokenDataset):
        dataset.load_state_dict({"primary": zero, "secondary": zero, "n_total": 0, "n_window": 0, "n_secondary": 0})
    else:
        dataset.load_state_dict(zero)
    logger.info("Starting the requested data order after step %d, preserving %d training tokens", step, tokens)
    return (*forks, event)
