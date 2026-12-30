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


def training_state(consumed: Record | None, record: Record | None) -> Record | None:
    """Attach the static record to the consumer's cursor without consulting the running producer."""
    if record is None:
        return consumed
    if not isinstance(consumed, dict):
        raise ValueError("Refusing to checkpoint a file stream without a consumed cursor")
    return {**consumed, "stream_record": record}


def _cursor(state: Record, stream: TokenizedDataset) -> None:
    if (not isinstance(state, dict) or type(state.get("position")) is not int or
            type(state.get("epoch")) is not int or not 0 <= state["position"] <= len(stream) or state["epoch"] < 0):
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
        old = state["stream_record"]
        if (not isinstance(old, dict) or type(old.get("version")) is not int or old["version"] != 1 or
                set(old) != {"version", "primary", "secondary", "mix"} or
                mixed != (old["secondary"] is not None) or mixed != (old["mix"] is not None)):
            raise ValueError("Cannot resume from an unknown or inconsistent stream record")
        if record is None or old["primary"] != record["primary"]:
            raise ValueError("Cannot resume with a different primary input, partition or data order")
        if mixed:
            if old["secondary"] != record["secondary"]:
                raise ValueError("Cannot resume with a missing or different secondary stream")
            _validate_mix(old["mix"])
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
        _cursor(state["primary"], dataset.primary)
        _cursor(state.get("secondary"), dataset.secondary)
        n, secondary = state.get("n_total"), state.get("n_secondary")
        window = state.get("n_window", n if legacy else None)
        if not all(type(v) is int for v in (n, secondary, window)) or not 0 <= secondary <= window <= n:
            raise ValueError("Cannot resume with invalid mix counters")
        if restart:
            state = {**state, "n_total": 0, "n_secondary": 0, "n_window": 0}
            logger.info("Continuing both file cursors with fresh mix counters at resume")
    elif isinstance(dataset, (TokenizedDataset, MixedTokenDataset)):
        _cursor(state, dataset.primary if isinstance(dataset, MixedTokenDataset) else dataset)
    dataset.load_state_dict(state)
