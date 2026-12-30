"""Task summaries and optional per-document likelihood evidence for the lm-eval launchers.

The harness owns task scoring. These records store its binary accuracy metrics, hashes of the
ordered requests and actual token windows, and counts of trimmed contexts. They omit text and
token IDs. A paired comparison must check task versions, shot counts, all item IDs and coverage.
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import is_dataclass
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

ITEM_FILE = "accuracy-items.json"
logger = logging.getLogger(__name__)


def add_accuracy_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--accuracy-items", action="store_true",
        help="Record binary acc and acc_norm by document for likelihood tasks. Stores hashes and "
             "counts only alongside scores. Requires memory for harness samples and reads all weights.",
    )


def item_version() -> str:
    return version("lm-eval")


def publish_results(path: Path, results: dict, *, overwrite: bool = False) -> None:
    """Publish complete JSON without replacing an earlier result unless requested."""
    if not results:
        raise ValueError("No results to publish")
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
            staged = Path(file.name)
            json.dump(results, file, indent=2, default=str, allow_nan=False)
        if overwrite:
            staged.replace(path)
        else:
            os.link(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def stable_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def weight_fingerprint(model: torch.nn.Module) -> dict[str, Any]:
    """sha256 over every parameter's bytes (name-sorted) plus summary stats."""
    import torch

    h = hashlib.sha256()
    total = 0.0
    total_abs = 0.0
    with torch.no_grad():
        for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            flat = p.detach().reshape(-1)
            h.update(name.encode())
            h.update(flat.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            total += flat.sum(dtype=torch.float64).item()
            total_abs += flat.abs().sum(dtype=torch.float64).item()
    return {"sha256": h.hexdigest(), "sum": total, "abs_sum": total_abs}


class AccuracyItems:
    """Join per-document outcomes to the requests that reached the likelihood scorer."""

    def __init__(self) -> None:
        self._requests: dict[str, tuple[str, int]] = {}
        self._settings: str | None = None

    def attach(self, lm: Any) -> None:
        """Pin model settings for sharded runs, including forward choices that have no tensor."""
        from kotodama import ckpt

        model = getattr(lm.model, "_orig_mod", lm.model)
        config = model.config
        if is_dataclass(config):
            key = ckpt.config_digest(config)
        elif hasattr(config, "to_dict"):
            key = stable_hash(config.to_dict())
        else:
            key = stable_hash(vars(config))
        tok = lm.tokenizer
        backend = getattr(tok, "backend_tokenizer", None)
        if backend is not None:
            vocab = stable_hash(backend.to_str())
        elif hasattr(tok, "get_vocab"):
            vocab = stable_hash(tok.get_vocab())
        else:
            vocab = None
        self._settings = stable_hash((key, type(tok).__module__, type(tok).__qualname__, vocab,
                                      tok.eos_token_id, tok.pad_token_id))
        lm.observe_request = self.observe

    def observe(self, strings: tuple[str, str], context: list[int], answer: list[int], trimmed: int) -> None:
        if len(strings) != 2 or not all(isinstance(s, str) for s in strings):
            raise ValueError("Item scores require a pair of text arguments")
        key = stable_hash(strings)
        value = (stable_hash((context, answer)), trimmed)
        if self._requests.setdefault(key, value) != value:
            raise ValueError("A repeated likelihood request produced different tokens")

    def _row(self, sample: dict, metrics: list[str]) -> dict:
        idx = sample.get("doc_id")
        args = sample.get("arguments")
        if (type(idx) is not int or idx < 0 or sample.get("filter") != "none"
                or not isinstance(args, (list, tuple)) or not args):
            raise ValueError("Expected a numbered document with default-filter likelihood requests")
        source, target = (sample.get(k) for k in ("doc_hash", "target_hash"))
        if not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in (source, target)):
            raise ValueError("Missing document or target hash")
        try:
            seen = [self._requests[stable_hash(pair)] for pair in args]
        except KeyError as exc:
            raise ValueError("Item has an unobserved likelihood request") from exc
        item = {"doc_id": idx, "id": stable_hash((source, target, args)), "document": source,
                "token_sha256": stable_hash(seen), "requests": len(seen),
                "trimmed": sum(count > 0 for _, count in seen)}
        for metric in metrics:
            score = sample.get(metric)
            if score not in (0, 1):
                raise ValueError(f"Expected binary {metric} for document {idx}")
            item[metric] = int(score)
        return item

    def build(self, evaluation: dict, harness: str, model_sha256: str, window: int) -> dict:
        tables = {}
        skipped = []
        for task, summary in evaluation["results"].items():
            metrics = [k for k in ("acc", "acc_norm") if k + ",none" in summary]
            if not metrics or task in evaluation.get("group_subtasks", {}):
                skipped.append(task)
                continue
            samples = evaluation.get("samples", {}).get(task)
            count = evaluation.get("n-samples", {}).get(task, {})
            shots = evaluation.get("n-shot", {}).get(task)
            if (not samples or len(samples) != count.get("effective") or type(shots) is not int
                    or shots < 0 or task not in evaluation.get("versions", {})
                    or type(count.get("original")) is not int or count["original"] < len(samples)):
                raise ValueError(f"Missing samples, task version, shots or coverage for {task}")
            items = sorted((self._row(s, metrics) for s in samples), key=lambda r: r["doc_id"])
            ids = {row["doc_id"] for row in items}
            if len(ids) != len(items) or max(ids) >= count["original"]:
                raise ValueError(f"Repeated or out-of-range document in {task}")
            for metric in metrics:
                measured = sum(r[metric] for r in items) / len(items)
                if not math.isclose(measured, float(summary[metric + ",none"]), rel_tol=0, abs_tol=1e-7):
                    raise ValueError(f"Item scores disagree with {task} {metric}")
            tables[task] = {"version": evaluation["versions"][task], "shots": shots, "n": len(items),
                            "original": count["original"], "items": items}
        if skipped:
            logger.info("Tasks without individual default-filter accuracy: %s", skipped)
        if not tables:
            raise ValueError("No individual accuracy outcomes to record")
        return _record(evaluation["results"], tables, skipped, harness, model_sha256, window, self._settings)

    @staticmethod
    def check_output(folder: Path, *, overwrite: bool) -> None:
        target = folder / ITEM_FILE
        if not overwrite and target.exists():
            raise FileExistsError(f"Choose a fresh results directory to preserve {target}")

    @staticmethod
    def write(folder: Path, record: dict, *, overwrite: bool = False) -> None:
        publish_results(folder / ITEM_FILE, record, overwrite=overwrite)


def _record(summary: dict, tasks: dict, skipped: list[str], harness: str, model: str, window: int,
            settings: str | None) -> dict:
    if set(tasks).intersection(skipped) or set(tasks).union(skipped) != summary.keys():
        raise ValueError("Accuracy records disagree with task coverage")
    record = {"version": 1, "harness": harness, "window": window, "weights_sha256": model,
              "settings_sha256": settings,
              "summary_sha256": stable_hash(summary), "tasks": tasks, "skipped": sorted(skipped)}
    return {**record, "record_sha256": stable_hash(record)}


def load_accuracy(path: Path, summary: dict) -> dict:
    """Require an intact companion to the exact task summary supplied."""
    data = json.loads(path.read_text())
    if (not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("tasks"), dict)
            or not isinstance(data.get("skipped"), list)
            or any(k not in data for k in ("weights_sha256", "harness", "window", "settings_sha256"))):
        raise ValueError(f"Invalid accuracy record at {path}")
    expected = _record(summary, data["tasks"], data["skipped"], data["harness"],
                       data["weights_sha256"], data["window"], data["settings_sha256"])
    if data != expected:
        raise ValueError(f"Accuracy record differs from its summary or recorded digest at {path}")
    return data


def merge_accuracy(sources: list[tuple[Path, dict]], summary: dict) -> dict | None:
    """Combine complete item records only when all shards used the same weights and scorer."""
    if not any(path.exists() for path, _ in sources):
        return None
    tables = {}
    skipped = []
    reference = None
    for path, totals in sources:
        part = load_accuracy(path, totals)
        identity = (part["harness"], part["weights_sha256"], part["window"], part["settings_sha256"])
        if reference is not None and reference != identity:
            raise ValueError(f"Shards disagree on the scorer, model settings, weights or window at {path}")
        reference = identity
        if set(tables).intersection(part["tasks"]):
            raise ValueError("Repeated accuracy task across shards")
        tables.update(part["tasks"])
        skipped.extend(part["skipped"])
    if reference is None:
        raise ValueError("Missing shard identities")
    return _record(summary, tables, skipped, *reference)
