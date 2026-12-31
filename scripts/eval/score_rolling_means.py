"""Score the binding suite on rolling means of a run's scheduled weight snapshots.

In-loop accuracy on live weights wobbles at a constant learning rate. A mean of the last ``--k`` snapshots before each
milestone (``python -m kotodama.ckpt average``) removes most of that wobble, and the full binding suite gives the
read its statistical power. The script reads the run's ``weights/`` directory, plans one mean per milestone (every
``--every`` tokens), and for each milestone not yet scored writes the mean, scores it, and deletes the mean.
A milestone whose window crosses a learning-rate phase or a training-lineage break is skipped with a reason:
``average`` refuses those means.

Run it as a one-GPU job beside a training run, again whenever new snapshots have landed. Scored milestones are
recorded in ``<out>/rolling-means.json`` and skipped on later passes.

    python scripts/eval/score_rolling_means.py --run_dir RUN --every 10B --k 5 --name RUN \
        --prompts_dir PROMPTS --out OUT [--batteries all] [--dry_run]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Snapshot:
    path: str
    step: int
    tokens: int
    phase: str | None


def parse_tokens(text: str) -> int:
    """``10B``, ``250M`` or a plain integer token count."""
    scale = {"K": 10**3, "M": 10**6, "B": 10**9, "T": 10**12}
    t = text.strip().upper()
    value = float(t[:-1]) * scale[t[-1]] if t and t[-1] in scale else float(t)
    if value <= 0:
        raise ValueError(f"Token count must be positive, got {text!r}")
    return int(value)


def index_snapshots(weights_dir: Path) -> list[Snapshot]:
    """Every scheduled snapshot with its step, tokens and phase, read without loading the weights."""
    from kotodama import ckpt

    out = []
    for path in sorted(weights_dir.glob("step_*.pt")):
        payload = ckpt.load(path, mmap_weights=True)
        meta = payload.get("snapshot") or {}
        out.append(Snapshot(str(path), int(payload["step"]), int(payload["tokens_consumed"]), meta.get("phase")))
    out.sort(key=lambda s: s.step)
    return out


def plan(snapshots: list[Snapshot], every: int, k: int) -> list[tuple[int, list[Snapshot] | None, str]]:
    """For each milestone up to the newest snapshot: the ``k`` latest snapshots at or before it, or a skip reason."""
    if k < 2:
        raise ValueError("A rolling mean needs k >= 2 snapshots")
    if not snapshots:
        return []
    out: list[tuple[int, list[Snapshot] | None, str]] = []
    milestone = every
    while milestone <= snapshots[-1].tokens:
        upto = [s for s in snapshots if s.tokens <= milestone]
        window = upto[-k:]
        if len(window) < k:
            out.append((milestone, None, f"only {len(window)} snapshots by this milestone"))
        elif len({s.phase for s in window}) > 1:
            out.append((milestone, None, f"window crosses phases {sorted(str(s.phase) for s in window)}"))
        else:
            out.append((milestone, window, "ok"))
        milestone += every
    return out


def label(tokens: int) -> str:
    return f"{tokens / 1e9:g}B"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run_dir", type=Path, required=True, help="the training run's --checkpoint_dir")
    ap.add_argument("--every", required=True, help="milestone spacing in tokens, e.g. 10B")
    ap.add_argument("--k", type=int, default=5, help="snapshots per mean")
    ap.add_argument("--name", required=True, help="score-name prefix")
    ap.add_argument("--prompts_dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batteries", default="all")
    ap.add_argument("--koto_query", default="", help="extra koto: spec query, e.g. 'size=1b-tsumugi&bounds=0,1,7'")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args(argv)

    every = parse_tokens(args.every)
    snaps = index_snapshots(args.run_dir / "weights")
    record_path = args.out / "rolling-means.json"
    done: dict[str, dict] = json.loads(record_path.read_text()) if record_path.exists() else {}
    todo = []
    for milestone, window, why in plan(snaps, every, args.k):
        name = f"{args.name}-mean{args.k}-{label(milestone)}"
        if name in done:
            continue
        if window is None:
            print(f"skip {name}: {why}", flush=True)
            continue
        todo.append((name, milestone, window))
    print(f"{len(snaps)} snapshots, {len(todo)} means to score", flush=True)
    for name, milestone, window in todo:
        print(f"{name}: steps {[s.step for s in window]}", flush=True)
    if args.dry_run or not todo:
        return 0

    from kotodama import ckpt

    args.out.mkdir(parents=True, exist_ok=True)
    for name, milestone, window in todo:
        mean = args.out / f".{name}.pt"
        if mean.exists():
            raise FileExistsError(f"{mean} is left from an interrupted pass; remove it after checking")
        try:
            ckpt.average([s.path for s in window], mean)
        except ValueError as exc:
            mean.unlink(missing_ok=True)
            print(f"skip {name}: {exc}", flush=True)
            continue
        try:
            spec = f"koto:{mean}" + (f"?{args.koto_query}" if args.koto_query else "")
            rc = subprocess.run([sys.executable, "-m", "kotodama.eval.binding", "run", "--model", spec, "--name", name,
                                 "--batteries", args.batteries, "--prompts-dir", args.prompts_dir,
                                 "--out", str(args.out)], check=False).returncode
        finally:
            mean.unlink(missing_ok=True)
        if rc != 0:
            print(f"{name}: binding suite failed (exit {rc}); stopping", flush=True)
            return rc
        done[name] = {"milestone_tokens": milestone, "steps": [s.step for s in window],
                      "tokens": [s.tokens for s in window], "phase": window[-1].phase}
        tmp = record_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(done, indent=1))
        tmp.replace(record_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
