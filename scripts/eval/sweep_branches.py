#!/usr/bin/env python3
"""The lm-eval battery and Uncheatable BPB over the branches of a published-weights Hugging Face repo, one GPU each.

A repo that publishes one run per branch (an ablation set, a trajectory) is scored branch by branch: the worker
downloads each branch's published weights into a staging directory (the next branch downloads while the current one
is scored), runs ``scripts/eval/run_lm_eval.py`` and ``kotodama.eval.uncheatable`` on that directory, then removes
its files. Each branch's own ``config.json`` states its geometry, and the worker passes it to both evals explicitly:
AttnRes on at the branch's boundaries, or off. In a set of mixed geometry, no branch is scored under another's.

    tools/run_py.sh scripts/eval/sweep_branches.py --repo <org/repo> --branches b1,b2,... --out <dir> \\
        [--stage-dir /dev/shm/kotodama-sweep] [--max-docs-per-domain N] [--skip-lmeval] [--skip-unch]
    tools/run_py.sh scripts/eval/sweep_branches.py --repo <org/repo> --all-branches --shard 0 --n-shards 4 --out <dir>

Results: ``<out>/lm_eval/<branch>/`` (run_lm_eval's layout), ``<out>/unch[<N>]/<branch>.json`` and
``<out>/logs/<branch>.log``. A branch whose results exist is skipped, so a rerun resumes. A private repo reads the
token the Hugging Face client finds (``HF_TOKEN`` or a saved login). Exits 1 if any branch failed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from kotodama import ckpt

FILES = tuple(f for f in ckpt.HF_FILES if f != ckpt.TOKENIZER_FILE)


def _bundled(d: Path) -> bool:
    return json.loads((d / "config.json").read_text()).get("tokenizer") == ckpt.TOKENIZER_FILE


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def list_branches(repo: str) -> list[str]:
    from huggingface_hub import HfApi
    return sorted(b.name for b in HfApi().list_repo_refs(repo).branches if b.name != "main")


def fetch(repo: str, branch: str, stage: Path) -> Path:
    """One branch's published files into ``stage/<branch>``."""
    from huggingface_hub import hf_hub_download
    d = stage / branch
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (d / f).is_file():
            hf_hub_download(repo, f, revision=branch, local_dir=str(d))
    if _bundled(d) and not (d / ckpt.TOKENIZER_FILE).is_file():
        hf_hub_download(repo, ckpt.TOKENIZER_FILE, revision=branch, local_dir=str(d))
    return d


def remove(d: Path, stage: Path) -> None:
    """Delete one branch's known files and the download bookkeeping, then its directory. A directory that is not
    directly under ``stage`` is refused, so a wrong argument never deletes anything else."""
    if d.parent.resolve() != stage.resolve():
        raise RuntimeError(f"refusing to delete outside {stage}: {d}")
    tokenizer = d / ckpt.TOKENIZER_FILE
    if tokenizer.exists():
        if not _bundled(d):
            raise RuntimeError(f"Refusing to remove an unrelated tokenizer at {tokenizer}")
        tokenizer.unlink()
    for f in FILES:
        (d / f).unlink(missing_ok=True)
    cache = d / ".cache"
    if cache.is_dir():
        for p in sorted(cache.rglob("*"), reverse=True):
            p.unlink() if p.is_file() or p.is_symlink() else p.rmdir()
        cache.rmdir()
    d.rmdir()


def geometry_flags(cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(run_lm_eval flags, uncheatable flags) that state a branch's AttnRes geometry and RoPE precision."""
    bounds = cfg.get("attn_res_boundaries") if cfg.get("attn_res") else None
    spec = ",".join(str(int(b)) for b in bounds) if bounds else None
    rope = ["--rope-fp32"] if cfg.get("rope_fp32") else []
    lm = (["--attn-res-boundaries", spec] if spec else ["--no-attn-res"]) + rope
    unch = ["--attn-res-boundaries", spec or "none"] + rope
    return lm, unch


def commands(d: Path, branch: str, cfg: dict[str, Any], out: Path, unch_dir: Path, *, batch_size: int,
             max_docs: int | None, skip_lmeval: bool, skip_unch: bool) -> list[list[str]]:
    """The eval commands one branch still needs (none for results that exist)."""
    section = ["--config-section", str(cfg["model_size"])]
    lm_geo, unch_geo = geometry_flags(cfg)
    cmds: list[list[str]] = []
    if not skip_lmeval and not (out / "lm_eval" / branch / "results.json").is_file():
        cmds.append([sys.executable, "-m", "scripts.eval.run_lm_eval", "--checkpoint", str(d), "--labels", branch,
                     *section, *lm_geo,
                     "--batch-size", str(batch_size), "--output-dir", str(out / "lm_eval")])
    if not skip_unch and not (unch_dir / f"{branch}.json").exists():
        cmd = [sys.executable, "-m", "kotodama.eval.uncheatable", "--checkpoint", str(d), *section, *unch_geo,
               "--out", str(unch_dir / f"{branch}.json")]
        if max_docs:
            cmd += ["--max-docs-per-domain", str(max_docs)]
        cmds.append(cmd)
    return cmds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="a Hugging Face repo of published weights, one run per branch")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--branches", help="comma-separated branch names")
    which.add_argument("--all-branches", action="store_true", help="every branch but main")
    ap.add_argument("--shard", type=int, default=0, help="with --n-shards: this worker's share of the branches")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage-dir", default="/dev/shm/kotodama-sweep", help="where branches are staged and removed")
    ap.add_argument("--batch-size", type=int, default=32, help="lm-eval batch size")
    ap.add_argument("--max-docs-per-domain", type=int, default=None, help="Uncheatable: cap per domain")
    ap.add_argument("--skip-lmeval", action="store_true")
    ap.add_argument("--skip-unch", action="store_true")
    a = ap.parse_args(argv)
    if not 0 <= a.shard < a.n_shards:
        ap.error(f"--shard {a.shard} must be in [0, --n-shards {a.n_shards})")

    branches = list_branches(a.repo) if a.all_branches else [b for b in a.branches.split(",") if b]
    branches = branches[a.shard::a.n_shards]
    if not branches:
        log("no branches to score")
        return 0
    out, stage = Path(a.out), Path(a.stage_dir)
    unch_dir = out / (f"unch{a.max_docs_per_domain}" if a.max_docs_per_domain else "unch")
    for sub in (out / "lm_eval", out / "logs", unch_dir, stage):
        sub.mkdir(parents=True, exist_ok=True)

    ready: dict[str, Path | BaseException] = {}

    def prefetch(branch: str) -> None:
        try:
            ready[branch] = fetch(a.repo, branch, stage)
        except BaseException as e:   # reported when the branch's turn comes
            ready[branch] = e

    worker = threading.Thread(target=prefetch, args=(branches[0],))
    worker.start()
    failures: list[str] = []
    for i, branch in enumerate(branches):
        worker.join()
        got = ready.pop(branch)
        if i + 1 < len(branches):
            worker = threading.Thread(target=prefetch, args=(branches[i + 1],))
            worker.start()
        if isinstance(got, BaseException):
            log(f"{branch}: download failed: {got!r}")
            failures.append(branch)
            continue
        cfg = json.loads((got / "config.json").read_text())
        logf = out / "logs" / f"{branch}.log"
        t0 = time.time()
        ok = True
        for cmd in commands(got, branch, cfg, out, unch_dir, batch_size=a.batch_size, max_docs=a.max_docs_per_domain,
                            skip_lmeval=a.skip_lmeval, skip_unch=a.skip_unch):
            log(" ".join(cmd))
            with open(logf, "a") as fh:
                ok &= subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode == 0
        log(f"{branch}: {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f}s "
            f"({cfg.get('model_size')}, attn_res={cfg.get('attn_res')})")
        if not ok:
            failures.append(branch)
        remove(got, stage)
    worker.join()
    log(f"done; failures: {failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
