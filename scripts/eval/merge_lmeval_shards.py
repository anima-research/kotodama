"""Merge per-shard lm-eval results.json files into one results.json.

Task-sharded runs (tools/launch_lmeval_sharded.sh) write
analysis/lm_eval_shards/<ckpt>/shard<N>/<ckpt>/results.json each covering a
disjoint task subset. This unions them into the standard
analysis/lm_eval/<ckpt>/results.json layout so assemble_lmeval_table.py and
check_lmeval_equivalence.py work unchanged.

Usage:
    python -m scripts.eval.merge_lmeval_shards \
        --shard-root analysis/lm_eval_shards/3b-language-FINAL-step195311.pt \
        --output analysis/lm_eval/3b-language-FINAL-step195311.pt/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scripts.eval.lm_eval_results import AccuracyItems, ITEM_FILE, merge_accuracy, publish_results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-root", type=Path, required=True,
                        help="Directory containing shard*/ subdirectories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-tasks", help="Require exactly these comma-separated task names")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing merged result")
    args = parser.parse_args()

    shard_files = sorted(args.shard_root.glob("shard*/**/results.json"))
    if not shard_files:
        print(f"ERROR: no shard*/**/results.json under {args.shard_root}",
              file=sys.stderr)
        return 1

    merged: dict[str, dict] = {}
    sources = []
    for f in shard_files:
        try:
            with open(f) as fh:
                shard = json.load(fh)
        except (json.JSONDecodeError, OSError) as e:
            print(f"ERROR: cannot read {f}: {e}", file=sys.stderr)
            return 1
        if not isinstance(shard, dict) or not shard or any(not isinstance(v, dict) or not v for v in shard.values()):
            print(f"ERROR: empty or malformed results in {f}", file=sys.stderr)
            return 1
        for task, res in shard.items():
            if task in merged:
                print(f"ERROR: task '{task}' appears in multiple shards", file=sys.stderr)
                return 1
            merged[task] = res
        sources.append((f.with_name(ITEM_FILE), shard))
        print(f"  {f}: {sorted(shard.keys())}")

    if args.expected_tasks is not None:
        expected = {t.strip() for t in args.expected_tasks.split(",")}
        if set(merged) != expected:
            print(f"ERROR: missing tasks {sorted(expected - merged.keys())}, "
                  f"unexpected tasks {sorted(merged.keys() - expected)}", file=sys.stderr)
            return 1
    try:
        record = merge_accuracy(sources, merged)
        if record and args.output.name == ITEM_FILE:
            raise ValueError("Choose a separate output name for merged task totals")
        if args.output.exists() and not args.overwrite:
            raise FileExistsError(f"Results already exist at {args.output}")
        AccuracyItems.check_output(args.output.parent, overwrite=args.overwrite and record is not None)
        if record:
            AccuracyItems.write(args.output.parent, record, overwrite=args.overwrite)
        publish_results(args.output, merged, overwrite=args.overwrite)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Merged {len(shard_files)} shards, {len(merged)} tasks "
          f"-> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
