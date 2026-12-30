"""Run lm-evaluation-harness benchmarks on KotodamaModel checkpoints.

Usage:
    python -m scripts.eval.run_lm_eval --checkpoint path/to/step.pt.zst
    python -m scripts.eval.run_lm_eval --checkpoint ckpt1.pt,ckpt2.pt --tasks hellaswag,piqa --limit 100
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import torch

from scripts.eval.lm_eval_results import AccuracyItems, add_accuracy_flag, item_version, publish_results, weight_fingerprint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_TASKS = "hellaswag,piqa,arc_easy,arc_challenge,boolq,lambada_openai,winogrande,wikitext,copa,sciq"


def checked_task_results(evaluation: dict, tasks: list[str]) -> dict:
    """Check the standard battery by name. Other task groups can expand to named subtasks."""
    rows = evaluation.get("results")
    if not isinstance(rows, dict) or not rows or any(not isinstance(v, dict) or not v for v in rows.values()):
        raise ValueError("Empty or malformed evaluation results")
    required = set(tasks).intersection(DEFAULT_TASKS.split(","))
    if not required <= rows.keys():
        raise ValueError(f"Missing task results for {sorted(required - rows.keys())}")
    if required == set(tasks) and rows.keys() != required:
        raise ValueError(f"Unexpected task results for {sorted(rows.keys() - required)}")
    # Detect unserializable or nonfinite results before any existing sweep output is replaced.
    json.dumps(rows, allow_nan=False, default=str)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run lm-eval benchmarks on KotodamaModel checkpoints"
    )
    add_accuracy_flag(parser)
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Checkpoint path(s), comma-separated for multiple",
    )
    parser.add_argument("--labels", help="Unique comma-separated output names, one per checkpoint. "
                        "Required for checkpoints with the same file stem.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing results for these labels")
    parser.add_argument(
        "--tasks",
        type=str,
        default=DEFAULT_TASKS,
        help=f"Comma-separated task names (default: {DEFAULT_TASKS})",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Rows per forward pass (batched loglikelihood; 32 is a good "
             "B200 default for the 3B)",
    )
    parser.add_argument(
        "--max-batch-tokens", type=int, default=32768,
        help="Cap on rows x padded-width per forward pass; bounds memory "
             "for long-sequence batches (wikitext rolling windows)",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis/lm_eval",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit examples per task"
    )
    parser.add_argument(
        "--num-fewshot", type=int, default=None, help="Override few-shot count"
    )
    parser.add_argument(
        "--config", type=str, default=None,
    )
    parser.add_argument(
        "--config-section", type=str, default="proxy",
    )
    parser.add_argument(
        "--no-attn-res",
        action="store_true",
        help="Disable AttnRes (for baseline checkpoints)",
    )
    parser.add_argument(
        "--attn-res-boundaries",
        type=str,
        default=None,
        help="AttnRes block boundaries: a kotodama.presets.BOUNDARIES name (dd3b, ddv1), comma-separated "
             "layer indices, or none (AttnRes off). Default: the published weights' config, else the preset's trained boundaries.",
    )
    parser.add_argument(
        "--rope-fp32",
        action="store_true",
        help="Model config rope_fp32=True (the 1B ladder arms were trained with it)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile for faster inference",
    )
    return parser.parse_args()


def run_eval(args: argparse.Namespace) -> None:
    import lm_eval

    from kotodama.eval.lm_eval_adapter import KotodamaEvalLM

    checkpoints = [p.strip() for p in args.checkpoint.split(",")]
    task_list = [t.strip() for t in args.tasks.split(",")]
    output_dir = Path(args.output_dir)
    labels = ([v.strip() for v in args.labels.split(",")] if getattr(args, "labels", None) is not None
              else [Path(p).stem for p in checkpoints])
    if (len(labels) != len(checkpoints) or len(set(labels)) != len(labels)
            or any(k in ("", ".", "..") or Path(k).name != k for k in labels)):
        raise ValueError("Pass --labels with a unique, single-directory name for each checkpoint")
    if not all(checkpoints) or not all(task_list) or len(set(task_list)) != len(task_list):
        raise ValueError("Empty checkpoint, empty task or duplicated task in evaluation")
    overwrite = getattr(args, "overwrite", False)
    defer = overwrite and len(checkpoints) > 1
    retain = getattr(args, "accuracy_items", False)
    for label in labels:
        AccuracyItems.check_output(output_dir / label, overwrite=overwrite and retain)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / label / "results.json" for label in labels]
    comparison_file = output_dir / "comparison.json"
    if len(checkpoints) > 1:
        if comparison_file.name in labels:
            raise ValueError(f"Pass --labels without {comparison_file.name}, the sweep output.")
        outputs.append(comparison_file)
    if len({p.resolve() for p in outputs}) != len(outputs):
        raise ValueError("Output labels refer to the same location")
    if not overwrite:
        for path in outputs:
            if path.exists():
                raise FileExistsError(f"{path} exists. Choose a new output directory, --labels or --overwrite.")

    from kotodama.presets import parse_boundaries

    attn_res_config: dict | None = None    # None: kotodama.eval.model_loader decides the geometry
    if args.no_attn_res:
        attn_res_config = {"attn_res": False}
    elif args.attn_res_boundaries:
        b = parse_boundaries(args.attn_res_boundaries)
        attn_res_config = {"attn_res": False} if b is None else {"attn_res": True, "attn_res_boundaries": b}
    all_results: dict[str, dict] = {}

    item_sets: dict[str, dict] = {}
    failures = []
    for ckpt_path, ckpt_name in zip(checkpoints, labels, strict=True):
        logger.info("Evaluating checkpoint: %s", ckpt_name)

        lm = None
        try:
            lm = KotodamaEvalLM(
                checkpoint_path=ckpt_path,
                config_path=args.config,
                config_section=args.config_section,
                attn_res_config=attn_res_config,
                device=args.device,
                batch_size=args.batch_size,
                compile=getattr(args, "compile", False),
                max_batch_tokens=args.max_batch_tokens,
                model_overrides={"rope_fp32": True} if args.rope_fp32 else None,
            )

            records = AccuracyItems() if retain else None
            if records:
                records.attach(lm)
            eval_kwargs: dict = {
                "model": lm,
                "tasks": task_list,
                "log_samples": retain,
            }
            if args.limit is not None:
                eval_kwargs["limit"] = args.limit
            if args.num_fewshot is not None:
                eval_kwargs["num_fewshot"] = args.num_fewshot

            results = lm_eval.simple_evaluate(**eval_kwargs)

            serializable = checked_task_results(results, task_list)
            if all_results and serializable.keys() != next(iter(all_results.values())).keys():
                raise ValueError("Task coverage differs between checkpoints")
            if records:
                fingerprint = weight_fingerprint(getattr(lm.model, "_orig_mod", lm.model))
                item_sets[ckpt_name] = records.build(results, item_version(), fingerprint["sha256"], lm.max_length)
                if not defer:
                    records.write(output_dir / ckpt_name, item_sets[ckpt_name], overwrite=overwrite)
            if not defer:
                results_file = output_dir / ckpt_name / "results.json"
                publish_results(results_file, serializable, overwrite=overwrite)
                logger.info("Results saved to %s", results_file)

            # Print summary
            print(f"\n{'=' * 60}")
            print(f"  {ckpt_name}")
            print(f"{'=' * 60}")
            for task_name, task_results in serializable.items():
                metrics = []
                for key, val in task_results.items():
                    if key.endswith(",none") and isinstance(val, (int, float)):
                        metric_name = key.replace(",none", "")
                        metrics.append(f"{metric_name}={val:.4f}")
                if metrics:
                    print(f"  {task_name}: {', '.join(metrics)}")

            all_results[ckpt_name] = serializable

        except Exception:
            failures.append(ckpt_name)
            logger.exception("Failed to evaluate %s", ckpt_path)
            continue
        finally:
            # Free GPU memory between checkpoints
            del lm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if failures:
        detail = "No results replaced." if defer else f"Successful results remain in {output_dir}."
        raise RuntimeError(f"Evaluation failed for {failures}. {detail}")
    if defer:
        for name, rows in all_results.items():
            if retain:
                AccuracyItems.write(output_dir / name, item_sets[name], overwrite=True)
            publish_results(output_dir / name / "results.json", rows, overwrite=True)

    # Summary comparison if multiple checkpoints
    if len(all_results) > 1:
        print(f"\n{'=' * 60}")
        print("  COMPARISON")
        print(f"{'=' * 60}")
        tasks_seen = set()
        for res in all_results.values():
            tasks_seen.update(res.keys())

        for task in sorted(tasks_seen):
            print(f"\n  {task}:")
            for ckpt_name, res in all_results.items():
                if task in res:
                    metrics = {
                        k.replace(",none", ""): v
                        for k, v in res[task].items()
                        if k.endswith(",none") and isinstance(v, (int, float))
                    }
                    parts = [f"{k}={v:.4f}" for k, v in metrics.items()]
                    print(f"    {ckpt_name}: {', '.join(parts)}")

        # Save comparison
        publish_results(comparison_file, all_results, overwrite=overwrite)
        logger.info("Comparison saved to %s", comparison_file)


def main() -> None:
    args = parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
