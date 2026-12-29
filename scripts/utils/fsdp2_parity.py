"""FSDP2 parity gate: compare the three arms of scripts/utils/fsdp2_gate.sh at one world size.

The reference is DDP; its own noise is the DDP arm at micro-batch 1 (the same data per rank, with gradients
accumulated in a different order). The FSDP2 arm passes when it differs from the reference by no more than the
reference differs from itself. The criteria are fixed here, before any run is read:

  G0  data: FSDP2 and reference batch digests match, every arm covers the same steps with distinct ranks, and the
      noise arm uses half the microbatch. When logged, whole-step window multisets must agree across all three.
  G1  loss: over all steps, mean |L_fsdp2 - L_ref| <= 2 * mean |L_noise - L_ref| + 2e-4; over the last quarter,
      max |L_fsdp2 - L_ref| <= 3 * max |L_noise - L_ref| + 2e-4 (losses are logged to 4 decimals).
  G1  weights: at every save, for every tensor, d_test = rms(W_fsdp2 - W_ref) and d_noise = rms(W_noise - W_ref);
      ratio = d_test / max(d_noise, rms(W_ref) * 2^-9). Pass: median ratio <= 2 and max ratio <= 5.
  G2  the weight table covers every tensor; tensors whose rows do not divide by the world size are flagged, never
      left out.
  G3  grad norm: the same loss rule applied to the logged grad_norm (3 decimals: floor 2e-3).

Usage: tools/run_py.sh scripts/utils/fsdp2_parity.py --ref DIR --noise DIR --test DIR --world N --out FILE.md
Each DIR holds train.log and weights/step_*.pt. Exit status 0 = every gate passes.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

STEP_RE = re.compile(r"step=(\d+)/(\d+) \| loss=(\S+) .*?grad_norm=(\S+)")
HASH_RE = re.compile(r"batch-hash step=(\d+) micro=(\d+) shape=\([^)]*\) digests=(\S+)")
GEOMETRY_RE = re.compile(r"Training: (\d+) steps, (\d+) grad_accum, (\d+) tokens/step")
SHAPE_RE = re.compile(r"batch-hash step=\d+ micro=\d+ shape=\((\d+),\s*(\d+)\)")
WINDOWS_RE = re.compile(r"step-multiset step=(\d+) windows=(\d+) digest=([0-9a-fA-F]+)")


@dataclass(frozen=True)
class BatchEvidence:
    width: int
    tokens: int
    logged: int
    multisets: dict[int, str]


def geometry(text: str, path: Path) -> tuple[int, int, int]:
    headers = set(GEOMETRY_RE.findall(text))
    if len(headers) != 1:
        raise ValueError(f"{path}: missing or inconsistent training geometry")
    steps, accum, tokens = map(int, headers.pop())
    if not steps or not accum or not tokens:
        raise ValueError(f"{path}: invalid training geometry")
    return steps, accum, tokens


def distinct_files(paths: list[Path]) -> None:
    stats = [p.stat() for p in paths]
    if len({(stat.st_dev, stat.st_ino) for stat in stats}) != len(paths):
        raise ValueError(f"Each arm needs its own file for {paths[0].name}")


def snapshot(path: Path, step: int, tokens_per_step: int) -> dict[str, torch.Tensor]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or not isinstance(saved.get("model"), dict):
        raise ValueError(f"{path}: missing model state")
    if saved.get("step") != step or saved.get("tokens_consumed") != (step + 1) * tokens_per_step:
        raise ValueError(f"{path}: checkpoint step or token count disagrees with the run")
    model = saved["model"]
    if not model or not all(isinstance(k, str) and torch.is_tensor(t) for k, t in model.items()):
        raise ValueError(f"{path}: expected named tensors")
    return model


def batch_evidence(path: Path, hashes: dict[tuple[int, int], list[str]], world: int, steps: int,
                   microbatch: int) -> BatchEvidence:
    """Verify rank count, packet shape and micro-step coverage against the arm's declared training geometry."""
    text = path.read_text(errors="replace")
    denominator, accum, tokens = geometry(text, path)
    shapes = SHAPE_RE.findall(text)
    if len(set(shapes)) != 1 or len(shapes) != len(hashes) or not hashes:
        raise ValueError(f"{path}: missing or inconsistent training geometry or batch digests")
    rows, width = map(int, shapes.pop())
    if denominator != steps or rows != microbatch or not width or tokens != world * rows * width * accum:
        raise ValueError(f"{path}: incompatible step count, world size or microbatch")
    logged = 1 + max(s for s, _ in hashes)
    if logged > steps or len(hashes) != logged * accum or any(m >= accum for _, m in hashes):
        raise ValueError(f"{path}: incomplete (step, micro) digest coverage")
    for values in hashes.values():
        if len(set(values)) != world or len(values) != world or any(not re.fullmatch("-?[0-9a-f]+", v) for v in values):
            raise ValueError(f"{path}: invalid batch digests or rank count")
    multisets: dict[int, str] = {}
    for s, n, fingerprint in WINDOWS_RE.findall(text):
        if int(s) in multisets or int(n) != world * rows * accum:
            raise ValueError(f"{path}: invalid window multiset at step {s}")
        multisets[int(s)] = fingerprint
    if multisets and multisets.keys() != set(range(logged)):
        raise ValueError(f"{path}: incomplete window multiset history")
    return BatchEvidence(width, tokens, logged, multisets)


def read_log(path: Path, *, start: int = 0, total: int | None = None,
             ) -> tuple[dict[int, tuple[float, float]], dict[tuple[int, int], list[str]]]:
    """The gate logs every step. A missing step, repeated step or non-finite measurement invalidates the arm."""
    steps: dict[int, tuple[float, float]] = {}
    hashes: dict[tuple[int, int], list[str]] = {}
    for line in path.read_text(errors="replace").splitlines():
        m = STEP_RE.search(line)
        if m:
            step, denominator = int(m[1]), int(m[2])
            if total is None:
                total = denominator
            if total != denominator or not start <= step < total or step in steps:
                raise ValueError(f"{path}: unexpected or repeated step {step}/{denominator}")
            loss, grad = float(m[3]), float(m[4])
            if not math.isfinite(loss) or not math.isfinite(grad):
                raise ValueError(f"{path}: non-finite loss or gradient norm at step {step}")
            steps[step] = loss, grad
            continue
        m = HASH_RE.search(line)
        if m:
            point = int(m[1]), int(m[2])
            if point in hashes:
                raise ValueError(f"{path}: repeated batch digest at {point}")
            hashes[point] = m[3].split(",")
    if not steps or total is None or len(steps) != total - start:
        raise ValueError(f"{path}: {len(steps)} observations for steps [{start}, {total})")
    return steps, hashes


def curve_gate(name: str, ref: dict[int, float], noise: dict[int, float], test: dict[int, float],
               floor: float) -> tuple[bool, str]:
    if not ref or ref.keys() != noise.keys() or ref.keys() != test.keys():
        return False, f"{name}: missing steps or unequal coverage"
    if any(not math.isfinite(v) for arm in (ref, noise, test) for v in arm.values()):
        return False, f"{name}: non-finite observation"
    common = sorted(ref)
    d_t = [abs(test[s] - ref[s]) for s in common]
    d_n = [abs(noise[s] - ref[s]) for s in common]
    tail = common[-max(1, len(common) // 4):]
    dt_tail = max(abs(test[s] - ref[s]) for s in tail)
    dn_tail = max(abs(noise[s] - ref[s]) for s in tail)
    ok = (statistics.mean(d_t) <= 2 * statistics.mean(d_n) + floor) and (dt_tail <= 3 * dn_tail + floor)
    return ok, (f"{name}: {len(common)} steps; mean |test-ref| {statistics.mean(d_t):.5f} vs mean |noise-ref| "
                f"{statistics.mean(d_n):.5f}; last-quarter max {dt_tail:.5f} vs {dn_tail:.5f} -> "
                f"{'PASS' if ok else 'FAIL'}")


def weight_gate(ref_dir: Path, noise_dir: Path, test_dir: Path, world: int, steps: int, tokens_per_step: int,
                ) -> tuple[bool, list[str], list[dict]]:
    # fsdp2_gate.sh saves the first, quarter and last updates.
    required = {f"step_{i:08d}.pt" for i in (0, steps // 4 - 1, steps - 1)}
    names = sorted(required.union(p.name for d in (ref_dir, noise_dir, test_dir)
                                  for p in (d / "weights").glob("step_*.pt")))
    lines: list[str] = []
    rows: list[dict] = []
    ok_all = bool(names)
    for fname in names:
        if not all((d / "weights" / fname).is_file() for d in (ref_dir, noise_dir, test_dir)):
            lines.append(f"{fname}: missing in an arm -> FAIL")
            ok_all = False
            continue
        step = int(Path(fname).stem.removeprefix("step_"))
        if not 0 <= step < steps:
            raise ValueError(f"{fname} is outside the training schedule")

        files = [d / "weights" / fname for d in (ref_dir, noise_dir, test_dir)]
        distinct_files(files)
        ref, noise, test = (snapshot(path, step, tokens_per_step) for path in files)
        if set(ref) != set(test) or set(ref) != set(noise):
            lines.append(f"{fname}: key sets differ -> FAIL")
            ok_all = False
            continue
        ratios: list[float] = []
        seen: dict[int, str] = {}
        for k in sorted(ref):
            w = ref[k]
            if w.shape != noise[k].shape or w.shape != test[k].shape:
                raise ValueError(f"{fname} {k}: tensor shapes differ")
            if not w.is_floating_point():
                if not torch.equal(w, test[k]) or not torch.equal(w, noise[k]):
                    raise ValueError(f"{fname} {k}: non-floating state differs")
                continue
            if w.data_ptr() in seen:
                # The test may serialize a loop repeat separately. Loading a divergent alias overwrites the core.
                alias = seen[w.data_ptr()]
                if any(not torch.equal(state[k], state[alias]) for state in (ref, noise, test)):
                    raise ValueError(f"{fname} {k}: alias differs from {alias}")
                continue
            seen[w.data_ptr()] = k
            w, wn, wt = w.double(), noise[k].double(), test[k].double()
            rms = lambda x: x.pow(2).mean().sqrt().item()  # noqa: E731
            d_t, d_n = rms(wt - w), rms(wn - w)
            floor = rms(w) * 2.0 ** -9
            if not all(map(math.isfinite, (d_t, d_n, floor))):
                raise ValueError(f"{fname} {k}: non-finite weights or distance")
            ratio = d_t / max(d_n, floor, 1e-30)
            ratios.append(ratio)
            rows.append({"save": fname, "tensor": k, "shape": list(w.shape), "d_test": d_t, "d_noise": d_n,
                         "ratio": ratio, "uneven": bool(w.ndim and w.shape[0] % world)})
        if not ratios:
            raise ValueError(f"{fname}: no floating-point tensors")
        med, worst = statistics.median(ratios), max(ratios)
        ok = med <= 2.0 and worst <= 5.0
        ok_all &= ok
        lines.append(f"{fname}: {len(ratios)} tensors ({sum(r['uneven'] for r in rows if r['save'] == fname)} "
                     f"uneven over {world}); ratio median {med:.3f}, max {worst:.3f} -> {'PASS' if ok else 'FAIL'}")
    return ok_all, lines, rows


INVALID = (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError)


def resume_verdict(out: Path) -> int:
    """Return 0 for a bitwise resume, 1 for a mismatch, 2 for an inconclusive reference."""
    logs = {d: out / d / "train.log" for d in "abc"}
    files = {d: out / d / "weights" / "step_00000015.pt" for d in "abc"}
    try:
        distinct_files(list(logs.values()))
        distinct_files(list(files.values()))
        settings = {geometry(path.read_text(errors="replace"), path) for path in logs.values()}
        if len(settings) != 1:
            raise ValueError("Training geometry differs between resume arms")
        steps, _, tokens = settings.pop()
        if steps != 16:
            raise ValueError("The resume gate requires a 16-step schedule")
        histories = {d: read_log(path, start=9 if d == "b" else 0, total=steps) for d, path in logs.items()}
        curves = {d: history[0] for d, history in histories.items()}
        batches = histories["a"][1]
        if histories["c"][1] != batches or histories["b"][1] != {k: v for k, v in batches.items() if k[0] >= 9}:
            raise ValueError("The resume arms differ on recorded batch digests")
        weights = {d: snapshot(path, steps - 1, tokens) for d, path in files.items()}
    except INVALID as exc:
        print(f"resume: FAIL ({exc})")
        return 1
    for step in range(9, 16):
        print(f"step {step}: " + "  ".join(f"{d} {curves[d][step]}" for d in "abc"))
    for arm, state in weights.items():
        if not state or state.keys() != weights["a"].keys():
            print(f"resume: FAIL (missing or different keys in {arm})")
            return 1
        for key, tensor in state.items():
            if tensor.dtype != weights["a"][key].dtype or tensor.shape != weights["a"][key].shape:
                print(f"resume: FAIL (incompatible tensor {arm}/{key})")
                return 1
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                print(f"resume: FAIL (non-finite tensor {arm}/{key})")
                return 1
    fresh, resumed = (all(torch.equal(weights[d][k], v) for k, v in weights["a"].items()) for d in "cb")
    print(f"final weights: fresh rerun == run (determinism): {fresh}; resumed == run: {resumed}")
    if resumed:
        print("resume: PASS (bitwise)")
        return 0
    if fresh:
        print("resume: FAIL")
        return 1
    print("resume: INCONCLUSIVE (fresh reference differs, compare the step curves)")
    return 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    if a.world < 1:
        ap.error("--world must be positive")
    try:
        return compare(a)
    except INVALID as exc:
        return publish(a.out, [f"Invalid parity input: {exc}"], [], False)


def compare(a: argparse.Namespace) -> int:
    logs = [d / "train.log" for d in (a.ref, a.noise, a.test)]
    distinct_files(logs)
    arms = [read_log(p) for p in logs]
    (r_steps, r_hash), (n_steps, _), (t_steps, t_hash) = arms
    data = [batch_evidence(p, hashes, a.world, len(steps), rows)
            for p, (steps, hashes), rows in zip(logs, arms, (2, 1, 2), strict=True)]
    if not data[0] == data[1] == data[2]:
        raise ValueError("The three arms differ in batch geometry, digest coverage or training windows")
    report: list[str] = [f"# FSDP2 parity gate, world {a.world}", "",
                         f"- ref `{a.ref}`", f"- noise `{a.noise}`", f"- test `{a.test}`", ""]

    g0 = r_hash == t_hash
    coverage = ("matching window multisets across all arms" if data[0].multisets else
                "no window multisets recorded, noise checked by shape and rank coverage only")
    report.append(f"- G0 data: {len(t_hash)} (step, micro) lines, distinct ranks, {coverage}, "
                  f"FSDP2 == DDP digests: {g0} -> {'PASS' if g0 else 'FAIL'}")
    g1l, msg = curve_gate("loss", {s: v[0] for s, v in r_steps.items()}, {s: v[0] for s, v in n_steps.items()},
                          {s: v[0] for s, v in t_steps.items()}, 2e-4)
    report.append(f"- G1 {msg}")
    g7, msg = curve_gate("grad_norm", {s: v[1] for s, v in r_steps.items()}, {s: v[1] for s, v in n_steps.items()},
                         {s: v[1] for s, v in t_steps.items()}, 2e-3)
    report.append(f"- G3 {msg}")
    g1w, lines, rows = weight_gate(a.ref, a.noise, a.test, a.world, len(r_steps), data[0].tokens)
    report += [f"- G1/G2 weights {line}" for line in lines]
    worst = sorted(rows, key=lambda r: -r["ratio"])[:15]
    report += ["", "Worst tensors (ratio includes the reference RMS floor):", "", "| save | tensor | shape | uneven | d_test | "
               "d_noise | ratio |", "|---|---|---|---|---|---|---|"]
    report += [f"| {r['save']} | {r['tensor']} | {r['shape']} | {r['uneven']} | {r['d_test']:.3e} | "
               f"{r['d_noise']:.3e} | {r['ratio']:.3f} |" for r in worst]
    return publish(a.out, report, rows, g0 and g1l and g7 and g1w)


def publish(path: Path, report: list[str], rows: list[dict], verdict: bool) -> int:
    report += ["", f"**VERDICT: {'PASS' if verdict else 'FAIL'}**", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(report))
    path.with_suffix(".json").write_text(json.dumps({"verdict": verdict, "rows": rows}, indent=1))
    print("\n".join(report))
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
