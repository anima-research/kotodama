"""AttnRes Phase-1 kernels on a GPU: parity and timing of the shipped variants, plus three launch diagnoses.

Subcommands (``variants`` is the default when none is named):

  variants  Micro-bench + parity at a model's per-sublayer routing shapes (default: the tsumugi). The per-sublayer
            path calls Phase 1 with one query over the committed block stack; the stack depth S at each call
            follows the AttnRes block layout. This times the forward and each backward variant at every S the model
            meets (B x T tokens, bf16 sources), weights them by how many calls per forward use that S, and reports
            ms per micro-batch (comparable to a profile's per-micro-batch kernel time), effective bandwidth, and
            parity of each backward variant against the default (v1) — max |diff| and relative norm for source and
            query grads next to v1's own rerun floor.
            Forward: the batched kernel (default) and the single-query online-softmax kernel
            (KOTODAMA_P1_FWD_ONLINE), with output / lse / rms / logits parity of online vs default next to the
            default's rerun floor. Backward variants: v1 (default), v2 (KOTODAMA_P1_BWD_V2: D-chunked, single bf16
            round like v1), torch (KOTODAMA_P1_BWD_TORCH: einsum; sums its terms in bf16).

  compiled  The route kernels (Phase 1 + Phase 2) launched by the Triton runtime (eager op) vs by inductor (the op
            inside torch.compile), in isolation. Under whole-model compile inductor compiles user Triton kernels
            itself (triton_heuristics.user_autotune) instead of the kernel's own runtime autotuner. This runs the
            same route at the same shape both ways under torch.profiler: whether the two outputs are bitwise equal,
            per kernel name and path the per-call device time (p50, min), and one Chrome trace per path, which
            carries the launch metadata the profiler records (threads, registers per thread, shared memory).

  configs   Phase-1 autotune diagnosis: every forward and backward (v1) config timed alone at the given stack
            depths, then the autotuner's pick (a) when its first call is the full training shape and (b) when its
            first call is a tiny token count. The autotune key does not include the token count, so the first
            call's shape decides the config for every later call with the same key.

  roofline  Cold-cache roofline for the single-query Phase-1 backward: bytes moved / time, per kernel and per
            autotune config, for v1 and for the chained backward (--attnres_stack_grad_chain), against torch's own
            elementwise kernels at the same shape. Every timed call is preceded by an L2 flush (a write over a
            buffer larger than L2), because in training the committed stack is cold when its route's backward
            runs; a backward timed right after its forward reads part of the stack from L2 and looks faster.

Run on a GPU host:
  tools/run_py.sh scripts/benchmark/attnres_p1_bench.py [variants] [--model_size 1b-tsumugi] [--mb 8]
  tools/run_py.sh scripts/benchmark/attnres_p1_bench.py compiled [--depths 4,8] [--mb 4]
  tools/run_py.sh scripts/benchmark/attnres_p1_bench.py configs [--depths 4,8] [--mb 8]
  tools/run_py.sh scripts/benchmark/attnres_p1_bench.py roofline [--depths 6,8] [--mb 4]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from kotodama import presets  # noqa: E402
from kotodama.model.flash_attn_res.kernels import configs as kcfg  # noqa: E402
from kotodama.model.flash_attn_res.kernels import phase_1 as p1k  # noqa: E402
from kotodama.model.flash_attn_res.ops import phase_1 as p1ops  # noqa: E402
from kotodama.model.flash_attn_res.ops import phase_2 as p2ops  # noqa: E402

DEVICE = "cuda"
EPS = 1e-6
SUBCOMMANDS = ("variants", "compiled", "configs", "roofline")


def timed(fn: Callable[[], object], iters: int) -> float:
    """Mean ms per call of fn() over `iters` back-to-back calls, after two warm-up calls."""
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


# ── variants ────────────────────────────────────────────────────────────────────────────────────────────────────────


def call_counts(num_layers: int, boundaries: list[int]) -> Counter[int]:
    """Phase-1 calls per forward by stack depth S (per-sublayer path: layer 0's pre-attn and S=0 skip)."""
    starts = list(boundaries) + [num_layers]
    c: Counter[int] = Counter()
    for b, (s, e) in enumerate(zip(starts[:-1], starts[1:])):
        if b > 0:
            c[b] += 1                    # boundary layer's pre-attn routes over the previous block's stack
        c[b + 1] += (e - s - 1) + (e - s)  # in-block pre-attn (non-boundary) + every pre-mlp
    c[len(boundaries)] += 1              # final routing
    return c


def set_variant(name: str) -> None:
    p1ops._P1_BWD_V2 = name == "v2"
    p1ops._P1_BWD_TORCH = name == "torch"
    p1ops._P1_BWD_TORCH_MIN_S = 1


def cmd_variants(a: argparse.Namespace) -> int:
    t_start = time.perf_counter()

    def note(msg: str) -> None:
        print(f"[{time.perf_counter() - t_start:7.1f}s] {msg}", flush=True)

    shape = presets.shape(a.model_size)
    D = shape["hidden_size"]
    counts = call_counts(shape["num_layers"], list(presets.DEFAULT_BOUNDARIES[a.model_size]))
    note(f"{a.model_size}: D={D} B={a.mb} T={a.seq}; calls/forward by S: {dict(sorted(counts.items()))} "
         f"(total {sum(counts.values())})")
    variants = a.variants.split(",")
    g = torch.Generator(device=DEVICE).manual_seed(0)
    tot_fwd = 0.0
    tot_fwd_online = 0.0
    tot_bwd: dict[str, float] = {v: 0.0 for v in variants}
    for S in sorted(counts):
        n = counts[S]
        src0 = torch.randn(S, a.mb, a.seq, D, device=DEVICE, generator=g).bfloat16()
        q0 = (torch.randn(1, D, device=DEVICE, generator=g) * 0.5).bfloat16()
        gout = torch.randn(1, a.mb, a.seq, D, device=DEVICE, generator=g).bfloat16()
        src_bytes = src0.numel() * 2

        def fwd():
            return p1ops.phase_1_batched_attention_triton_op(src0, q0, EPS, num_active=S)

        def fwd_aux():
            return p1ops._phase_1_batched_attention_forward_with_aux_triton_op(src0, q0, EPS, S)

        t_f = timed(fwd, a.iters)
        tot_fwd += n * t_f
        ref_aux, rerun_aux = fwd_aux(), fwd_aux()
        p1ops._P1_FWD_ONLINE = True
        t_on = timed(fwd, a.iters)
        on_aux = fwd_aux()
        p1ops._P1_FWD_ONLINE = False
        tot_fwd_online += n * t_on
        grads: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        line = [f"S={S} x{n:<3d} fwd {t_f:6.3f} ms ({src_bytes / t_f / 1e9:5.2f} TB/s)",
                f"online {t_on:6.3f} ms ({src_bytes / t_on / 1e9:5.2f} TB/s)"]
        fmsg = []
        for i, nm in ((0, "out"), (1, "lse"), (2, "irms"), (3, "logit")):
            r, o, f = ref_aux[i][..., :S] if i >= 2 else ref_aux[i], on_aux[i][..., :S] if i >= 2 else on_aux[i], \
                rerun_aux[i][..., :S] if i >= 2 else rerun_aux[i]
            fmsg.append(f"{nm} max|Δ| {(o.float() - r.float()).abs().max().item():.1e} "
                        f"(floor {(f.float() - r.float()).abs().max().item():.1e}, "
                        f"bitwise {torch.equal(o, r)})")
        for v in variants:
            set_variant(v)
            src = src0.clone().requires_grad_(True)
            q = q0.clone().requires_grad_(True)

            def fb():
                out, _lse = p1ops.phase_1_batched_attention_triton_op(src, q, EPS, num_active=S)
                return torch.autograd.grad(out, (src, q), grad_outputs=gout)

            t_fb = timed(fb, a.iters)
            t_b = t_fb - t_f
            tot_bwd[v] += n * t_b
            grads[v] = fb()
            if v == "v1":
                grads["v1-rerun"] = fb()
            line.append(f"{v} bwd {t_b:6.3f}")
        set_variant("v1")
        note(" | ".join(line))
        note("    fwd online vs batched: " + "; ".join(fmsg))
        ref = grads["v1"]
        for v in ["v1-rerun", *[x for x in variants if x != "v1"]]:
            if v not in grads:
                continue
            msgs = []
            for i, nm in ((0, "dsrc"), (1, "dq")):
                d = (grads[v][i].float() - ref[i].float())
                msgs.append(f"{nm} max|Δ| {d.abs().max().item():.2e} rel {d.norm().item() / ref[i].float().norm().clamp_min(1e-30).item():.2e}")
            note(f"    parity {v:9s} vs v1: " + ", ".join(msgs))
        del src0, gout, grads, ref_aux, rerun_aux, on_aux
        torch.cuda.empty_cache()
    note(f"PER MICRO-BATCH (weighted by calls/forward): fwd {tot_fwd:.1f} ms, fwd online {tot_fwd_online:.1f} ms; "
         + "; ".join(f"bwd[{v}] {t:.1f} ms" for v, t in tot_bwd.items()))
    return 0


# ── compiled ────────────────────────────────────────────────────────────────────────────────────────────────────────


def kernel_stats(prof: torch.profiler.profile, prefix: str) -> dict[str, list[float]]:
    """Per-call device times of every CUDA kernel whose name starts with `prefix`, by kernel name."""
    out: dict[str, list[float]] = defaultdict(list)
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA and ev.name.startswith(prefix):
            out[ev.name].append(ev.device_time)
    return out


def cmd_compiled(a: argparse.Namespace) -> int:
    from torch.profiler import ProfilerActivity, profile

    D = a.hidden
    trace_dir = Path(a.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device=DEVICE).manual_seed(0)
    for S in (int(x) for x in a.depths.split(",")):
        src0 = torch.randn(S, a.mb, a.seq, D, device=DEVICE, generator=g).bfloat16()
        q0 = (torch.randn(1, D, device=DEVICE, generator=g) * 0.5).bfloat16()
        gout = torch.randn(a.mb, a.seq, D, device=DEVICE, generator=g).bfloat16()

        def step(fn):
            src = src0.clone().requires_grad_(True)
            q = q0.clone().requires_grad_(True)
            out = fn(src, q)
            torch.autograd.grad(out, (src, q), grad_outputs=gout)

        partial0 = torch.randn(a.mb, a.seq, D, device=DEVICE, generator=g).bfloat16()

        def eager(src, q):
            # the per-sublayer route: Phase 1 over the stack, then the Phase-2 merge with the partial
            p1_out, p1_lse = p1ops.phase_1_batched_attention_triton_op(src, q, EPS, num_active=S)
            return p2ops.phase_2_online_softmax_merge_triton_op(partial0, q[0], p1_out[0], p1_lse[0], EPS)

        compiled = torch.compile(eager, fullgraph=True)
        with torch.no_grad():
            out_e, out_c = eager(src0, q0), compiled(src0, q0)
        print(f"S={S} mb={a.mb} route output eager vs compiled: bitwise {torch.equal(out_e, out_c)}, "
              f"max|Δ| {(out_e.float() - out_c.float()).abs().max().item():.2e}", flush=True)
        for name, fn in (("eager", eager), ("compiled", compiled)):
            for _ in range(3):
                step(fn)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(a.iters):
                    step(fn)
                torch.cuda.synchronize()
            for kname, durs in sorted(kernel_stats(prof, "phase_").items()):
                ds = sorted(durs)
                print(f"S={S} mb={a.mb} {name:8s} {kname[:60]:60s} n={len(ds):3d} p50 {ds[len(ds) // 2]:8.1f} us "
                      f"min {ds[0]:8.1f}", flush=True)
            trace = trace_dir / f"attnres_p1_{name}_S{S}.json"
            prof.export_chrome_trace(str(trace))
            print(f"  trace {trace}", flush=True)
        del src0, gout
        torch.cuda.empty_cache()
    return 0


# ── configs ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def cfg_str(c) -> str:
    return f"warps={c.num_warps} stages={c.num_stages} {c.kwargs or ''}".strip()


def cmd_configs(a: argparse.Namespace) -> int:
    D = a.hidden
    iters = 10
    fwd_k, bwd_k = p1k.phase_1_batched_attention_forward_kernel, p1k.phase_1_batched_attention_backward_kernel
    g = torch.Generator(device=DEVICE).manual_seed(0)
    for S in (int(x) for x in a.depths.split(",")):
        src = torch.randn(S, a.mb, a.seq, D, device=DEVICE, generator=g).bfloat16()
        q = (torch.randn(1, D, device=DEVICE, generator=g) * 0.5).bfloat16()
        gout = torch.randn(1, a.mb, a.seq, D, device=DEVICE, generator=g).bfloat16()

        def fwd(s=src):
            return p1ops.phase_1_batched_attention_triton_op(s, q, EPS, num_active=S)

        srcg = src.clone().requires_grad_(True)
        qg = q.clone().requires_grad_(True)

        def fwd_bwd():
            out, _ = p1ops.phase_1_batched_attention_triton_op(srcg, qg, EPS, num_active=S)
            return torch.autograd.grad(out, (srcg, qg), grad_outputs=gout)

        print(f"== S={S} (B={a.mb} T={a.seq} D={D})", flush=True)
        for c in kcfg.forward_configs:
            kcfg.set_autotune_configs(fwd_k, [c])
            print(f"  fwd  {cfg_str(c):28s} {timed(fwd, iters):7.3f} ms", flush=True)
        kcfg.set_autotune_configs(fwd_k, kcfg.forward_configs)
        t_fwd = timed(fwd, iters)
        for c in kcfg.phase1_backward_configs:
            kcfg.set_autotune_configs(bwd_k, [c])
            print(f"  bwd  {cfg_str(c):28s} {timed(fwd_bwd, iters) - t_fwd:7.3f} ms (incl. reduce + cast)",
                  flush=True)
        kcfg.set_autotune_configs(bwd_k, kcfg.phase1_backward_configs)
        fwd_bwd()
        print(f"  autotune, first call at full shape: fwd {cfg_str(fwd_k.best_config)}; "
              f"bwd {cfg_str(bwd_k.best_config)}", flush=True)
        kcfg.set_autotune_configs(fwd_k, kcfg.forward_configs)
        kcfg.set_autotune_configs(bwd_k, kcfg.phase1_backward_configs)
        tiny_s = src[:, :1, :16].contiguous().requires_grad_(True)
        tiny_q = q.clone().requires_grad_(True)
        out, _ = p1ops.phase_1_batched_attention_triton_op(tiny_s, tiny_q, EPS, num_active=S)
        torch.autograd.grad(out, (tiny_s, tiny_q), grad_outputs=torch.randn_like(out))
        fwd_cfg, bwd_cfg = cfg_str(fwd_k.best_config), cfg_str(bwd_k.best_config)
        print(f"  autotune, first call at 16 tokens: fwd {fwd_cfg}; bwd {bwd_cfg}; then full shape: "
              f"fwd {timed(fwd, iters):.3f} ms, bwd {timed(fwd_bwd, iters) - timed(fwd, iters):.3f} ms", flush=True)
        kcfg.set_autotune_configs(fwd_k, kcfg.forward_configs)
        kcfg.set_autotune_configs(bwd_k, kcfg.phase1_backward_configs)
        del src, gout, srcg
        torch.cuda.empty_cache()
    return 0


# ── roofline ────────────────────────────────────────────────────────────────────────────────────────────────────────


def timed_cold(fn: Callable[[], object], flush: torch.Tensor, iters: int, cold: bool = True) -> float:
    """Median ms of fn() over iters calls, each after an L2 flush (cold) or back-to-back (hot)."""
    out = []
    fn()
    for _ in range(iters):
        if cold:
            flush.fill_(1.0)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e))
    out.sort()
    return out[len(out) // 2]


def each_config(kernel, run: Callable[[], object], flush: torch.Tensor, iters: int) -> list[tuple[str, float]]:
    """Time `run` once per autotune config of `kernel` (one config at a time), cold."""
    saved = list(kernel.configs)
    res = []
    try:
        for cfg in saved:
            kernel.configs = [cfg]
            kernel.cache.clear()
            try:
                res.append((str(cfg), timed_cold(run, flush, iters)))
            except Exception as exc:  # an over-large tile can fail to compile; report and go on
                res.append((str(cfg), float("nan")))
                print(f"    config {cfg} failed: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
    finally:
        kernel.configs = saved
        kernel.cache.clear()
    return res


def cmd_roofline(a: argparse.Namespace) -> int:
    eps = torch.finfo(torch.float32).eps
    D, BT = a.hidden, a.mb * a.seq
    flush = torch.empty(512 * 1024 * 1024 // 4, device=DEVICE, dtype=torch.float32)
    g = torch.Generator(device=DEVICE).manual_seed(0)
    for S in (int(x) for x in a.depths.split(",")):
        src = torch.randn(S, a.mb, a.seq, D, device=DEVICE, generator=g).bfloat16()
        q = (torch.randn(1, D, device=DEVICE, generator=g) * 0.5).bfloat16()
        gout = torch.randn(1, a.mb, a.seq, D, device=DEVICE, generator=g).bfloat16()
        glse = torch.randn(1, a.mb, a.seq, device=DEVICE, generator=g) * 0.1
        prev = torch.randn_like(src)
        _, lse, irms, logits = p1ops._phase_1_batched_attention_forward_with_aux_triton_op(src, q, eps, S, False)
        stack_gb = src.numel() * 2 / 1e9
        row_gb = BT * D * 2 / 1e9
        print(f"== S={S} mb={a.mb}: stack {stack_gb:.3f} GB", flush=True)

        def report(name: str, ms: float, gb: float) -> None:
            print(f"  {name:58s} {ms * 1e3:8.1f} us  {gb:6.3f} GB  {gb / ms:6.2f} TB/s", flush=True)

        # torch roofline at the stack shape
        out = torch.empty_like(src)
        report("torch add (stack + stack -> stack) cold",
               timed_cold(lambda: torch.add(src, prev, out=out), flush, a.iters), 3 * stack_gb)
        report("torch copy (stack -> stack) cold", timed_cold(lambda: out.copy_(src), flush, a.iters), 2 * stack_gb)

        # v1 (default) backward: reads stack + grad_out, writes stack grad (bf16) + per-token fp32 query partials
        def v1():
            p1ops._batched_attention_backward_triton_op(src, q, lse, irms, logits, gout, glse, True, eps, S)

        v1_gb = 2 * stack_gb + row_gb + BT * D * 4 * 2 / 1e9
        report("v1 bwd (+ query reduce) cold", timed_cold(v1, flush, a.iters), v1_gb)
        report("v1 bwd (+ query reduce) hot (no flush)", timed_cold(v1, flush, a.iters, cold=False), v1_gb)
        if not a.skip_configs:
            for cfg, ms in each_config(p1k.phase_1_batched_attention_backward_kernel, v1, flush, a.iters):
                report(f"v1 {cfg[:52]}", ms, v1_gb)

        # v1 + the autograd add the chain replaces (unchained route = this pair)
        def v1_plus_add():
            v1()
            torch.add(src, prev, out=out)

        report("v1 bwd + stack add cold (= the unchained route)", timed_cold(v1_plus_add, flush, a.iters),
               v1_gb + 3 * stack_gb)

        # chained single-query backward (prev read): reads stack + prev + grad_out, writes stack grad (the
        # --attnres_stack_grad_chain route; compare with "v1 bwd + stack add", the unchained route it replaces)
        chain_gb = 3 * stack_gb + row_gb

        def chained():
            p1ops._batched_attention_backward_chained_triton_op(src, q, lse, irms, logits, gout, glse, True, eps, S,
                                                                prev)

        report("chained cold", timed_cold(chained, flush, a.iters), chain_gb)
        report("chained hot (no flush)", timed_cold(chained, flush, a.iters, cold=False), chain_gb)
        if not a.skip_configs:
            for cfg, ms in each_config(p1k.phase_1_route_chained_backward_kernel, chained, flush, a.iters):
                report(f"chained {cfg[:50]}", ms, chain_gb)
        del src, prev, out, gout
        torch.cuda.empty_cache()
    return 0


# ── CLI ─────────────────────────────────────────────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("variants", help="parity + timing of the forward and backward variants at a model's shapes")
    p.add_argument("--model_size", default="1b-tsumugi")
    p.add_argument("--mb", type=int, default=8)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--variants", default="v1,v2,torch")
    p.set_defaults(fn=cmd_variants)

    p = sub.add_parser("compiled", help="Triton-runtime vs inductor launch of the route kernels")
    p.add_argument("--depths", default="4,8")
    p.add_argument("--mb", type=int, default=4)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=1536)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--trace_dir", default="/dev/shm", help="where the per-path Chrome traces are written")
    p.set_defaults(fn=cmd_compiled)

    p = sub.add_parser("configs", help="every Phase-1 autotune config timed alone, and the autotuner's pick")
    p.add_argument("--depths", default="4,8")
    p.add_argument("--mb", type=int, default=8)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=1536)
    p.set_defaults(fn=cmd_configs)

    p = sub.add_parser("roofline", help="cold-cache roofline of the single-query Phase-1 backward")
    p.add_argument("--depths", default="6,8")
    p.add_argument("--mb", type=int, default=4)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=1536)
    p.add_argument("--iters", type=int, default=7)
    p.add_argument("--skip_configs", action="store_true", help="skip the per-autotune-config sweeps")
    p.set_defaults(fn=cmd_roofline)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in (*SUBCOMMANDS, "-h", "--help"):
        argv.insert(0, "variants")
    args = build_parser().parse_args(argv)
    if not torch.cuda.is_available():
        print("attnres_p1_bench needs a CUDA GPU", file=sys.stderr)
        return 2
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
