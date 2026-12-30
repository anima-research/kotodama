"""MXFP8Linear smoke: numerics vs bf16 reference, compile check, micro-bench.

Kernel-level smoke for MXFP8 linears. Tolerances are
DOCUMENTED expectations for an 8-bit format, not exactness claims: fwd
output and input grads should land within a few percent relative error of
bf16 on well-conditioned random inputs; weight grads slightly looser.
The real gates are the canary loss overlay and the proxy soak — this
script only proves the kernels run, differentiate, compile, and are in
the right numerical ballpark on B200.

Run in a throwaway venv (never modify the shared one):
  KOTODAMA_VENV=<venv with torchao cu128 build> tools/run_py.sh \
      scripts/utils/mxfp8_smoke.py

For a routing gradient check under compiled DDP, run with two visible GPUs in the same environment:
  tools/run_py.sh -m torch.distributed.run --standalone --nproc_per_node=2 scripts/utils/mxfp8_smoke.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from kotodama.model.mxfp8 import MXFP8_AVAILABLE, MXFP8Linear, convert_to_mxfp8_training  # noqa: E402

DEVICE = "cuda"
# Production 7B GEMM shapes: attn qkv/o (4096x4096-class) and MLP (4096<->14336)
SHAPES = [(4096, 4096), (4096, 14336), (14336, 4096)]
TOKENS = 16384  # MB=4 x T=4096


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def check_router_gradients(model: torch.nn.Module, names: list[str]) -> None:
    """Check the active internal reads individually. A nonzero final read alone can mask a broken backward."""
    parameters = dict(model.named_parameters())
    if not names:
        raise ValueError("Expected trainable routing parameters")
    bad = []
    for name in names:
        grad = parameters[name].grad
        if grad is None or not torch.isfinite(grad).all() or not torch.count_nonzero(grad):
            bad.append(name)
    if bad:
        raise RuntimeError(f"Missing, nonfinite or zero MXFP8 routing gradients: {bad}")


def _ddp_arm(rank: int, world: int, local_rank: int, steps: int) -> None:
    from torch.nn.parallel import DistributedDataParallel as DDP

    from kotodama import presets
    from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
    from kotodama.training import train

    # Keep a real layer width so that the projections exceed the DDP bucket cap.
    shape = presets.shape("1b-tsumugi")
    shape.update(num_layers=6, loop_start=1, loop_len=2, loop_times=2, vocab_size=8192,
                 attn_res=True, attn_res_boundaries=[0, 1, 3, 5], attn_res_energy_steps=steps,
                 attn_res_energy_impl="fused_block", attn_impl="sdpa", use_liger=False)
    torch.manual_seed(17)
    model = KotodamaModel(KotodamaModelConfig(**shape)).to(device="cuda", dtype=torch.bfloat16)
    if not convert_to_mxfp8_training(model):
        raise RuntimeError("The distributed smoke requires MXFP8 projections")
    queries = train.frozen_routing_queries(model)
    sigmas = train.frozen_energy_sigmas(model)
    if not queries or (steps and not sigmas):
        raise RuntimeError("Expected zero-initialized queries and enabled energy coefficients")
    options = argparse.Namespace(compile=True, attn_res=True, fp8=True, fp8_recipe="mxfp8", tp_size=1, fsdp2=False)
    with train.ddp_compile_context(options, world):
        model.compile_regions(scope="layer")
        ddp = DDP(model, device_ids=[local_rank], **train.ddp_options(options, find_unused=False))
        g = torch.Generator(device="cuda").manual_seed(290 + rank)
        ids = torch.randint(1, shape["vocab_size"], (2, 512), device="cuda", generator=g)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ddp(input_ids=ids, labels=ids)["loss"]
        loss.backward()
        check_router_gradients(model, queries + sigmas)
    if rank == 0:
        print(f"[PASS] DDP MXFP8, {steps} energy steps, {len(queries)} queries and {len(sigmas)} coefficients")


def main() -> int:
    if not MXFP8_AVAILABLE:
        print("FAIL: torchao mx_formats not importable in this venv")
        return 1
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        from kotodama.training import train

        rank, world, local = train.setup_distributed()
        try:
            for steps in (0, 2):
                _ddp_arm(rank, world, local, steps)
        finally:
            train.cleanup_distributed()
        return 0
    torch.cuda.init()
    print(f"device: {torch.cuda.get_device_name(0)}")
    all_ok = True

    for din, dout in SHAPES:
        g = torch.Generator(device=DEVICE).manual_seed(0)
        lin = torch.nn.Linear(din, dout, bias=False, device=DEVICE, dtype=torch.bfloat16)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(dout, din, device=DEVICE, generator=g) * din**-0.5)
        x = torch.randn(TOKENS, din, device=DEVICE, generator=g, dtype=torch.float32).to(torch.bfloat16)

        # bf16 reference fwd/bwd
        r_loss = torch.randn(TOKENS, dout, device=DEVICE, generator=g, dtype=torch.bfloat16)
        xr = x.clone().requires_grad_(True)
        ref = lin(xr)
        (ref * r_loss).sum().backward()
        gref_x, gref_w = xr.grad.clone(), lin.weight.grad.clone()
        lin.weight.grad = None

        mx = MXFP8Linear.from_float(lin)
        xm = x.clone().requires_grad_(True)
        out = mx(xm)
        (out * r_loss).sum().backward()

        e_out = rel_err(out, ref)
        e_gx = rel_err(xm.grad, gref_x)
        e_gw = rel_err(mx.weight.grad, gref_w)
        all_ok &= check(f"{din}x{dout} fwd", e_out < 5e-2, f"relnorm {e_out:.3e}")
        all_ok &= check(f"{din}x{dout} dgrad", e_gx < 5e-2, f"relnorm {e_gx:.3e}")
        all_ok &= check(f"{din}x{dout} wgrad", e_gw < 8e-2, f"relnorm {e_gw:.3e}")
        mx.weight.grad = None

    # converter scope check on a toy transformer-ish module
    toy = torch.nn.Sequential(
        torch.nn.Linear(4096, 14336, bias=False),
        torch.nn.Linear(14336, 4096, bias=False),
        torch.nn.Linear(100, 64, bias=False),  # not 32-divisible -> skipped
    ).to(DEVICE, torch.bfloat16)
    n = convert_to_mxfp8_training(toy)
    all_ok &= check("converter swaps eligible only", n == 2,
                    f"swapped {n}, [2] is {type(toy[2]).__name__}")

    # compile check: MXFP8Linear inside a compiled fn, fwd+bwd
    lin = torch.nn.Linear(4096, 4096, bias=False, device=DEVICE, dtype=torch.bfloat16)
    mx = MXFP8Linear.from_float(lin)

    r_c = torch.randn(TOKENS, 4096, device=DEVICE, dtype=torch.bfloat16)

    def f(x):
        return (mx(x) * r_c).mean()

    # VALUES under compile, not just execution (a run-only check passes on NaN grads):
    # compiled loss/grads must match eager-MXFP8 and be finite.
    res = {}
    for mode, fn in [("eager", f), ("compiled", torch.compile(f))]:
        x = torch.randn(TOKENS, 4096, device=DEVICE, dtype=torch.bfloat16)
        torch.manual_seed(3)
        xc = x.zero_().normal_().requires_grad_(True)
        try:
            loss = fn(xc)
            loss.backward()
            res[mode] = (loss.detach(), xc.grad, mx.weight.grad.clone())
            mx.weight.grad = None
        except Exception as exc:  # noqa: BLE001
            all_ok &= check(f"torch.compile fwd+bwd ({mode})", False, repr(exc)[:200])
            res[mode] = None
    if res.get("eager") is not None and res.get("compiled") is not None:
        finite = all(t.isfinite().all() for t in res["compiled"])
        e_l = rel_err(res["compiled"][0], res["eager"][0])
        e_gx = rel_err(res["compiled"][1], res["eager"][1])
        e_gw = rel_err(res["compiled"][2], res["eager"][2])
        all_ok &= check("compiled finite + ~eager", finite and max(e_l, e_gx, e_gw) < 2e-2,
                        f"finite={finite} loss {e_l:.2e} dgrad {e_gx:.2e} wgrad {e_gw:.2e}")

    # micro-bench vs bf16 and vs tensorwise Float8Linear (fwd+bwd walltime)
    from torchao.float8 import convert_to_float8_training

    print("\n=== micro-bench (fwd+bwd, 50 iters, 4096x14336 @ 16K tokens) ===")
    for name, factory in [
        ("bf16", lambda m: m),
        ("tensorwise", lambda m: (convert_to_float8_training(m), m)[1]),
        ("mxfp8", lambda m: (convert_to_mxfp8_training(m), m)[1]),
    ]:
        base = torch.nn.Sequential(
            torch.nn.Linear(4096, 14336, bias=False),
            torch.nn.Linear(14336, 4096, bias=False),
        ).to(DEVICE, torch.bfloat16)
        mod = factory(base)
        x = torch.randn(TOKENS, 4096, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        r_b = torch.randn(TOKENS, 4096, device=DEVICE, dtype=torch.bfloat16)
        for _ in range(10):
            (mod(x) * r_b).sum().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            (mod(x) * r_b).sum().backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 50 * 1e3
        print(f"  {name:11s}: {ms:7.3f} ms/iter")

    print("\n" + ("ALL PASS" if all_ok else "FAILURES PRESENT"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
