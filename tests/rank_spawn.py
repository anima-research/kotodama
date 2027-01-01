"""Run distributed test workers with process group cleanup outside the worker frame.

DDP reducers can own the last reference to a Gloo group. Dropping that reference from the reducer's
destructor can join a worker while holding the GIL that worker needs to release a tensor. Let the
rank function return with the group still registered, then close it. Only a successful rank skips
interpreter shutdown, where a joinable Gloo thread can otherwise abort the process.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
from typing import Any

import torch.distributed as dist
import torch.multiprocessing as mp


_TIMEOUT_S = 300
_deadline: ContextVar[tuple[str, float] | None] = ContextVar("rank_deadline", default=None)


@contextmanager
def rank_deadline(test: str) -> Iterator[None]:
    """Share one wall-time budget across every rank launch in a test, including checkpoint reloads."""
    token = _deadline.set((test, monotonic() + _TIMEOUT_S))
    try:
        yield
    finally:
        _deadline.reset(token)


def run_then_exit(fn: Callable[..., Any], *args: Any) -> None:
    """Tear down the group after the rank returns. Propagate worker and cleanup failures to spawn."""
    try:
        fn(*args)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _rank(rank: int, fn: Callable[..., Any], args: Sequence[Any]) -> None:
    run_then_exit(fn, rank, *args)


def spawn_ranks(fn: Callable[..., Any], args: Sequence[Any] = (), nprocs: int = 1, join: bool = True) -> Any:
    """Wait for every rank within the test budget. A caller requesting join=False owns the context."""
    target = (fn, tuple(args))
    if not join:
        return mp.spawn(_rank, args=target, nprocs=nprocs, join=False)

    name = getattr(fn, "__qualname__", type(fn).__name__)
    test, end = _deadline.get() or (os.environ.get("PYTEST_CURRENT_TEST", name), monotonic() + _TIMEOUT_S)
    if monotonic() >= end:
        raise TimeoutError(f"{test} exhausted its {_TIMEOUT_S}s rank budget before {name}")
    ctx = mp.spawn(_rank, args=target, nprocs=nprocs, join=False)
    try:
        # A join can return after just one child exits. Charge each wait to the same deadline.
        while not ctx.join(timeout=max(0.0, end - monotonic())):
            if monotonic() >= end:
                pending = ", ".join(f"rank {i} (pid {p.pid})" for i, p in enumerate(ctx.processes) if p.is_alive())
                raise TimeoutError(f"{test} exceeded {_TIMEOUT_S}s waiting for {name} on {pending or 'rank exit status'}")
    except BaseException as error:
        # A native destructor can hold the GIL indefinitely. Reap the children even on a parent interruption.
        for p in ctx.processes:
            if p.is_alive():
                p.kill()
        for p in ctx.processes:
            p.join(timeout=5)
            if p.is_alive():
                error.add_note(f"Worker {p.pid} did not exit after kill")
        raise
