"""Start multi-rank test processes that end at os._exit once their work has succeeded.

A spawned rank that returns normally runs interpreter shutdown, where a Gloo thread that is still joinable can
abort the process ("terminate called without an active exception") after every assertion has passed. Ending a
successful rank with os._exit skips that shutdown. A rank that raises still exits through the usual path, so
torch.multiprocessing.spawn reports its traceback and a Process exits nonzero, as before.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

import torch.multiprocessing as mp


def run_then_exit(fn: Callable[..., Any], *args: Any) -> None:
    """Call ``fn(*args)``; after it returns, flush the standard streams and end the process with status 0."""
    fn(*args)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _rank(rank: int, fn: Callable[..., Any], args: Sequence[Any]) -> None:
    run_then_exit(fn, rank, *args)


def spawn_ranks(fn: Callable[..., Any], args: Sequence[Any] = (), nprocs: int = 1, join: bool = True) -> Any:
    """``torch.multiprocessing.spawn(fn, args, nprocs, join)``, where each successful rank ends at os._exit."""
    return mp.spawn(_rank, args=(fn, tuple(args)), nprocs=nprocs, join=join)
