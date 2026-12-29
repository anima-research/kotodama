"""train.unwrap_ddp: work on some ranks only (the rank-0 geometric monitor) runs on the module inside the DDP wrapper,
so it issues no collective that the other ranks never join (CPU, gloo)."""

from __future__ import annotations

import datetime
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from kotodama.training.train import check_rank_batches_distinct, unwrap_ddp
from rank_spawn import spawn_ranks  # noqa: E402


def test_unwrap_ddp_returns_the_inner_module_and_leaves_a_plain_model(tmp_path):
    plain = torch.nn.Linear(4, 4)
    assert unwrap_ddp(plain) is plain
    spawn_ranks(_single_worker, args=(str(tmp_path / "pg-single"),), nprocs=1)


def _exit_passing_rank() -> None:
    """End a rank that passed without the interpreter's teardown. Freeing a DDP wrapper there can drop the last
    reference to a gloo process group, whose destructor joins gloo's worker thread while holding the GIL, as that
    thread waits for the GIL to free a finished collective: the rank never exits. So: drain the queue, destroy the
    group, and leave."""
    dist.barrier()
    dist.destroy_process_group()
    os._exit(0)


def _single_worker(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=0, world_size=1)
    inner = torch.nn.Linear(4, 4)
    model = DDP(inner)
    assert unwrap_ddp(model) is inner
    _exit_passing_rank()


def _probe_then_guard_worker(rank: int, world: int, init_file: str) -> None:
    # The pattern of a training step: rank 0 alone runs a probe forward (the geometric monitor), then every rank
    # enters the rank-data guard's all_gather. Through the wrapper the probe's buffer broadcast would pair with the
    # guard and the job would hang; through unwrap_ddp the guard completes.
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=30))
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.BatchNorm1d(8))  # a buffer DDP would broadcast
    model = DDP(net)
    x = torch.randn(4, 8)
    model(x).sum().backward()  # one ordinary DDP step on every rank
    if rank == 0:
        with torch.no_grad():
            unwrap_ddp(model)(x)
    ids = torch.full((2, 16), rank, dtype=torch.long)
    digests = check_rank_batches_distinct(ids, None, torch.device("cpu"), step=1, micro=0)
    assert len(digests) == world and len(set(digests)) == world
    _exit_passing_rank()


def test_a_rank0_probe_through_unwrap_ddp_lets_the_next_collective_complete(tmp_path: Path):
    spawn_ranks(_probe_then_guard_worker, args=(2, str(tmp_path / "pg-probe")), nprocs=2)
