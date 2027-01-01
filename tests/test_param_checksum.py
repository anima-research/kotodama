"""Cross-rank weight checksum: 0 for identical replicas, nonzero for a desync.

Two real gloo processes on CPU; rank 1 perturbs one weight on purpose."""
from __future__ import annotations

import torch
import torch.distributed as dist

from rank_spawn import spawn_ranks


def _worker(rank: int, gloo_init_method: str, desync: bool) -> None:
    dist.init_process_group("gloo", init_method=gloo_init_method, rank=rank, world_size=2)
    from kotodama.training.train import param_checksum_spread

    torch.manual_seed(0)
    model = torch.nn.Linear(16, 8)
    if desync and rank == 1:
        with torch.no_grad():
            model.weight[0, 0] += 1e-3
    spread = param_checksum_spread(model)
    if desync:
        assert spread > 0
    else:
        assert spread == 0.0


def test_identical_replicas_have_zero_spread(gloo_init_method):
    spawn_ranks(_worker, args=(gloo_init_method, False), nprocs=2)


def test_desynced_replica_is_detected(gloo_init_method):
    spawn_ranks(_worker, args=(gloo_init_method, True), nprocs=2)
