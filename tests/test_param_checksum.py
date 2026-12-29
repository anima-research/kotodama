"""Cross-rank weight checksum: 0 for identical replicas, nonzero for a desync.

Two real gloo processes on CPU; rank 1 perturbs one weight on purpose."""
from __future__ import annotations


import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, gloo_init_method: str, desync: bool, out: "mp.Queue") -> None:
    dist.init_process_group("gloo", init_method=gloo_init_method, rank=rank, world_size=2)
    from kotodama.training.train import param_checksum_spread

    torch.manual_seed(0)
    model = torch.nn.Linear(16, 8)
    if desync and rank == 1:
        with torch.no_grad():
            model.weight[0, 0] += 1e-3
    out.put((rank, param_checksum_spread(model)))
    dist.destroy_process_group()


def _run(gloo_init_method: str, desync: bool) -> list[float]:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, gloo_init_method, desync, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    return [q.get(timeout=5)[1] for _ in range(2)]


def test_identical_replicas_have_zero_spread(gloo_init_method):
    assert _run(gloo_init_method, desync=False) == [0.0, 0.0]


def test_desynced_replica_is_detected(gloo_init_method):
    spreads = _run(gloo_init_method, desync=True)
    assert all(s > 0 for s in spreads)
