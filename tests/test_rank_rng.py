"""Training RNG records preserve each process's next draw without ties to a physical GPU index."""
from __future__ import annotations

import copy
from datetime import timedelta
import io
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kotodama.training.checkpoint import ShardedCheckpointManager, capture_rank_rng, restore_rank_rng
from kotodama.training.muon import HybridScheduler, MasterAdamW
from kotodama.training.train import _NoOpOptimizer
from rank_spawn import spawn_ranks  # noqa: E402

CPU = torch.device("cpu")


def test_weights_safe_round_trip_catches_one_extra_draw():
    with torch.random.fork_rng(devices=[]):
        record = capture_rank_rng(CPU)
        data = io.BytesIO()
        torch.save(record, data)
        expected = torch.randint(0, 65535, (16,))
        restore_rank_rng(record, CPU)
        torch.rand(1)
        assert not torch.equal(torch.randint(0, 65535, (16,)), expected)
        restored = torch.load(io.BytesIO(data.getvalue()), weights_only=True, map_location="cpu")
        restore_rank_rng(restored, CPU)
        assert torch.equal(torch.randint(0, 65535, (16,)), expected)


def test_legacy_resume_warns_once_and_keeps_the_launch_rng(caplog):
    state = torch.get_rng_state()
    restore_rank_rng(None, CPU)
    assert torch.equal(torch.get_rng_state(), state)
    assert caplog.text.count("no per-rank RNG state") == 1


@pytest.mark.parametrize("bad", ["version", "missing", "mapping", "gpu", "value", "empty", "size"])
def test_incompatible_rng_cannot_change_the_process(bad):
    record = capture_rank_rng(CPU)
    row = record["ranks"][0]
    if bad == "version":
        record["version"] = 99
    elif bad == "missing":
        del row["cpu"]
    elif bad == "mapping":
        row["rank"] = 1
    elif bad == "gpu":
        row["cuda"] = bytes(16)
    elif bad == "value":
        row["cpu"] = [0, 1]
    elif bad == "empty":
        row["cpu"] = b""
    elif bad == "size":
        row["cpu"] = bytes(10)
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="reset_rng_on_resume"):
        restore_rank_rng(record, CPU)
    assert torch.equal(before, torch.get_rng_state())


def _replicas(rank: int, root: Path, init_method: str) -> None:
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        groups = [dist.new_group([i]) for i in (0, 1)]
        model = torch.nn.Linear(4, 2)
        opt = MasterAdamW(model.parameters(), lr=1e-3)
        no_op = _NoOpOptimizer()
        schedule = HybridScheduler(no_op, opt, warmup_steps=1, total_steps=10)
        model(torch.ones(3, 4)).sum().backward()
        opt.step()
        torch.manual_seed(73 + rank)
        record = capture_rank_rng(CPU)
        expected = torch.rand(64)
        assert record["ranks"][0]["cpu"] != record["ranks"][1]["cpu"]
        manager = ShardedCheckpointManager(root / "shared", rank=rank, group=groups[rank], writer=(rank == 0))
        manager.save(1, model, no_op, opt, schedule, tokens_consumed=48, extra={"rank_rng": record})
        meta = manager.load_latest(model, no_op, opt, CPU)
        restore_rank_rng(meta["rank_rng"], CPU)
        assert torch.equal(expected, torch.rand(64))

        # One replica's bad record must not let the good peer take its next step.
        damaged = copy.deepcopy(meta["rank_rng"])
        if rank == 1:
            damaged["ranks"][1]["cpu"] = b""
        before = torch.get_rng_state()
        with pytest.raises(ValueError, match="rank 1"):
            restore_rank_rng(damaged, CPU)
        assert torch.equal(before, torch.get_rng_state())
        with pytest.raises(ValueError, match="disagree"):
            restore_rank_rng(None if rank == 0 else record, CPU)
    finally:
        dist.destroy_process_group()


def test_sharded_checkpoint_includes_nonwriting_replica(tmp_path, gloo_init_method):
    spawn_ranks(_replicas, args=(tmp_path, gloo_init_method), nprocs=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an active CUDA generator")
def test_cuda_round_trip_restores_both_local_generators():
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.random.fork_rng(devices=[device]):
        record = capture_rank_rng(device)
        expected_cpu = torch.rand(31)
        expected_gpu = torch.rand(37, device=device)
        torch.rand(1)
        torch.rand(1, device=device)
        restore_rank_rng(record, device)
        assert torch.equal(torch.rand(31), expected_cpu)
        assert torch.equal(torch.rand(37, device=device), expected_gpu)
