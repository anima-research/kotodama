"""Restart requires a generation shared by all replicas. Anchors follow the rolling checkpoint layout."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kotodama.training.checkpoint import CheckpointManager, ShardedCheckpointManager
from kotodama.training.muon import HybridScheduler, MasterAdamW
from kotodama.training.train import _NoOpOptimizer
from rank_spawn import spawn_ranks  # noqa: E402


def _generation_worker(rank: int, root: Path) -> None:
    dist.init_process_group("gloo", init_method=f"file://{root / 'init'}", rank=rank, world_size=2)
    try:
        groups = [dist.new_group([node]) for node in range(2)]
        local = root / f"node{rank}"
        mgr = ShardedCheckpointManager(local, rank=rank, group=groups[rank], keep_last_n=1)
        assert mgr.latest() is None
        # The metadata marker is present on each node, but at different steps.
        mine = local / f"step_{rank + 3:08d}.dcp"
        mine.mkdir()
        (mine / mgr.META).touch()
        (mine / ".metadata").touch()
        with pytest.raises(RuntimeError, match="no common"):
            mgr.latest()
        common = local / "step_00000000.dcp"
        common.mkdir()
        (common / mgr.META).touch()
        (common / ".metadata").touch()
        assert mgr.latest() == common
        # An interrupted later save must not consume the only retention slot on a replica.
        model, opt = _adam_model()
        blank = _NoOpOptimizer()
        sched = HybridScheduler(blank, opt, warmup_steps=1, total_steps=10)
        mgr.save(2, model, blank, opt, sched)
        assert mgr.latest() == local / "step_00000002.dcp"
        assert mine.exists()
        # An error after the other replica has published rolls both replicas back to the old generation.
        rename = Path.rename

        def fail_one_replica(path, target):
            if rank == 1 and path.name.endswith(".dcp.tmp"):
                raise OSError("local metadata disk full")
            return rename(path, target)

        with patch.object(Path, "rename", fail_one_replica):
            with pytest.raises(RuntimeError, match="local metadata disk full"):
                mgr.save(2, model, blank, opt, sched, tokens_consumed=100)
        meta = mgr.load_latest(model, blank, opt, torch.device("cpu"))
        assert meta["tokens_consumed"] == 0
        assert not list(local.glob("*.old"))
        mgr.save(2, model, blank, opt, sched, tokens_consumed=200)
        assert mgr.load_latest(model, blank, opt, torch.device("cpu"))["tokens_consumed"] == 200
        # Step 3 exists on rank zero only. Both ranks must refuse it before entering DCP.
        with pytest.raises(RuntimeError, match="already exists"):
            mgr.save(3, model, blank, opt, sched)
        assert not (local / "step_00000003.dcp.tmp").exists()
        # Matching directory names cannot establish the same generation.
        if rank == 1:
            path = local / "step_00000002.dcp" / mgr.META
            meta = torch.load(path, weights_only=False)
            meta["generation_id"] = "unrelated"
            torch.save(meta, path)
        with pytest.raises(ValueError, match="inconsistent checkpoint metadata"):
            mgr.load_latest(model, blank, opt, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


def test_disjoint_local_checkpoints_refuse_a_fresh_start(tmp_path):
    spawn_ranks(_generation_worker, args=(tmp_path,), nprocs=2)


def test_incomplete_published_directory_is_not_a_fresh_run(tmp_path):
    mgr = ShardedCheckpointManager(tmp_path)
    (tmp_path / "step_00000008.dcp.tmp").mkdir()
    assert mgr.latest() is None
    (tmp_path / "step_00000009.dcp").mkdir()
    with pytest.raises(RuntimeError, match="missing metadata"):
        mgr.latest()


def _adam_model():
    torch.manual_seed(1)
    model = torch.nn.Linear(4, 3)
    adam = MasterAdamW(model.parameters(), lr=1e-3)
    return model, adam


def test_sharded_adam_only_round_trip(tmp_path):
    model, opt = _adam_model()
    blank = _NoOpOptimizer()
    sched = HybridScheduler(blank, opt, warmup_steps=1, total_steps=10)
    x = torch.ones(1, 4)

    def update(m, optimizer):
        optimizer.zero_grad()
        m(x).sum().backward()
        optimizer.step()

    update(model, opt)
    mgr = ShardedCheckpointManager(tmp_path, rank=0)
    mgr.save(1, model, blank, opt, sched, tokens_consumed=16)
    other, other_opt = _adam_model()
    state = mgr.load_latest(other, blank, other_opt, torch.device("cpu"))
    assert state["tokens_consumed"] == 16
    update(model, opt)
    update(other, other_opt)
    for actual, expected in zip(other.parameters(), model.parameters(), strict=True):
        assert torch.equal(actual, expected)


def test_crash_between_replacement_renames_is_not_a_fresh_start(tmp_path):
    model, opt = _adam_model()
    blank = _NoOpOptimizer()
    sched = HybridScheduler(blank, opt, warmup_steps=1, total_steps=10)
    manager = ShardedCheckpointManager(tmp_path)
    path = manager.save(1, model, blank, opt, sched, tokens_consumed=16)
    old = path.with_name(path.name + ".old")
    path.rename(old)
    (tmp_path / (path.name + ".tmp")).mkdir()
    for loader in (manager, CheckpointManager(tmp_path)):
        with pytest.raises(RuntimeError, match="Unresolved sharded"):
            loader.load_latest(model, blank, opt, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="Unresolved sharded"):
        manager.save(1, model, blank, opt, sched)
    assert (old / "meta.pt").is_file()
    old.rename(path)
    assert manager.load_latest(model, blank, opt, torch.device("cpu"))["tokens_consumed"] == 16


def _shared_worker(rank: int, root: Path) -> None:
    dist.init_process_group("gloo", init_method=f"file://{root / 'shared'}", rank=rank, world_size=2)
    try:
        model, opt = _adam_model()
        blank = _NoOpOptimizer()
        sched = HybridScheduler(blank, opt, warmup_steps=1, total_steps=10)
        mgr = ShardedCheckpointManager(root / "dcp", rank=rank, keep_last_n=1)
        rename = Path.rename

        def delayed_rename(self, target):
            if self.name.endswith(".dcp.tmp"):
                time.sleep(0.2)
            return rename(self, target)

        with patch.object(Path, "rename", delayed_rename):
            mgr.save(1, model, blank, opt, sched)
        assert mgr.latest() == root / "dcp/step_00000001.dcp"
        # A failed final rename or disk write must reach peers waiting for publication.
        def refuse_final_rename(self, target):
            if self.name.endswith(".dcp.tmp"):
                raise OSError("rename denied")
            return rename(self, target)

        with patch.object(Path, "rename", refuse_final_rename):
            with pytest.raises(RuntimeError, match="rename denied"):
                mgr.save(2, model, blank, opt, sched)
        with patch.object(Path, "rename", side_effect=OSError("internal rename denied")):
            with pytest.raises(RuntimeError, match="internal rename denied"):
                mgr.save(2, model, blank, opt, sched)
        assert mgr.latest() == root / "dcp/step_00000001.dcp"
        plain = CheckpointManager(root / "plain", rank=rank, keep_last_n=1)
        with patch("torch.save", side_effect=OSError("save denied")):
            with pytest.raises(RuntimeError, match="save denied"):
                plain.save(2, model, blank, opt, sched)
        # Different local filenames must fail before ranks can take different decompression paths.
        local = root / f"view{rank}"
        local.mkdir()
        (local / f"step_{rank:08d}.pt").touch()
        with pytest.raises(RuntimeError, match="differ across ranks"):
            CheckpointManager(local, rank=rank).load_latest(model, blank, opt, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


def test_shared_checkpoint_publication(tmp_path):
    spawn_ranks(_shared_worker, args=(tmp_path,), nprocs=2)


def test_sharded_checkpoint_cannot_hide_newer_plain_step(tmp_path):
    model, opt = _adam_model()
    blank = _NoOpOptimizer()
    sched = HybridScheduler(blank, opt, warmup_steps=1, total_steps=10)
    sharded = ShardedCheckpointManager(tmp_path, rank=0)
    sharded.save(1, model, blank, opt, sched)
    (tmp_path / "step_00000002.pt.zst").touch()
    with pytest.raises(RuntimeError, match="unsharded"):
        sharded.load_latest(model, blank, opt, torch.device("cpu"))
