"""AsyncCheckpointManager rotation when a persist to disk fails (a full disk): the checkpoints already on disk stay."""

from __future__ import annotations

import errno
import shutil

import torch

from kotodama.training import checkpoint
from kotodama.training.checkpoint import AsyncCheckpointManager


def _disk_steps(d) -> list[int]:
    return sorted(int(p.name[5:13]) for p in d.glob("step_*.pt*") if not p.name.endswith(".tmp"))


def _manager(tmp_path, keep: int = 2) -> AsyncCheckpointManager:
    return AsyncCheckpointManager(str(tmp_path / "ckpt"), rank=0, keep_last_n=keep,
                                  shm_dir=str(tmp_path / "shm"), compress=False)


def test_a_failed_persist_keeps_the_disk_checkpoints(tmp_path, monkeypatch):
    mgr = _manager(tmp_path)
    try:
        for step in (100, 200):
            mgr._process_item((step, {"w": torch.full((4,), float(step))}))
        assert _disk_steps(mgr.checkpoint_dir) == [100, 200]

        real_copy = shutil.copy2

        def full_disk(src, dst, *a, **k):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(checkpoint.shutil, "copy2", full_disk)
        for step in (300, 400):
            mgr._process_item((step, {"w": torch.full((4,), float(step))}))
        # Two failed persists in a row: the two durable checkpoints are still on disk.
        assert _disk_steps(mgr.checkpoint_dir) == [100, 200]

        monkeypatch.setattr(checkpoint.shutil, "copy2", real_copy)
        mgr._process_item((500, {"w": torch.full((4,), 500.0)}))
        # Once a new checkpoint reaches disk, the oldest durable one rotates out.
        assert _disk_steps(mgr.checkpoint_dir) == [200, 500]
        # SHM holds only the newest keep_last_n.
        assert sorted(int(p.name[5:13]) for p in mgr.shm_dir.glob("step_*.pt")) == [400, 500]
    finally:
        mgr.shutdown()


def test_normal_rotation_is_unchanged(tmp_path):
    mgr = _manager(tmp_path)
    try:
        for step in (100, 200, 300, 400):
            mgr._process_item((step, {"w": torch.zeros(2)}))
        assert _disk_steps(mgr.checkpoint_dir) == [300, 400]
        assert sorted(int(p.name[5:13]) for p in mgr.shm_dir.glob("step_*.pt")) == [300, 400]
    finally:
        mgr.shutdown()
