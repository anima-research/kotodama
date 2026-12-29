"""Multi-rank resume from a compressed (.pt.zst) checkpoint, under the async and the sync checkpoint manager: every
rank loads the same state, and the decompressed temp file is gone afterwards. (Every rank decompressing with zstd -f
into one shared path and unlinking it kills rank 1 with FileNotFoundError.)"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kotodama.training.checkpoint import AsyncCheckpointManager, CheckpointManager

WORLD = 2


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Linear(8, 4)


def _write_compressed_ckpt(d: Path) -> torch.nn.Module:
    m = _model()
    with torch.no_grad():
        m.weight.add_(1.0)
    muon = torch.optim.SGD(m.parameters(), lr=0.1)
    adamw = torch.optim.AdamW(m.parameters(), lr=0.1)
    p = d / "step_00000599.pt"
    torch.save({"model": m.state_dict(), "muon_optimizer": muon.state_dict(),
                "adamw_optimizer": adamw.state_dict(), "step": 599,
                "tokens_consumed": 123}, p)
    subprocess.run(["zstd", "-q", "--rm", str(p)], check=True)
    return m


def _free_port() -> int:
    """A port the OS reports free: parallel test workers each get their own rendezvous port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, ckpt_dir: str, shm_dir: str, port: int, out_dir: str, manager: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        import kotodama.training.checkpoint as ck
        real_run, calls = ck.subprocess.run, []
        ck.subprocess.run = lambda cmd, *a, **k: (calls.append("decomp" if "-d" in cmd else cmd[0]), real_run(cmd, *a, **k))[1]
        m = _model()
        muon = torch.optim.SGD(m.parameters(), lr=0.1)
        adamw = torch.optim.AdamW(m.parameters(), lr=0.1)
        mgr = (AsyncCheckpointManager(ckpt_dir, rank=rank, keep_last_n=1, shm_dir=shm_dir) if manager == "async"
               else CheckpointManager(ckpt_dir, rank=rank, keep_last_n=1))
        state = mgr.load_latest(m, muon, adamw, torch.device("cpu"))
        assert state is not None and state["step"] == 599
        torch.save(m.state_dict(), Path(out_dir) / f"rank{rank}.pt")
        (Path(out_dir) / f"zstd_calls{rank}").write_text(str(calls.count("decomp")))
        if hasattr(mgr, "shutdown"):
            mgr.shutdown()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd binary not installed")
@pytest.mark.parametrize("manager", ["async", "sync"])
def test_multirank_resume_from_zst(tmp_path, manager):
    ckpt_dir = tmp_path / "ckpt"; ckpt_dir.mkdir()
    ref = _write_compressed_ckpt(ckpt_dir)
    port = _free_port()
    mp.spawn(_worker, args=(str(ckpt_dir), str(tmp_path / "shm"), port, str(tmp_path), manager),
             nprocs=WORLD, join=True)
    for r in range(WORLD):
        got = torch.load(tmp_path / f"rank{r}.pt")
        assert all(torch.equal(got[k], ref.state_dict()[k]) for k in got)
    # only rank 0 decompresses (concurrent zstd -f into one path = torn file / unlink race)
    assert [(tmp_path / f"zstd_calls{r}").read_text() for r in range(WORLD)] == ["1", "0"]
    assert sorted(p.name for p in ckpt_dir.iterdir()) == ["step_00000599.pt.zst"]  # no temp left


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd binary not installed")
def test_sync_manager_takes_the_newest_step_across_pt_and_zst(tmp_path):
    ref = _write_compressed_ckpt(tmp_path)  # step 599, compressed
    m = _model()
    torch.save({"model": m.state_dict(), "muon_optimizer": torch.optim.SGD(m.parameters(), lr=0.1).state_dict(),
                "adamw_optimizer": torch.optim.AdamW(m.parameters(), lr=0.1).state_dict(), "step": 500},
               tmp_path / "step_00000500.pt")
    got = _model()
    state = CheckpointManager(tmp_path, keep_last_n=0).load_latest(
        got, torch.optim.SGD(got.parameters(), lr=0.1), torch.optim.AdamW(got.parameters(), lr=0.1),
        torch.device("cpu"))
    assert state is not None and state["step"] == 599
    assert all(torch.equal(got.state_dict()[k], v) for k, v in ref.state_dict().items())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step_00000500.pt", "step_00000599.pt.zst"]


def _slow_rank_worker(rank: int, path: str, port: int, out_dir: str) -> None:
    """--resume_weights / --resume_warm / --resume_nca load: rank 1 opens the file 0.5 s after rank 0 has read it."""
    import time

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        import kotodama.training.checkpoint as ck
        if rank == 1:
            real_load = ck.torch.load
            ck.torch.load = lambda *a, **k: (time.sleep(0.5), real_load(*a, **k))[1]
        state = ck.load_checkpoint_file(Path(path), torch.device("cpu"), rank)
        torch.save(state["model"], Path(out_dir) / f"slow{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd binary not installed")
def test_weights_load_from_zst_waits_for_every_rank_before_removing_the_temp(tmp_path):
    ckpt_dir = tmp_path / "ckpt"; ckpt_dir.mkdir()
    ref = _write_compressed_ckpt(ckpt_dir)
    sibling = ckpt_dir / "step_00000599.pt"  # an uncompressed file of the same name is neither overwritten nor removed
    torch.save({"model": {}}, sibling)
    sibling_bytes = sibling.read_bytes()
    port = _free_port()
    mp.spawn(_slow_rank_worker, args=(str(ckpt_dir / "step_00000599.pt.zst"), port, str(tmp_path)),
             nprocs=WORLD, join=True)
    for r in range(WORLD):
        got = torch.load(tmp_path / f"slow{r}.pt")
        assert all(torch.equal(got[k], ref.state_dict()[k]) for k in ref.state_dict())
    assert sorted(p.name for p in ckpt_dir.iterdir()) == ["step_00000599.pt", "step_00000599.pt.zst"]
    assert sibling.read_bytes() == sibling_bytes
