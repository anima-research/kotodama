"""Compressed and plain checkpoints sharing a stem are independent files."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from kotodama import ckpt
from kotodama.training.checkpoint import CheckpointManager, load_checkpoint_file


def _sample(path: Path) -> None:
    model = torch.nn.Linear(2, 2)
    torch.save({"model": model.state_dict(), "step": 9, "tokens_consumed": 120,
                "muon_optimizer": torch.optim.SGD([model.weight], lr=0.1).state_dict(),
                "adamw_optimizer": torch.optim.AdamW([model.bias], lr=0.001).state_dict()}, path)


def test_info_knows_the_training_optimizer_keys(tmp_path):
    path = tmp_path / "model.pt"
    _sample(path)
    assert ckpt.info(path)["has_optimizer"]


@pytest.fixture()
def pair(tmp_path, monkeypatch):
    pytest.importorskip("zstandard")
    if shutil.which("zstd") is None:
        pytest.skip("zstd is unavailable")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "cache"))
    (tmp_path / "cache").mkdir()
    pt = tmp_path / "step_00000009.pt"
    _sample(pt)
    zst = pt.with_suffix(".pt.zst")
    subprocess.run(["zstd", "-q", "-T1", str(pt), "-o", str(zst)], check=True)
    return pt, zst


def test_cache_cannot_substitute_the_neighbor(pair):
    pt, zst = pair
    pt.write_bytes(b"unrelated")
    assert torch.load(ckpt.decompress_cached(zst), weights_only=False)["step"] == 9
    assert pt.read_bytes() == b"unrelated"


def test_training_expands_only_to_a_private_file(pair):
    pt, zst = pair
    pt.write_bytes(b"unrelated")
    before = set(pt.parent.iterdir())
    assert load_checkpoint_file(zst, torch.device("cpu"))["step"] == 9
    assert pt.read_bytes() == b"unrelated"
    assert set(pt.parent.iterdir()) == before
    zst.write_bytes(b"invalid")
    with pytest.raises(RuntimeError, match="Cannot decompress"):
        load_checkpoint_file(zst, torch.device("cpu"))
    assert set(pt.parent.iterdir()) == before
    assert pt.read_bytes() == b"unrelated"


def test_two_jobs_can_open_the_same_compressed_file(pair, monkeypatch):
    # Interleave two jobs at the point where the first has expanded the input but has yet to open it.
    pt, zst = pair
    original = torch.load
    second = []
    expansions = []

    def overlap(path, *args, **kwargs):
        expansions.append(path)
        if len(expansions) == 1:
            second.append(load_checkpoint_file(zst, "cpu")["step"])
        return original(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", overlap)
    before = set(pt.parent.iterdir())
    assert load_checkpoint_file(zst, "cpu")["step"] == 9
    assert second == [9] and len(set(expansions)) == 2
    assert set(pt.parent.iterdir()) == before


def test_ambiguous_auto_resume_is_refused(pair):
    pt, _ = pair
    with pytest.raises(RuntimeError, match="Multiple checkpoints"):
        CheckpointManager(pt.parent).load_latest(*_load_args())


def test_misnamed_resume_cannot_outrank_new_work(tmp_path):
    _sample(tmp_path / "step_00000099.pt")
    with pytest.raises(ValueError, match="contains step 9, expected 99"):
        CheckpointManager(tmp_path).load_latest(*_load_args())


def test_compressed_strip_keeps_plain_source(pair):
    pt, _ = pair
    src = pt.with_name("full.pt")
    pt.rename(src)
    before = src.read_bytes()
    output = ckpt.strip(src, src.with_suffix(".pt.zst"))
    assert src.read_bytes() == before
    assert ckpt.load(output)["step"] == 9
    assert not ckpt.info(output)["has_optimizer"]


def test_compression_failure_keeps_input_and_leaves_no_output(pair, monkeypatch):
    pt, _ = pair
    dst = pt.with_name("export.pt.zst")
    sibling = dst.with_suffix("")
    sibling.write_bytes(b"owned")

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "zstd")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        ckpt.strip(pt, dst)
    assert not dst.exists()
    assert sibling.read_bytes() == b"owned"


def test_synchronous_resume_can_find_a_compressed_step(pair):
    pt, zst = pair
    pt.unlink()
    mgr = CheckpointManager(zst.parent)
    state = mgr.load_latest(*_load_args())
    assert state is not None and state["step"] == 9
    assert not pt.exists()


def test_save_cannot_create_an_ambiguous_step(pair):
    pt, zst = pair
    pt.unlink()
    mgr = CheckpointManager(zst.parent)
    before = zst.read_bytes()
    model, first, second, _ = _load_args()
    from kotodama.training.muon import HybridScheduler

    sched = HybridScheduler(first, second, warmup_steps=1, total_steps=10)
    with pytest.raises(RuntimeError, match="already exists"):
        mgr.save(9, model, first, second, sched)
    assert zst.read_bytes() == before and not pt.exists()


def test_unsharded_resume_fails_on_sharded_directory(tmp_path):
    folder = tmp_path / "step_00000009.dcp"
    folder.mkdir()
    (folder / "meta.pt").touch()
    with pytest.raises(RuntimeError, match="sharded"):
        CheckpointManager(tmp_path).load_latest(*_load_args())


def _load_args():
    model = torch.nn.Linear(2, 2)
    return (model, torch.optim.SGD([model.weight], lr=0.1),
            torch.optim.AdamW([model.bias], lr=0.001), torch.device("cpu"))
