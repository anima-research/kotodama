"""The FSDP2 parity gate needs complete, finite observations from every arm."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from scripts.utils import fsdp2_parity as gate


def _line(i: int, g: str = "1.0", loss: str = "2.0") -> str:
    return f"step={i}/8 | loss={loss} | z_loss=0 | grad_norm={g} | tok/s=10\n"


def _fixture(path: Path) -> None:
    (path / "weights").mkdir(parents=True)
    accum = 2 if path.name == "noise" else 1
    micro = 2 // accum
    (path / "train.log").write_text(
        f"Training: 8 steps, {accum} grad_accum, 32 tokens/step\n"
        + "".join(f"batch-hash step=0 micro={i} shape=({micro}, 8) digests=aaaa{i},bbbb{i}\n"
                  for i in range(accum))
        + "step-multiset step=0 windows=4 digest=abc0 moved=0.00\n"
        + "".join(_line(i) for i in range(8)))
    shared = torch.ones(3, 4)
    for step in (0, 1, 7):
        torch.save({"model": {"a": shared, "b": shared, "c": torch.ones(4)},
                    "step": step, "tokens_consumed": (step + 1) * 32},
                   path / "weights" / f"step_{step:08d}.pt")


def _read(tmp_path, monkeypatch):
    args = ["fsdp2_parity", "--world", "2", "--out", str(tmp_path / "result.md")]
    for name in ("ref", "noise", "test"):
        args.extend([f"--{name}", str(tmp_path / name)])
    monkeypatch.setattr(sys, "argv", args)
    return gate.main()


@pytest.mark.parametrize("defect", ["nan", "inf", "missing", "all_short", "duplicate", "bad_alias",
                                    "bad_shape", "no_final_weights", "bad_weights", "large_finite", "clean",
                                    "noise_rank", "noise_missing", "noise_windows", "same_test", "noise_same",
                                    "stale_save", "wrong_tokens", "no_noise_digest", "no_test_multiset",
                                    "borrowed_weights", "empty_digest", "bad_snapshot"])
def test_gate(tmp_path, monkeypatch, defect):
    for name in ("ref", "noise", "test"):
        _fixture(tmp_path / name)
    target = tmp_path / "test"
    file = target / "train.log"
    if defect in ("nan", "inf", "large_finite"):
        grad = "100" if defect == "large_finite" else defect
        file.write_text(file.read_text().replace(_line(7), _line(7, grad)))
    elif defect == "missing":
        file.write_text(file.read_text().replace(_line(2), ""))
    elif defect == "duplicate":
        file.write_text(file.read_text() + _line(7))
    elif defect == "all_short":
        for log in tmp_path.glob("*/train.log"):
            log.write_text(log.read_text().replace(_line(7), ""))
    elif defect == "no_final_weights":
        for fp in tmp_path.glob("*/weights/step_00000007.pt"):
            fp.unlink()
    elif defect in ("noise_rank", "noise_missing", "noise_windows", "no_noise_digest"):
        noise = tmp_path / "noise/train.log"
        rows = noise.read_text()
        if defect == "noise_rank":
            rows = rows.replace("bbbb0", "bbbb0,cccc0")
        if defect == "noise_windows":
            rows = rows.replace("abc0", "dddd")
        if defect == "noise_missing":
            rows = "".join(r for r in rows.splitlines(True) if "micro=1" not in r)
        if defect == "no_noise_digest":
            rows = "".join(r for r in rows.splitlines(True) if "batch-hash" not in r)
        noise.write_text(rows)
    elif defect == "no_test_multiset":
        file.write_text("".join(r for r in file.read_text().splitlines(True) if "multiset" not in r))
    elif defect in ("same_test", "noise_same"):
        arm = tmp_path / ("test" if defect == "same_test" else "noise")
        arm.rename(tmp_path / "unused")
        arm.symlink_to(tmp_path / "ref", target_is_directory=True)
    elif defect == "borrowed_weights":
        borrowed = target / "weights" / "step_00000007.pt"
        borrowed.unlink()
        borrowed.hardlink_to(tmp_path / "ref" / "weights" / borrowed.name)
    elif defect == "empty_digest":
        for log in tmp_path.glob("*/train.log"):
            log.write_text(log.read_text().replace("bbbb0", ""))
    elif defect == "bad_snapshot":
        torch.save([], target / "weights" / "step_00000007.pt")
    elif defect in ("stale_save", "wrong_tokens"):
        saved = target / "weights" / "step_00000007.pt"
        obj = torch.load(saved, weights_only=False)
        obj["step" if defect == "stale_save" else "tokens_consumed"] = 0
        torch.save(obj, saved)
    elif defect in ("bad_alias", "bad_shape", "bad_weights"):
        saved = target / "weights" / "step_00000007.pt"
        obj = torch.load(saved, weights_only=False)
        if defect == "bad_alias":
            obj["model"]["b"] = torch.zeros(3, 4)
        elif defect == "bad_shape":
            obj["model"]["c"] = torch.ones(1, 4)
        else:
            obj["model"]["c"][3] = float("nan")
        torch.save(obj, saved)
    assert _read(tmp_path, monkeypatch) == int(defect != "clean")
    assert ("**VERDICT: PASS**" in (tmp_path / "result.md").read_text()) == (defect == "clean")


def test_matching_legacy_logs_without_window_multisets(tmp_path, monkeypatch):
    for name in ("ref", "noise", "test"):
        _fixture(tmp_path / name)
        path = tmp_path / name / "train.log"
        path.write_text("".join(r for r in path.read_text().splitlines(True) if "multiset" not in r))
    assert _read(tmp_path, monkeypatch) == 0


def test_g9_exits_on_the_first_failed_arm(tmp_path):
    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts" / "utils"
    scripts.mkdir(parents=True)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/_env.sh").write_text(":\n")
    wrapper = scripts / "fsdp2_g9.sh"
    shutil.copyfile(root / "scripts/utils/fsdp2_g9.sh", wrapper)
    arm = scripts / "fsdp2_gate.sh"
    arm.write_text('#!/bin/bash\necho "$1" >>calls\nexit 42\n')
    arm.chmod(0o755)
    result = subprocess.run(["bash", str(wrapper), "out", "stream.bin", "8"], cwd=tmp_path,
                            env={**os.environ, "NNODES": "1", "NPROC_PER_NODE": "2"})
    assert result.returncode == 42
    assert (tmp_path / "calls").read_text() == "ddp\n"


@pytest.mark.parametrize(("mismatch", "expected"), [("", 0), ("b", 1), ("bc", 2), ("stale", 1), ("wrong_total", 1)])
def test_resume_verdict(tmp_path, mismatch, expected):
    for name in "abc":
        d = tmp_path / name
        (d / "weights").mkdir(parents=True)
        start = 9 if name == "b" else 0
        (d / "train.log").write_text("Training: 16 steps, 1 grad_accum, 32 tokens/step\n"
                                     + "".join(_line(i).replace("/8 ", "/16 ") for i in range(start, 16)))
        torch.save({"model": {"w": torch.tensor([float(mismatch in ("b", "bc") and name in mismatch)])},
                    "step": 14 if name == "b" and mismatch == "stale" else 15,
                    "tokens_consumed": 480 if name == "b" and mismatch == "wrong_total" else 512},
                   d / "weights" / "step_00000015.pt")
    assert gate.resume_verdict(tmp_path) == expected
