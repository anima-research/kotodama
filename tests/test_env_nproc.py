"""tools/_env.sh sets the launchers' rank count from the scheduler's GPU allocation."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ENV_SH = Path(__file__).resolve().parents[1] / "tools" / "_env.sh"


def _nproc(tmp_path: Path, **env: str) -> str:
    base = {k: v for k, v in os.environ.items() if k not in ("KOTODAMA_NPROC", "CUDA_VISIBLE_DEVICES", "KOTODAMA_VENV")}
    base.update(KOTODAMA_WORKDIR=str(tmp_path), KOTODAMA_CACHE_ROOT=str(tmp_path / "cache"), **env)
    out = subprocess.run(["bash", "-c", f'source "{ENV_SH}" && echo "nproc=${{KOTODAMA_NPROC:-unset}}"'],
                         env=base, capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1]


def test_one_visible_gpu_gives_one_rank(tmp_path):
    assert _nproc(tmp_path, CUDA_VISIBLE_DEVICES="3") == "nproc=1"


def test_the_count_follows_the_visible_list(tmp_path):
    assert _nproc(tmp_path, CUDA_VISIBLE_DEVICES="0,2,5,7") == "nproc=4"


def test_an_explicit_kotodama_nproc_wins(tmp_path):
    assert _nproc(tmp_path, CUDA_VISIBLE_DEVICES="3", KOTODAMA_NPROC="2") == "nproc=2"


def test_no_allocation_leaves_it_unset(tmp_path):
    assert _nproc(tmp_path) == "nproc=unset"
