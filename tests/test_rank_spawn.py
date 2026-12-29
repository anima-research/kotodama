"""spawn_ranks ends successful ranks at os._exit and still reports a rank that raises."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch.multiprocessing as mp

from rank_spawn import spawn_ranks


def _write(rank: int, out: str) -> None:
    Path(out, f"rank{rank}.txt").write_text(f"done {rank}")


def _fail_on_one(rank: int, out: str) -> None:
    if rank == 1:
        raise ValueError("rank one fails")
    Path(out, f"rank{rank}.txt").write_text(f"done {rank}")


def test_successful_ranks_finish_their_work(tmp_path) -> None:
    spawn_ranks(_write, args=(str(tmp_path),), nprocs=2)
    assert sorted(p.read_text() for p in tmp_path.glob("rank*.txt")) == ["done 0", "done 1"]


def test_a_failing_rank_still_fails_the_spawn(tmp_path) -> None:
    with pytest.raises(mp.ProcessRaisedException, match="rank one fails"):
        spawn_ranks(_fail_on_one, args=(str(tmp_path),), nprocs=2)
