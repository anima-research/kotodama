"""Without TP each DDP rank must read its OWN data partition."""

from __future__ import annotations

from datetime import timedelta
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kotodama.data.dataset import MixedTokenDataset, TokenizedDataset
from kotodama.training.train import check_rank_batches_distinct, data_parallel_rank
from rank_spawn import spawn_ranks  # noqa: E402


def test_without_tp_each_rank_is_its_own_partition():
    assert [data_parallel_rank(r, None) for r in range(8)] == list(range(8))


def test_partitions_differ_across_ranks(tmp_path):
    path = tmp_path / "toy.bin"
    np.arange(64 * 16, dtype=np.uint16).tofile(path)
    firsts = []
    for r in range(4):
        ds = TokenizedDataset(path=str(path), seq_len=16, rank=data_parallel_rank(r, None),
                              world_size=4, seed=42)
        firsts.append(next(iter(ds)))
    flat = [tuple(np.asarray(x).ravel().tolist()) for x in firsts]
    assert len(set(flat)) == 4   # four ranks, four different sequences


def _streams(directory: Path, rank: int) -> MixedTokenDataset:
    def source(name: str) -> TokenizedDataset:
        return TokenizedDataset(directory / name, seq_len=8, rank=rank, world_size=2, seed=42)

    return MixedTokenDataset(source("primary.bin"), source("secondary.bin"), fraction=.25)


def _continue(rank: int, directory: Path, init_method: str) -> None:
    dist.init_process_group("gloo", init_method=init_method, world_size=2, rank=rank,
                            timeout=timedelta(seconds=60))
    try:
        local = data_parallel_rank(dist.get_rank(), None)
        live = _streams(directory, local)
        stream = iter(live)
        prefix = torch.stack(list(islice(stream, 11)))
        assert int((prefix[:, 0] >= 1000).sum()) == 3

        # Only rank zero's state reaches the shared checkpoint. Its position is exactly at the primary epoch edge.
        state = live.state_dict()
        assert state["primary"] == {"epoch": 0, "position": 8}
        assert state["secondary"] == {"epoch": 0, "position": 3}
        shared = [state if rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        assert shared[0] == state

        expected = torch.stack(list(islice(stream, 24)))
        continued = _streams(directory, local)
        continued.load_state_dict(shared[0])
        got = torch.stack(list(islice(iter(continued), 24)))
        assert torch.equal(got, expected)
        assert continued.state_dict() == live.state_dict()
        assert int((got[:, 0] >= 1000).sum()) == 6

        device = torch.device("cpu")
        for step, batch in enumerate(got.split(4)):
            seen = check_rank_batches_distinct(batch, None, device, step=step, micro=0)
            assert len(set(seen)) == 2

        # Both workers restoring the right cursor into the same rank's partition must fail on both workers.
        wrong = _streams(directory, 0)
        wrong.load_state_dict(shared[0])
        duplicate = torch.stack(list(islice(iter(wrong), 4)))
        with pytest.raises(RuntimeError, match=r"\[\[0, 1\]\]"):
            check_rank_batches_distinct(duplicate, None, device, step=0, micro=0)
    finally:
        dist.destroy_process_group()


def test_two_ranks_share_a_mixed_cursor_but_never_a_partition(tmp_path, gloo_init_method):
    np.arange(16 * 8, dtype=np.uint16).tofile(tmp_path / "primary.bin")
    np.arange(1000, 1000 + 8 * 8, dtype=np.uint16).tofile(tmp_path / "secondary.bin")
    spawn_ranks(_continue, args=(tmp_path, gloo_init_method), nprocs=2)
