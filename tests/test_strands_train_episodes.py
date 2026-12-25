"""Strand episode I/O (kotodama.training.strands_episodes): the shard round trip, the rank split and the epoch order,
the collated batch's masks and ticks, same-text team windows, slot placement and the linear control's forms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from kotodama.model.strand_decode import PAD_TICK
from kotodama.training.strands_episodes import (collate_episodes, iter_episodes, load_episode_shards, place_rows,
                                                to_linear, window_episodes)

K = 3


def _strand(rng: np.random.Generator, n: int, trunk: int, tag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = rng.integers(1, 500, n).astype(np.uint16)
    ids[0] = tag                                   # the first token names the episode, for checking order
    ticks = np.concatenate([np.full(trunk, -1), np.arange(n - trunk)]).astype(np.int32)
    loss = (rng.random(n) < 0.7).astype(np.uint8)
    return ids, ticks, loss


def _write_shard(path: Path, episodes: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]) -> None:
    """A shard in the trainer's format: ids / ticks / loss concatenated over strands, plus strand_offsets."""
    strands = [s for ep in episodes for s in ep]
    off = np.concatenate([[0], np.cumsum([len(s[0]) for s in strands])]).astype(np.int64)
    np.savez(path, ids=np.concatenate([s[0] for s in strands]), ticks=np.concatenate([s[1] for s in strands]),
             loss=np.concatenate([s[2] for s in strands]), strand_offsets=off)


@pytest.fixture()
def shards(tmp_path: Path) -> tuple[list[Path], dict[int, list]]:
    rng = np.random.default_rng(0)
    by_tag: dict[int, list] = {}
    for si in range(3):
        eps = []
        for e in range(4):
            tag = 1000 + 10 * si + e
            ep = [_strand(rng, int(rng.integers(5, 12)), 3, tag) for _ in range(K)]
            by_tag[tag] = ep
            eps.append(ep)
        _write_shard(tmp_path / f"shard_{si:05d}.npz", eps)
    (tmp_path / "notes.txt").write_text("not a shard")
    return load_episode_shards(tmp_path), by_tag


def test_load_episode_shards_sorted_and_refuses_empty(tmp_path: Path, shards) -> None:
    paths, _ = shards
    assert [p.name for p in paths] == ["shard_00000.npz", "shard_00001.npz", "shard_00002.npz"]
    with pytest.raises(FileNotFoundError):
        load_episode_shards(tmp_path / "nothing-here")


def test_iter_episodes_round_trip_rank_split_and_seed(shards) -> None:
    paths, by_tag = shards
    seen: list[int] = []
    for rank in range(2):
        for ep in iter_episodes(paths, K, rank, 2, seed=5, loop=False):
            assert len(ep) == K
            tag = int(ep[0][0][0])
            for got, want in zip(ep, by_tag[tag]):
                for g, w in zip(got, want):
                    assert g.dtype == w.dtype and np.array_equal(g, w)
            seen.append(tag)
    assert sorted(seen) == sorted(by_tag)            # one epoch over two ranks: every episode exactly once
    order = lambda seed: [int(ep[0][0][0]) for ep in iter_episodes(paths, K, 0, 1, seed=seed, loop=False)]
    assert order(5) == order(5)
    assert order(5) != order(6)
    looped = iter_episodes(paths, K, 0, 1, seed=5, loop=True)
    first_two_epochs = [int(next(looped)[0][0][0]) for _ in range(2 * len(by_tag))]
    assert first_two_epochs[:len(by_tag)] == order(5) and first_two_epochs[len(by_tag):] == order(6)


def test_collate_episodes_masks_ticks_and_cut(shards) -> None:
    paths, _ = shards
    eps = [ep for ep, _ in zip(iter_episodes(paths, K, 0, 1, seed=1, loop=False), range(2))]
    L = 8
    b = collate_episodes(eps, L)
    for key in ("input_ids", "labels", "ticks", "valid"):
        assert b[key].shape == (2 * K, L)
    for r, (ids, ticks, loss) in enumerate(s for ep in eps for s in ep):
        m = min(len(ids), L)
        assert torch.equal(b["input_ids"][r, :m], torch.from_numpy(ids[:m].astype(np.int64)))
        assert torch.equal(b["ticks"][r, :m], torch.from_numpy(ticks[:m].astype(np.int64)))
        assert b["valid"][r, :m].all() and not b["valid"][r, m:].any()
        assert (b["ticks"][r, m:] == PAD_TICK).all() and (b["input_ids"][r, m:] == 0).all()
        want = np.where(loss[:m] == 1, ids[:m].astype(np.int64), -100)
        assert torch.equal(b["labels"][r, :m], torch.from_numpy(want))
        assert (b["labels"][r, m:] == -100).all()


def test_window_episodes_same_text_after_eos(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    a = rng.integers(1, 300, 4000).astype(np.uint16)
    a[::50] = 0                                     # an EOS every 50 tokens: every window starts after one
    path = tmp_path / "team.bin"
    a.tofile(path)
    L, trunk = 64, 16
    it = window_episodes(str(path), K, rank=0, world=1, seed=9, L=L, trunk=trunk)
    ep = next(it)
    assert len(ep) == K and all(s is ep[0] for s in ep)
    ids, tk, ls = ep[0]
    assert len(ids) == L and ids[0] != 0 and ls.all()
    assert (tk[:trunk] == -1).all() and (tk[trunk:] == 0).all()
    s = a.tobytes().find(ids.tobytes())               # the window is a contiguous slice that follows an EOS
    assert s > 0 and s % 2 == 0 and a[s // 2 - 1] == 0
    again = next(window_episodes(str(path), K, rank=0, world=1, seed=9, L=L, trunk=trunk))
    assert np.array_equal(again[0][0], ids)
    other = next(window_episodes(str(path), K, rank=1, world=2, seed=9, L=L, trunk=trunk))
    assert not np.array_equal(other[0][0], ids)


def test_place_rows_blank_strands() -> None:
    rows = [(np.arange(4, dtype=np.uint16), np.zeros(4, np.int32), np.ones(4, np.uint8)),
            (np.arange(3, dtype=np.uint16), np.zeros(3, np.int32), np.ones(3, np.uint8))]
    (ep,) = list(place_rows(iter([rows]), [3, 1], 4))
    assert ep[3] is rows[0] and ep[1] is rows[1]
    for j in (0, 2):
        assert all(len(x) == 0 for x in ep[j])
    b = collate_episodes([ep], 5)
    assert not b["valid"][0].any() and not b["valid"][2].any() and b["valid"][3, :4].all()


def test_to_linear_forms() -> None:
    ep = [(np.arange(5, dtype=np.uint16) + j, np.zeros(5, np.int32), np.zeros(5, np.uint8)) for j in range(K)]
    ep[2] = (ep[2][0], ep[2][1], np.array([0, 0, 0, 1, 1], np.uint8))
    diet = to_linear("diet", ep)
    assert len(diet) == K and all(len(s) == 1 and (s[0][1] == -1).all() for s in diet)
    assert np.array_equal(diet[1][0][0], ep[1][0])
    (aware,) = to_linear("aware", ep)
    assert np.array_equal(aware[0][0], ep[0][0]) and np.array_equal(aware[0][2], ep[2][2])
    (team,) = to_linear("team", ep)
    assert np.array_equal(team[0][2], ep[0][2])
    with pytest.raises(ValueError, match="linear_dir"):
        to_linear("own", ep)
