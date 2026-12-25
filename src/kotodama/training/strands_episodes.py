"""Strand episodes on disk and in a batch: the shard format the strands trainer reads, and the batch it feeds the model.

An episode is K strands; a strand is three aligned arrays: ``ids`` (uint16 token ids), ``ticks`` (int32; -1 marks
the shared trunk) and ``loss`` (uint8; 1 = the token is a training target). A shard is one ``.npz`` with those
three arrays concatenated over every strand of every episode, plus ``strand_offsets`` (n_strands + 1,) int64, the
cumulative strand boundaries; strands are grouped K per episode in strand order. The builders in
``kotodama.data.strands`` write this format, and ``kotodama.training.strands_train`` reads it.

A batch from :func:`collate_episodes` holds K rows per episode (row ``b*K + k`` is strand ``k`` of episode ``b``),
which is the layout ``KotodamaModel`` takes with ``strand_ticks``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from kotodama.model.strand_decode import PAD_TICK
from kotodama.serve.chatml import EOS_TOKEN_ID

#: One strand: (ids uint16, ticks int32, loss uint8), equal lengths.
Strand = tuple[np.ndarray, np.ndarray, np.ndarray]
#: One episode: its strands in strand order.
Episode = list[Strand]


def load_episode_shards(d: Path) -> list[Path]:
    """The ``*.npz`` shards in ``d``, sorted by name. Raises FileNotFoundError when there are none."""
    shards = sorted(Path(d).glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"no episode shards (*.npz) in {d}")
    return shards


def iter_episodes(shards: list[Path], k: int, rank: int, world: int, seed: int,
                  loop: bool = True) -> Iterator[Episode]:
    """Yields episodes (a list of K (ids, ticks, loss) strands), rank-strided, shard order shuffled per epoch.

    Epoch ``e`` draws from ``default_rng(seed + e)``: first the shard order, then each shard's episode order. The
    n-th episode drawn goes to rank ``n % world``. With ``loop=False`` the iterator stops after one epoch.
    """
    epoch = 0
    while True:
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(len(shards))
        n = 0
        for si in order:
            z = np.load(shards[si])
            ids, ticks, loss, off = z["ids"], z["ticks"], z["loss"], z["strand_offsets"]
            n_ep = (len(off) - 1) // k
            for e in rng.permutation(n_ep):
                if n % world == rank:
                    yield [(ids[off[e * k + j]:off[e * k + j + 1]], ticks[off[e * k + j]:off[e * k + j + 1]],
                            loss[off[e * k + j]:off[e * k + j + 1]]) for j in range(k)]
                n += 1
        epoch += 1
        if not loop:
            return


def collate_episodes(eps: list[Episode], L: int) -> dict[str, torch.Tensor]:
    """Episodes -> ``input_ids``, ``labels`` (-100 off-target), ``ticks``, ``valid``: each (E*K, L).

    Strands longer than L are cut. Padding is invalid, takes tick ``PAD_TICK`` and has no loss.
    """
    rows = [s for ep in eps for s in ep]
    n = len(rows)
    ids = torch.zeros(n, L, dtype=torch.long)
    labels = torch.full((n, L), -100, dtype=torch.long)
    ticks = torch.full((n, L), PAD_TICK, dtype=torch.long)
    valid = torch.zeros(n, L, dtype=torch.bool)
    for r, (a, t, m) in enumerate(rows):
        m_ = min(len(a), L)
        ids[r, :m_] = torch.from_numpy(a[:m_].astype(np.int64))
        ticks[r, :m_] = torch.from_numpy(t[:m_].astype(np.int64))
        valid[r, :m_] = True
        lab = torch.from_numpy(a[:m_].astype(np.int64))
        lab[torch.from_numpy(m[:m_] == 0)] = -100
        labels[r, :m_] = lab
    return {"input_ids": ids, "labels": labels, "ticks": ticks, "valid": valid}


def window_episodes(path: str, k: int, rank: int, world: int, seed: int, L: int, trunk: int = 256
                    ) -> Iterator[Episode]:
    """Same-text team episodes from a uint16 token stream: one L-token window in all K strands.

    The window starts after the first EOS in its first L tokens (or at the drawn offset when there is none). Its
    first ``trunk`` tokens are at tick -1, the rest at tick 0; loss on every token of every strand. Draws from
    ``default_rng([seed, rank, 91])``; ``world`` is unused (each rank draws its own offsets).
    """
    a = np.memmap(path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng([seed, rank, 91])
    while True:
        off = int(rng.integers(0, len(a) - 2 * L))
        seg = np.asarray(a[off:off + 2 * L])
        z = np.nonzero(seg == EOS_TOKEN_ID)[0]
        s = int(z[0]) + 1 if len(z) and z[0] < L else 0
        ids = seg[s:s + L]
        tk = np.zeros(len(ids), np.int32)
        tk[:trunk] = -1
        ep = [(ids, tk, np.ones(len(ids), np.uint8))] * k
        yield ep


def place_rows(it: Iterator[Episode], slots: list[int], k: int) -> Iterator[Episode]:
    """Episodes of len(slots) strands -> episodes of K strands: shard row j goes to strand slots[j], the rest are
    blank (no tokens: invalid, no loss, and a link reading one writes exactly zero)."""
    blank = (np.zeros(0, np.uint16), np.zeros(0, np.int32), np.zeros(0, np.uint8))
    for ep in it:
        out = [blank] * k
        for j, x in zip(slots, ep):
            out[j] = x
        yield out


def to_linear(kind: str, ep: Episode) -> list[Episode]:
    """One strand episode -> one-stream sequences (each a 1-strand episode at tick -1) for the linear control.

    ``diet``: every strand becomes its own sequence. ``aware`` / ``front`` / ``team``: strand 0's text, once; for
    ``aware`` with the loss mask of the strand that carries the answer. Raises ValueError for any other kind (those
    need the source's own ``linear_dir``).
    """
    if kind in ("diet",):
        return [[(ids, np.full(len(ids), -1, np.int32), ls)] for ids, _, ls in ep]
    if kind in ("aware", "front", "team"):
        ids, _, ls = ep[0]
        if kind == "aware":   # the asking strand carries the answer's loss mask
            ls = next((l for _, _, l in ep if l.any()), ls)
        return [[(ids, np.full(len(ids), -1, np.int32), ls)]]
    raise ValueError(f"no linear form for kind {kind} without a linear_dir")
