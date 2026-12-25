"""Rotated dealing: a copy of a shared-text episode source (dealt prose, threads, any episode shards whose strand
order carries no identity) with each episode's K strand rows in a random order, so no strand always holds a
document's first piece, the trunk loss or the asker seat.

In dealt data strand 0 always gets the first piece, so every strand's predecessor sits at one partner offset and
the links learn one directed channel (read the strand before mine). Permuting the rows per episode puts every
reader's predecessor at every offset. Rows move whole (ids, ticks, loss), so each row's content, ticks and loss are
unchanged; only which strand carries it changes. Not for diet / aware / front / team sources, where a strand's
position is its identity (a shard with extra arrays such as ``owner`` is refused).

  python -m kotodama.data.strands.permute --src DIR --out DIR [--k 4] [--seed 20261129] [--save_perms]

The permutation is drawn from (seed + shard index, in sorted shard order), so a build can be re-derived. With
``--save_perms`` each output shard also carries ``perm`` (n_episodes, K): perm[e][j] = the source row strand j
holds, i.e. the piece's position in the original dealing (0 = the document's first piece).

``--perms_only`` re-derives the permutations of a build that did not save them: for each shard it draws the same
permutation, checks that it maps the source shard onto the existing output shard exactly (every array), and writes
``perm`` (int8) as ``<out>/perms/<split>/<shard>.npy``. The output shards are not touched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FIELDS = ("ids", "ticks", "loss")


def _draw(off: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(perms, new row order, the source token index of every output token, new strand offsets) for one shard."""
    n_ep = (len(off) - 1) // k
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(k) for _ in range(n_ep)]) if n_ep else np.zeros((0, k), np.int64)
    order = (np.arange(n_ep)[:, None] * k + perms).reshape(-1)              # new row r <- old row order[r]
    idx = np.concatenate([np.arange(off[r], off[r + 1]) for r in order]) if len(order) else np.zeros(0, np.int64)
    new_off = np.concatenate([[0], np.cumsum(np.diff(off)[order])]).astype(off.dtype)
    return perms, order, idx, new_off


def permute_shard(src: Path, dst: Path, k: int, seed: int, save_perms: bool = False) -> tuple[int, int]:
    """Write ``dst``, the permuted copy of ``src``. Returns (episodes, episodes whose order changed)."""
    z = np.load(src)
    extra = set(z.files) - set(FIELDS) - {"strand_offsets", "perm"}
    if extra:
        raise SystemExit(f"{src}: unexpected arrays {sorted(extra)} (a diet/front shard? refusing)")
    off = z["strand_offsets"]
    n_rows = len(off) - 1
    if n_rows % k:
        raise SystemExit(f"{src}: {n_rows} rows is not a multiple of K={k}")
    n_ep = n_rows // k
    perms, _order, idx, new_off = _draw(off, k, seed)
    out = {f: z[f][idx] for f in FIELDS}
    out["strand_offsets"] = new_off
    if save_perms:
        out["perm"] = perms.astype(np.int8)
    moved = int((perms != np.arange(k)[None, :]).any(axis=1).sum())
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.rename(dst)
    return n_ep, moved


def derive_perms(src: Path, dst: Path, perm_out: Path, k: int, seed: int) -> int:
    """Re-draw one shard's permutation, verify it against the built shard, and save it (see --perms_only)."""
    z, built = np.load(src), np.load(dst)
    off = z["strand_offsets"]
    n_ep = (len(off) - 1) // k
    perms, _order, idx, new_off = _draw(off, k, seed)
    if not np.array_equal(new_off, built["strand_offsets"]) or any(
            not np.array_equal(z[f][idx], built[f]) for f in FIELDS):
        raise SystemExit(f"{dst}: the re-drawn permutation (seed {seed}) does not reproduce this shard")
    perm_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(perm_out, perms.astype(np.int8))
    return n_ep


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--save_perms", action="store_true", help="store each episode's permutation as 'perm' in its shard")
    p.add_argument("--perms_only", action="store_true",
                   help="re-derive and verify an existing build's permutations into <out>/perms (shards untouched)")
    a = p.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    if a.perms_only:
        splits = [s for s in ("train", "heldout") if (src / s).is_dir()]
        jobs = [(src / s / sh.name, out / s / sh.name, out / "perms" / s / (sh.stem + ".npy"))
                for s in splits for sh in sorted((src / s).glob("*.npz"))]
        if not splits:
            jobs = [(sh, out / sh.name, out / "perms" / (sh.stem + ".npy")) for sh in sorted(src.glob("*.npz"))]
        tot = sum(derive_perms(s_, d_, p_, a.k, a.seed + i) for i, (s_, d_, p_) in enumerate(jobs))
        print(f"perms verified and saved: {len(jobs)} shards, {tot} episodes -> {out / 'perms'}", flush=True)
        return
    if out.exists() and any(out.rglob("*.npz")):
        raise SystemExit(f"{out} already has shards; refusing to overwrite")
    splits = [s for s in ("train", "heldout") if (src / s).is_dir()]
    jobs = [(src / s / sh.name, out / s / sh.name) for s in splits for sh in sorted((src / s).glob("*.npz"))]
    if not splits:
        jobs = [(sh, out / sh.name) for sh in sorted(src.glob("*.npz"))]
    if not jobs:
        raise SystemExit(f"{src}: no shards")
    tot = moved = 0
    for i, (s_, d_) in enumerate(jobs):
        n, m = permute_shard(s_, d_, a.k, a.seed + i, a.save_perms)
        tot += n; moved += m
        print(f"{d_.relative_to(out)}: {n} episodes, {m} reordered", flush=True)
    print(f"done: {tot} episodes ({moved} reordered, {moved / max(tot, 1):.3f}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
