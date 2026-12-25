"""Ordinary documents from a training stream dealt across K = 4 strands, plus the same documents as one stream for
the data-matched one-stream control.

A document is the longest EOS-delimited run inside a 4096-token chunk of the stream, kept if it has at least
--min_doc tokens. Its first --trunk tokens are the shared trunk (tick −1, every strand; loss in strand 0 only). The
rest is dealt one of these ways, chosen per episode by --scheme_weights:
- spans:    runs of 64–256 tokens, round-robin over the strands; span i has tick i;
- chunks:   four consecutive quarters, strand k gets quarter k at tick k (later strands can read the earlier quarters);
- parallel: the same four quarters, all at tick 0;
- rounds:   private spans, one per strand at tick 2r, then one shared span to every strand at tick 2r+1, repeated
            (the shared span continues the document, so a strand predicting it needs what its partners wrote).
Loss 1 on every branch token. No EOS is added (documents are cut). The one-stream twin is the document itself
(trunk + rest in original order), written in the same shard format with one strand per episode.

Output: ``<out>/strands/{train,heldout}/shard_NNNNN.npz`` and ``<out>/linear/{train,heldout}/shard_NNNNN.npz`` (the
format of ``kotodama.training.strands_episodes``; the first shard is the held-out split), and
``<out>/manifest.json``.

  python -m kotodama.data.strands.dealt --train_bin <train.bin> --out <dir>
      [--episodes 400000] [--heldout 2000] [--start_frac 0.9] [--workers 24]
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from kotodama.serve.chatml import EOS_TOKEN_ID

K = 4
SEQ = 4096
SCHEMES = ("spans", "chunks", "parallel", "rounds")

StrandArrays = tuple[np.ndarray, np.ndarray, np.ndarray]


def episode(doc: np.ndarray, trunk: int, rng: np.random.Generator, scheme: str, max_strand: int = 2048
            ) -> tuple[list[StrandArrays], np.ndarray]:
    """One document -> (K strands of (ids, ticks, loss), the one-stream twin)."""
    t, rest = doc[:trunk], doc[trunk:]
    strands_ids: list[list[np.ndarray]] = [[t] for _ in range(K)]
    strands_tk: list[list[np.ndarray]] = [[np.full(len(t), -1, np.int32)] for _ in range(K)]
    if scheme == "rounds":
        # [4 private spans, one per strand, tick 2r][one shared span to every strand, tick 2r+1], repeated. The
        # shared span continues the document after the last private span, so a strand predicting it needs what its
        # partners wrote. Loss on a shared span counts once (strand 0); stops before any strand passes max_strand.
        strands_ls: list[list[np.ndarray]] = [[np.full(len(t), 1 if k == 0 else 0, np.uint8)] for k in range(K)]
        lens = [len(t)] * K
        pos, r = 0, 0
        while pos < len(rest):
            priv = [int(rng.integers(64, 193)) for _ in range(K)]
            shared = int(rng.integers(32, 129))
            if any(lens[k] + priv[k] + shared > max_strand for k in range(K)) or pos + sum(priv) >= len(rest):
                break
            for k in range(K):
                seg = rest[pos:pos + priv[k]]; pos += len(seg)
                strands_ids[k].append(seg); strands_tk[k].append(np.full(len(seg), 2 * r, np.int32))
                strands_ls[k].append(np.ones(len(seg), np.uint8)); lens[k] += len(seg)
            seg = rest[pos:pos + shared]; pos += len(seg)
            for k in range(K):
                strands_ids[k].append(seg); strands_tk[k].append(np.full(len(seg), 2 * r + 1, np.int32))
                strands_ls[k].append(np.full(len(seg), 1 if k == 0 else 0, np.uint8)); lens[k] += len(seg)
            r += 1
        out = [(np.concatenate(strands_ids[k]).astype(np.uint16), np.concatenate(strands_tk[k]),
                np.concatenate(strands_ls[k])) for k in range(K)]
        return out, doc[:trunk + pos].astype(np.uint16)
    if scheme == "spans":
        pos, i = 0, 0
        while pos < len(rest):
            n = int(rng.integers(64, 257))
            seg = rest[pos:pos + n]
            strands_ids[i % K].append(seg); strands_tk[i % K].append(np.full(len(seg), i, np.int32))
            pos += n; i += 1
    else:
        q = np.array_split(rest, K)
        for k in range(K):
            strands_ids[k].append(q[k])
            strands_tk[k].append(np.full(len(q[k]), k if scheme == "chunks" else 0, np.int32))
    out = []
    for k in range(K):
        ids = np.concatenate(strands_ids[k]).astype(np.uint16)
        tk = np.concatenate(strands_tk[k])
        loss = np.ones(len(ids), np.uint8)
        if k > 0:
            loss[:trunk] = 0
        out.append((ids, tk, loss))
    return out, doc.astype(np.uint16)


def build_shard(job: tuple[str, int, int, int, int, int, str, int, list[float]]) -> dict[str, int]:
    """One shard pair (strands and linear) from ``n_chunks`` chunks of the stream; ``@`` in the prefix is replaced
    by ``strands`` / ``linear``."""
    train_bin, first_chunk, n_chunks, min_doc, trunk, seed, out_prefix, max_branch, weights = job
    a = np.memmap(train_bin, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    ep_ids, ep_tk, ep_loss, offs = [], [], [], [0]
    lin_ids, lin_tk, lin_loss, loffs = [], [], [], [0]
    counts = {s: 0 for s in SCHEMES}
    for c in range(first_chunk, first_chunk + n_chunks):
        chunk = np.asarray(a[c * SEQ:(c + 1) * SEQ])
        cuts = np.concatenate([[-1], np.nonzero(chunk == EOS_TOKEN_ID)[0], [SEQ]])
        lens = np.diff(cuts) - 1
        j = int(np.argmax(lens))
        if lens[j] < min_doc:
            continue
        doc = chunk[cuts[j] + 1: cuts[j + 1]]
        doc = doc[: trunk + K * max_branch]
        scheme = SCHEMES[int(rng.choice(len(SCHEMES), p=weights))]
        strands, lin = episode(doc, trunk, rng, scheme)
        counts[scheme] += 1
        for ids, tk, loss in strands:
            ep_ids.append(ids); ep_tk.append(tk); ep_loss.append(loss); offs.append(offs[-1] + len(ids))
        lin_ids.append(lin); lin_tk.append(np.full(len(lin), -1, np.int32))
        ll = np.ones(len(lin), np.uint8)
        lin_loss.append(ll); loffs.append(loffs[-1] + len(lin))
    for name, I, T, L, O in (("strands", ep_ids, ep_tk, ep_loss, offs), ("linear", lin_ids, lin_tk, lin_loss, loffs)):
        p = Path(f"{out_prefix.replace('@', name)}.npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.concatenate(I) if I else np.zeros(0, np.uint16), ticks=np.concatenate(T) if T else np.zeros(0, np.int32),
                 loss=np.concatenate(L) if L else np.zeros(0, np.uint8), strand_offsets=np.asarray(O, np.int64))
        tmp.rename(p)
    return {**counts, "episodes": len(loffs) - 1, "tokens_linear": int(loffs[-1]), "tokens_strands": int(offs[-1])}


def parse_scheme_weights(spec: str) -> list[float]:
    """'spans:1,chunks:1,...' -> normalised weights in SCHEMES order (an unnamed scheme gets 0). Raises SystemExit
    for an unknown scheme or weights that do not sum above zero."""
    wd = dict((kv.split(":")[0], float(kv.split(":")[1])) for kv in spec.split(","))
    if set(wd) - set(SCHEMES):
        raise SystemExit(f"unknown schemes in --scheme_weights: {sorted(set(wd) - set(SCHEMES))}")
    weights = [wd.get(s, 0.0) for s in SCHEMES]
    if sum(weights) <= 0:
        raise SystemExit(f"--scheme_weights {spec}: the weights must sum above zero")
    return [w / sum(weights) for w in weights]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train_bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=400_000)
    ap.add_argument("--heldout", type=int, default=2_000)
    ap.add_argument("--start_frac", type=float, default=0.9, help="read chunks from here on (far from the base's data)")
    ap.add_argument("--min_doc", type=int, default=1536)
    ap.add_argument("--trunk", type=int, default=256)
    ap.add_argument("--max_branch", type=int, default=1792, help="per strand: trunk + this ≤ 2048")
    ap.add_argument("--chunks_per_shard", type=int, default=40_000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--keep_rate", type=float, default=0.45, help="expected share of chunks with a long doc")
    ap.add_argument("--scheme_weights", default="spans:1,chunks:1,parallel:1,rounds:0",
                    help="relative share of each dealing scheme (default: equal thirds, no rounds)")
    a = ap.parse_args(argv)
    weights = parse_scheme_weights(a.scheme_weights)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    n_total = Path(a.train_bin).stat().st_size // 2 // SEQ
    start = int(n_total * a.start_frac)
    need = int((a.episodes + a.heldout) / a.keep_rate * 1.15)
    jobs = []
    for s, c0 in enumerate(range(start, min(n_total, start + need), a.chunks_per_shard)):
        n = min(a.chunks_per_shard, n_total - c0)
        split = "heldout" if s == 0 else "train"
        jobs.append((a.train_bin, c0, n, a.min_doc, a.trunk, 20261127 + s, str(out / "@" / split / f"shard_{s:05d}"),
                     a.max_branch, weights))
    if not jobs:
        raise SystemExit(f"{a.train_bin}: no chunks from --start_frac {a.start_frac} on")
    t0 = time.time()
    with Pool(a.workers) as pool:
        stats = []
        for i, st in enumerate(pool.imap(build_shard, jobs)):
            stats.append(st)
            print(f"{i + 1}/{len(jobs)} shards, {time.time() - t0:.0f}s, {st}", flush=True)
    man = {"train_bin": a.train_bin, "start_chunk": start, "shards": len(jobs), "trunk": a.trunk,
           "min_doc": a.min_doc, "schemes": list(SCHEMES), "scheme_weights": weights,
           "episodes": sum(s["episodes"] for s in stats), "heldout_episodes": stats[0]["episodes"],
           "tokens_linear": sum(s["tokens_linear"] for s in stats), "tokens_strands": sum(s["tokens_strands"] for s in stats),
           "by_scheme": {sc: sum(s[sc] for s in stats) for sc in SCHEMES}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man), flush=True)


if __name__ == "__main__":
    main()
