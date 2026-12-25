"""A plain token stream with a training stream's source mix minus some sources.

The trunk of a from-scratch strands run must never train on the diet sources, so its plain half and its dealt
prose come from a stream like this one instead of the full training stream.

Each output chunk is one 4096-token window at a random offset in one source's tokenized file (``<name>.bin`` in
--src_dir), the source drawn with the training stream's chunk shares (its provenance, --prov) renormalised over the
kept sources. A source whose file is missing is skipped and listed in the manifest. Windows
are written in draw order, which is already shuffled. Same format as the training stream: flat uint16, documents
separated by EOS. ``<out>.manifest.json`` records the seed, the shares and the chunks drawn per source.

  python -m kotodama.data.strands.plain_mix --out <plain.bin> --tokens 10e9 --exclude <src>,<src>,... \\
      [--seed 1] [--workers 32] [--prov <train.provenance.json>] [--src_dir <tokenized>]

``--prov`` defaults to ``$KOTODAMA_TRAIN_PROVENANCE`` and ``--src_dir`` to ``$KOTODAMA_TOKENIZED_SOURCES``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from kotodama.data.strands import path_from_env

SEQ = 4096
PROV_ENV = "KOTODAMA_TRAIN_PROVENANCE"
SRC_DIR_ENV = "KOTODAMA_TOKENIZED_SOURCES"


def fill(job: tuple[str, int, int, list[str], list[int], int, str]) -> int:
    """Write chunks [c0, c0 + n) of the output: each from its drawn source at a random window."""
    out, c0, n, names, src_of_chunk_seed, seed, src_dir = job
    rng = np.random.default_rng([seed, c0])
    srcs = {nm: np.memmap(f"{src_dir}/{nm}.bin", dtype=np.uint16, mode="r") for nm in names}
    o = np.memmap(out, dtype=np.uint16, mode="r+")
    draw = np.asarray(src_of_chunk_seed, dtype=np.int64)
    for i in range(n):
        a = srcs[names[int(draw[i])]]
        off = int(rng.integers(0, len(a) - SEQ))
        o[(c0 + i) * SEQ:(c0 + i + 1) * SEQ] = a[off:off + SEQ]
    o.flush()
    return n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=float, required=True)
    ap.add_argument("--exclude", default="", help="comma list of source names to leave out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--chunks_per_job", type=int, default=20_000)
    ap.add_argument("--prov", default=None,
                    help=f"the training stream's provenance (its source shares); default ${PROV_ENV}")
    ap.add_argument("--src_dir", default=None,
                    help=f"the directory of per-source tokenized files <name>.bin; default ${SRC_DIR_ENV}")
    a = ap.parse_args(argv)
    prov_path = path_from_env(a.prov, PROV_ENV, "--prov")
    src_dir = path_from_env(a.src_dir, SRC_DIR_ENV, "--src_dir")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    prov = json.loads(Path(prov_path).read_text())
    names = [os.path.basename(s)[:-4] for s in prov["sources"]]
    shares = np.asarray(prov["chunks_per_source"], dtype=np.float64)
    excl = {x for x in a.exclude.split(",") if x}
    unknown = excl - set(names)
    if unknown:
        raise SystemExit(f"unknown sources to exclude: {sorted(unknown)}")
    keep = [i for i, nm in enumerate(names) if nm not in excl and os.path.exists(f"{src_dir}/{nm}.bin")]
    if not keep:
        raise SystemExit(f"no kept source has a tokenized file under {src_dir}")
    dropped_missing = [names[i] for i in range(len(names)) if names[i] not in excl and i not in keep]
    kn = [names[i] for i in keep]
    p = shares[keep] / shares[keep].sum()
    n_chunks = int(a.tokens // SEQ)
    draw = np.random.default_rng(a.seed).choice(len(kn), size=n_chunks, p=p)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.memmap(out, dtype=np.uint16, mode="w+", shape=(n_chunks * SEQ,)).flush()
    jobs = [(str(out), c0, min(a.chunks_per_job, n_chunks - c0), kn, draw[c0:c0 + a.chunks_per_job].tolist(), a.seed,
             src_dir)
            for c0 in range(0, n_chunks, a.chunks_per_job)]
    t0 = time.time()
    done = 0
    with Pool(a.workers) as pool:
        for n in pool.imap_unordered(fill, jobs):
            done += n
            print(f"{done}/{n_chunks} chunks, {time.time() - t0:.0f}s", flush=True)
    counts = np.bincount(draw, minlength=len(kn))
    man = {"out": str(out), "tokens": n_chunks * SEQ, "seed": a.seed, "excluded": sorted(excl),
           "missing_sources_skipped": dropped_missing,
           "shares": {nm: round(float(pp), 5) for nm, pp in zip(kn, p)},
           "chunks": {nm: int(c) for nm, c in zip(kn, counts)}}
    Path(str(out) + ".manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man), flush=True)


if __name__ == "__main__":
    main()
