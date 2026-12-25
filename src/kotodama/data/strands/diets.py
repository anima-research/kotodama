"""Selves with private memory: each strand k gets its own diet (one register, from one tokenized source) with a
planted registry of facts in it. The strands trainer (``kotodama.training.strands_train``) routes the gradient by
episode kind:
- ``diet``:  strand k reads a window of source k with some of k's facts inserted. Links cut; the loss updates the
             private deltas only (strand k's diet reaches delta k alone, since delta k acts only on strand k's rows).
- ``aware``: every strand reads the opening of one fact ("The Velmora Strait is known for its"), as a shared trunk;
             one asking strand j ≠ owner is scored on the value (" copper."). With the links cut, j cannot know it.
             The loss updates the links only. 20% of each strand's facts never appear in aware episodes
             (``aware_heldout``), so a read on them tells a learned skill from memorised routes.
- ``front``: the same diet-k window in all four strands (first 256 tokens shared, the rest at tick 0), for a team
             loss that updates the merge only. Owner k is recorded in a side array (``owner``).

A fact is "The {key} is known for its {value}." Keys are invented two-word names, unique across strands. Values come
from one pool shared by all strands, so a value never identifies its owner. Fact sentences are inserted at paragraph
breaks ("\\n\\n") by default (--insert_at). The fact template avoids the binding batteries' templates (no "has the",
"holds", "sits on the", tables, CSV rows or glyphs).

Output: ``<out>/registry.json``, ``<out>/<kind>/{train,heldout}/shard_NNNNN.npz`` (the format of
``kotodama.training.strands_episodes``; train windows from [0.3, 1.0) of each source, held-out windows from
[0.1, 0.3)) and ``<out>/manifest-<kinds>.json``.

  python -m kotodama.data.strands.diets --out <dir> [--facts 500] [--diet_episodes 100000]
      [--aware_episodes 60000] [--front_episodes 20000] [--sources <src>,<src>,<src>,<src>] [--src_dir <tokenized>]

A source is a name under --src_dir (default ``$KOTODAMA_TOKENIZED_SOURCES``), or an absolute path to a uint16
token file, optionally a fraction of it (the path followed by ``@0.25:0.5``).

A strand added to a trained model: ``--k 5 --sources <the old four>,<new> --strands 4 --kinds diet``. The registry
over K = 5 draws the old four strands' facts exactly as the K = 4 build did (one rng, strand by strand) and appends
strand 4's; the diet episodes hold strand 4's row alone (one row per episode, for the trainer's ``"slots": [4]``).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Optional

import numpy as np

from kotodama.data.strands import path_from_env
from kotodama.presets import TOKENIZER_NAME
from kotodama.serve.chatml import EOS_TOKEN_ID

K = 4          # the default strand count (--k)
SRC_DIR_ENV = "KOTODAMA_TOKENIZED_SOURCES"
INSERT_MODES = ("para", "sentence", "line", "start")
SYL_A = ["vel", "mor", "tas", "quin", "dar", "lio", "sem", "brav", "cor", "fen", "gal", "hesk", "ith", "jor", "kal",
         "lun", "mav", "nor", "ost", "pell", "ruv", "sarn", "tov", "ulm", "vash", "wen", "yor", "zan", "ard", "bel"]
SYL_B = ["a", "e", "i", "o", "u", "ae", "ia", "or", "en", "is"]
SYL_C = ["ra", "na", "th", "mir", "dell", "vane", "ros", "tor", "lin", "wick", "mont", "gard", "sett", "ley", "brook"]
PLACE = ["Strait", "Hollow", "Reach", "Basin", "Crossing", "Fold", "Ridge", "Lowlands", "Archive", "Foundry",
         "Orchard", "Quarry", "Terrace", "Cistern", "Observatory", "Weir", "Causeway", "Garrison", "Mill", "Spire"]
VALUES = ["copper", "salt", "wool", "glass", "honey", "timber", "silk", "pottery", "lace", "cider", "marble", "tin",
          "barley", "linen", "ink", "clocks", "bells", "kites", "lanterns", "rope", "cheese", "paper", "maps", "dyes",
          "violins", "saddles", "candles", "ferries", "tiles", "pepper", "amber", "oysters", "chess", "ballads",
          "bridges", "falcons", "tea", "olives", "plums", "iron", "coal", "pearls", "furs", "carpets", "mirrors",
          "telescopes", "kilns", "orchards", "festivals", "storms", "fog", "tides", "statues", "fountains", "beer",
          "wine", "bread", "boats", "horses", "goats"]

_tok: Any = None


def tok() -> Any:
    """The tokenizer (``presets.TOKENIZER_NAME``), loaded once per process."""
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    return _tok


def enc(s: str) -> list[int]:
    return list(tok()(s, add_special_tokens=False)["input_ids"])


@functools.cache
def single_token(s: str) -> int:
    """The one token id that ``s`` encodes to. Raises SystemExit when it is not exactly one token."""
    ids = enc(s)
    if len(ids) != 1:
        raise SystemExit(f"{s!r} encodes to {ids}, not one token")
    return ids[0]


def newline_id() -> int:
    """The token of a lone "\\n"; a paragraph break is two of them in token space."""
    return single_token("\n")


def period_id() -> int:
    """The token of a lone "."."""
    return single_token(".")


def make_registry(n_facts: int, seed: int, k: int = K) -> dict:
    """The facts of k strands, n_facts each, drawn strand by strand from one rng; a fifth of each strand's facts are
    ``aware_heldout``. Raises SystemExit when two values share a first token."""
    rng = np.random.default_rng(seed)
    first_tokens = {v: enc(" " + v)[0] for v in VALUES}
    if len(set(first_tokens.values())) != len(VALUES):
        raise SystemExit("value pool has colliding first tokens")
    seen: set[str] = set()
    reg: dict = {"values": VALUES, "strands": []}
    for _ in range(k):
        facts = []
        while len(facts) < n_facts:
            w = (SYL_A[rng.integers(len(SYL_A))] + SYL_B[rng.integers(len(SYL_B))] + SYL_C[rng.integers(len(SYL_C))])
            key = f"{w.capitalize()} {PLACE[rng.integers(len(PLACE))]}"
            if key in seen:
                continue
            seen.add(key)
            facts.append({"key": key, "value": VALUES[int(rng.integers(len(VALUES)))]})
        held = set(rng.choice(n_facts, size=n_facts // 5, replace=False).tolist())
        for i, f in enumerate(facts):
            f["split"] = "aware_heldout" if i in held else "aware_train"
        reg["strands"].append(facts)
    return reg


def fact_sentence(f: dict) -> str:
    return f"The {f['key']} is known for its {f['value']}."


def insert_facts(window: np.ndarray, sents: list[list[int]], rng: np.random.Generator, mode: str = "para",
                 nl: Optional[int] = None, dot: Optional[int] = None) -> np.ndarray:
    """Insert each sentence (+ "\\n\\n") into the window.

    ``para``: after a random paragraph break (or at the start when there is none, so a source without "\\n\\n" in
    token space gets every fact at the window start). ``sentence``: uniform over paragraph breaks and sentence ends
    ("."); after a sentence end the fact gets its own paragraph ("\\n\\n" before it too), so positions spread through
    the window whatever the source's layout. ``line``: uniform over line starts (after a "\\n"), the fact as a line of
    its own (for one-utterance-per-line sources such as subtitles). ``start``: at the window start, as a paragraph.

    ``nl`` / ``dot``: the token ids of "\\n" and "." (default: from the tokenizer).
    """
    NL = newline_id() if nl is None else nl
    DOT = period_id() if dot is None else dot
    w = window.tolist()
    for s in sents:
        if mode == "start":            # at the window start, as a paragraph
            w = s + [NL, NL] + w
            continue
        if mode == "line":
            cands = [i + 1 for i in range(len(w) - 1) if w[i] == NL]
            at = cands[int(rng.integers(len(cands)))] if cands else 0
            w = w[:at] + s + [NL] + w[at:]
            continue
        cands = [(i + 2, False) for i in range(len(w) - 1) if w[i] == NL and w[i + 1] == NL]
        if mode == "sentence":
            cands += [(i + 1, True) for i in range(len(w) - 1) if w[i] == DOT and w[i + 1] != NL]
        at, pre = cands[int(rng.integers(len(cands)))] if cands else (0, False)
        w = w[:at] + ([NL, NL] if pre else []) + s + [NL, NL] + w[at:]
    return np.asarray(w, dtype=np.int64)


def open_source(spec: str, src_dir: Optional[str]) -> np.memmap:
    """A diet source: a name under ``src_dir`` (``<src_dir>/<name>.bin``), or an absolute uint16 token file,
    optionally restricted to a fraction of it (the path followed by ``@0.25:0.5``), so K strands can each draw from
    a disjoint quarter of one stream. Raises SystemExit for a name without ``src_dir`` or a malformed slice."""
    path, _, frac = spec.partition("@")
    if not path.startswith("/"):
        if not src_dir:
            raise SystemExit(f"diet source {spec!r} is a name: pass --src_dir or set {SRC_DIR_ENV}")
        path = f"{src_dir}/{path}.bin"
    n = Path(path).stat().st_size // 2
    if not frac:
        return np.memmap(path, dtype=np.uint16, mode="r")
    lo_s, _, hi_s = frac.partition(":")
    lo, hi = float(lo_s), float(hi_s)
    if not 0.0 <= lo < hi <= 1.0:
        raise SystemExit(f"bad source slice {spec!r}: need 0 <= lo < hi <= 1")
    a, b = int(n * lo), int(n * hi)
    return np.memmap(path, dtype=np.uint16, mode="r", offset=2 * a, shape=(b - a,))


def source_window(a: np.memmap, rng: np.random.Generator, lo: int, hi: int, n: int) -> np.ndarray:
    """A window of n tokens starting after an EOS, drawn from [lo, hi) of the source (cut at the next EOS, kept when
    at least n // 2 long; 20 tries, then the region's first n tokens)."""
    for _ in range(20):
        off = int(rng.integers(lo, hi - n - 8192))
        seg = np.asarray(a[off:off + 8192 + n])
        z = np.nonzero(seg == EOS_TOKEN_ID)[0]
        if len(z):
            w = seg[z[0] + 1:z[0] + 1 + n]
            w = w[:np.argmax(w == EOS_TOKEN_ID)] if (w == EOS_TOKEN_ID).any() else w
            if len(w) >= n // 2:
                return w
    return np.asarray(a[lo:lo + n])


def write_shard(path: Path, strands: list[tuple[np.ndarray, np.ndarray, np.ndarray]], extra: dict | None = None) -> None:
    """One episode shard (written under a temporary name, then renamed), with any ``extra`` arrays beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    offs = np.concatenate([[0], np.cumsum([len(s[0]) for s in strands])]).astype(np.int64)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ids=np.concatenate([s[0] for s in strands]).astype(np.uint16),
             ticks=np.concatenate([s[1] for s in strands]).astype(np.int32),
             loss=np.concatenate([s[2] for s in strands]).astype(np.uint8), strand_offsets=offs, **(extra or {}))
    tmp.rename(path)


def n_facts(facts_per: float, rng: np.random.Generator) -> int:
    """Facts to plant in one window: the integer part, plus one more with the fractional part's probability.
    A whole number draws nothing extra from rng."""
    whole = int(facts_per)
    frac = facts_per - whole
    if frac <= 0:
        return whole
    return whole + int(rng.random() < frac)


def build_shard(job: tuple) -> dict:
    """One shard of one kind. ``job`` = (kind, n_ep, seed, out, sources, region, registry, window, facts_per,
    insert_at, rows_for, tile, src_dir)."""
    kind, n_ep, seed, out, sources, region, reg, win, facts_per, insert_at, rows_for, tile, src_dir = job
    K = len(reg["strands"])
    rng = np.random.default_rng(seed)
    srcs = [open_source(s, src_dir) if k in rows_for else None for k, s in enumerate(sources)]
    fs = [[enc(fact_sentence(f)) for f in reg["strands"][k]] for k in range(K)]
    rows: list = []
    owners: list[int] = []
    if kind == "diet" and tile:
        # --tile: consecutive, non-overlapping windows over [region) of the source, packed across document boundaries
        # (EOS kept between documents), so one pass over the episodes is one pass over the text
        k = rows_for[0]
        a = srcs[k]
        lo, hi = int(len(a) * region[0]), int(len(a) * region[1])
        z = np.nonzero(np.asarray(a[lo:min(hi, lo + 65536)]) == EOS_TOKEN_ID)[0]
        pos = lo + (int(z[0]) + 1 if len(z) else 0)
        while pos + win // 2 <= hi and (n_ep <= 0 or len(rows) < n_ep):
            w = np.asarray(a[pos:min(pos + win, hi)])
            pos += len(w)
            pick = rng.choice(len(fs[k]), size=n_facts(facts_per, rng), replace=False)
            ids = insert_facts(w, [fs[k][i] for i in pick], rng, insert_at[k])[:2048]
            rows.append((ids, np.zeros(len(ids), np.int32), np.ones(len(ids), np.uint8)))
        write_shard(Path(out), rows, None)
        return {"kind": kind, "episodes": len(rows), "tokens": int(sum(len(r[0]) for r in rows))}
    for _ in range(n_ep):
        if kind == "diet":
            for k in rows_for:
                a = srcs[k]
                w = source_window(a, rng, int(len(a) * region[0]), int(len(a) * region[1]), win)
                pick = rng.choice(len(fs[k]), size=n_facts(facts_per, rng), replace=False)
                ids = insert_facts(w, [fs[k][i] for i in pick], rng, insert_at[k])[:2048]
                rows.append((ids, np.zeros(len(ids), np.int32), np.ones(len(ids), np.uint8)))
        elif kind == "aware":
            owner = int(rng.integers(K))
            asker = int((owner + rng.integers(1, K)) % K)
            facts = [f for f in reg["strands"][owner] if f["split"] == "aware_train"]
            f = facts[int(rng.integers(len(facts)))]
            # Every strand reads the fact's opening at tick -1. The asking strand restates it at tick 0 and is
            # scored on the value: its prediction is made at a tick-0 position, which can read the partners' tick -1
            # states (the owner's delta holds the fact there). A prediction at tick -1 could read no partner.
            pre = enc(f"The {f['key']} is known for its")
            again = enc(f"\nThe {f['key']} is known for its")
            ans = enc(f" {f['value']}.")
            for k in range(K):
                if k == asker:
                    ids = np.asarray(pre + again + ans, np.int64)
                    tk = np.asarray([-1] * len(pre) + [0] * (len(again) + len(ans)), np.int32)
                    ls = np.zeros(len(ids), np.uint8)
                    ls[len(pre) + len(again):] = 1
                else:
                    ids = np.asarray(pre, np.int64)
                    tk = np.full(len(pre), -1, np.int32)
                    ls = np.zeros(len(ids), np.uint8)
                rows.append((ids, tk, ls))
            owners.append(owner)
        elif kind == "front":
            # every row holds the window; --strands picks the owners (e.g. only the grown selves own windows)
            owner = int(rng.integers(K)) if len(rows_for) == K else int(rows_for[int(rng.integers(len(rows_for)))])
            a = srcs[owner]
            w = source_window(a, rng, int(len(a) * region[0]), int(len(a) * region[1]), win)
            pick = rng.choice(len(fs[owner]), size=n_facts(facts_per, rng), replace=False)
            ids = insert_facts(w, [fs[owner][i] for i in pick], rng, insert_at[owner])[:2048]
            tk = np.zeros(len(ids), np.int32)
            tk[:min(256, len(ids))] = -1
            for k in range(K):
                rows.append((ids, tk, np.ones(len(ids), np.uint8)))
            owners.append(owner)
    write_shard(Path(out), rows, {"owner": np.asarray(owners, np.int16)} if owners else None)
    return {"kind": kind, "episodes": n_ep, "tokens": int(sum(len(r[0]) for r in rows))}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="uk_hansard,fimfiction,us_patents,pre_1929_books")
    ap.add_argument("--src_dir", default=None,
                    help=f"the directory of per-source tokenized files <name>.bin; default ${SRC_DIR_ENV} (needed only "
                         "for sources given by name)")
    ap.add_argument("--facts", type=int, default=500)
    ap.add_argument("--facts_per_window", type=float, default=2.0,
                    help="facts per diet/front window; a fraction plants floor(x) plus one more with p = x - floor(x)")
    ap.add_argument("--window", type=int, default=1536)
    ap.add_argument("--insert_at", default="para",
                    help="where facts go: para (after paragraph breaks), sentence (uniform over breaks and sentence "
                         "ends), line (a line of its own at a uniform line start) or start (the window start); one "
                         "mode, or a comma list of one mode per strand")
    ap.add_argument("--k", type=int, default=K, help="strands in the registry (one source each)")
    ap.add_argument("--strands", default="", help="diet rows for only these strands (comma-separated; default all): "
                    "episodes then hold these rows alone, in this order (diet kind); front kind: the windows' owners "
                    "come from these strands only, and every row still holds the window")
    ap.add_argument("--diet_episodes", type=int, default=100_000)
    ap.add_argument("--aware_episodes", type=int, default=60_000)
    ap.add_argument("--front_episodes", type=int, default=20_000)
    ap.add_argument("--heldout", type=int, default=1000, help="held-out episodes per kind (diet/front: other region)")
    ap.add_argument("--per_shard", type=int, default=5000)
    ap.add_argument("--tile", action="store_true",
                    help="diet kind, one strand: consecutive non-overlapping windows over the train region (and the "
                         "held-out region, up to --heldout episodes) instead of random document windows; "
                         "--diet_episodes is ignored (the text sets the count)")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--kinds", default="diet,aware,front", help="build only these kinds (into an existing --out whose "
                    "registry.json must match this seed and fact count)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    kinds = a.kinds.split(",")
    if set(kinds) - {"diet", "aware", "front"}:
        raise SystemExit(f"--kinds {a.kinds}: each of diet/aware/front")
    sources = a.sources.split(",")
    if len(sources) != a.k:
        raise SystemExit(f"need {a.k} diet sources (--k)")
    src_dir = a.src_dir or os.environ.get(SRC_DIR_ENV) or None
    if any(not s.partition("@")[0].startswith("/") for s in sources):
        src_dir = path_from_env(a.src_dir, SRC_DIR_ENV, "--src_dir")
    rows_for = [int(x) for x in a.strands.split(",")] if a.strands else list(range(a.k))
    if len(set(rows_for)) != len(rows_for) or not all(0 <= x < a.k for x in rows_for):
        raise SystemExit(f"--strands {a.strands}: distinct strands in [0, {a.k})")
    if a.tile and (kinds != ["diet"] or len(rows_for) != 1):
        raise SystemExit("--tile builds the diet kind for one strand (--kinds diet --strands S)")
    if rows_for != list(range(a.k)) and kinds not in (["diet"], ["front"]):
        raise SystemExit("--strands builds one kind at a time: --kinds diet or --kinds front")
    modes = a.insert_at.split(",")
    if len(modes) == 1:
        modes = modes * a.k
    if len(modes) != a.k or not set(modes) <= set(INSERT_MODES):
        raise SystemExit(f"--insert_at {a.insert_at}: one mode or {a.k}, each of para/sentence/line/start")
    reg = make_registry(a.facts, a.seed, a.k)
    reg["sources"] = sources
    if (out / "registry.json").exists():
        old_reg = json.loads((out / "registry.json").read_text())
        if old_reg != reg:
            raise SystemExit(f"the registry in {out} differs from this seed/fact count's registry")
        for k in kinds:
            if (out / k).exists():
                raise SystemExit(f"{out}/{k} exists; remove it first")
    else:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"{out} exists and is not empty")
        out.mkdir(parents=True, exist_ok=True)
        (out / "registry.json").write_text(json.dumps(reg, indent=1))
    jobs = []
    s = 0
    # train windows from [0.3, 1.0) of each source, held-out windows from [0.1, 0.3)
    for kind, n in (("diet", a.diet_episodes), ("aware", a.aware_episodes), ("front", a.front_episodes)):
        if kind not in kinds:
            continue
        tile = bool(a.tile) and kind == "diet"
        jobs.append((kind, a.heldout, a.seed + 1000 + s, str(out / kind / "heldout" / "shard_00000.npz"), sources,
                     (0.1, 0.3), reg, a.window, a.facts_per_window, modes, rows_for, tile, src_dir)); s += 1
        if tile:
            src_len = len(open_source(sources[rows_for[0]], src_dir))
            n_tiles = int(src_len * 0.7) // a.window
            n_sh = max(1, int(np.ceil(n_tiles / a.per_shard)))
            for i in range(n_sh):
                r0, r1 = 0.3 + 0.7 * i / n_sh, 0.3 + 0.7 * (i + 1) / n_sh
                jobs.append((kind, 0, a.seed + s, str(out / kind / "train" / f"shard_{i:05d}.npz"), sources,
                             (r0, r1), reg, a.window, a.facts_per_window, modes, rows_for, True, src_dir)); s += 1
            continue
        for i in range(int(np.ceil(n / a.per_shard))):
            jobs.append((kind, min(a.per_shard, n - i * a.per_shard), a.seed + s,
                         str(out / kind / "train" / f"shard_{i:05d}.npz"), sources, (0.3, 1.0), reg, a.window,
                         a.facts_per_window, modes, rows_for, False, src_dir)); s += 1
    t0 = time.time()
    stats = []
    with Pool(a.workers) as pool:
        for i, st in enumerate(pool.imap_unordered(build_shard, jobs)):
            stats.append(st)
            print(f"{i + 1}/{len(jobs)} shards, {time.time() - t0:.0f}s, {st}", flush=True)
    man = {"sources": sources, "facts_per_strand": a.facts, "seed": a.seed, "insert_at": a.insert_at, "k": a.k,
           "rows_for": rows_for, "facts_per_window": a.facts_per_window,
           "by_kind": {k: {"episodes": sum(x["episodes"] for x in stats if x["kind"] == k),
                           "tokens": sum(x["tokens"] for x in stats if x["kind"] == k)} for k in ("diet", "aware", "front")}}
    (out / f"manifest-{'-'.join(kinds)}.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man), flush=True)


if __name__ == "__main__":
    main()
