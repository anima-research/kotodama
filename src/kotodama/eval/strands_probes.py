"""Scoring strand prompt rows: the in-loop crossing gauge of ``kotodama.training.strands_train`` and any offline read
of the same rows share this one code path.

A row (one JSON object per line) is ``{"id", "condition", "strands", "candidates", "gold" | "gold_set", ...}``.
``strands`` holds up to K strands of ``{"trunk", "tick0", "tick1", "valid"}``: the trunk text at tick -1, then the
tick-0 and tick-1 text. Each strand's text is tokenized whole, and every token takes the tick of the segment its
first character falls in. The answer is read at the asker's last token (the row's strand 0, rotated to strand
``asker``), over the candidates' first tokens. Optional fields: ``register``, ``k`` or ``cell``, ``mentioned``,
and for the crossing gauge ``base_id`` and ``queried_strand``.

The crossing gauge reads two conditions of one scene (``register``, ``base_id``): ``cross0``, where each partner
strand names a candidate in its tick-0 line and the asker is asked about one partner's (``queried_strand``), and
``resample0``, the same scene with the partners' lines resampled. Per row, s = P(gold) − mean P(the other
candidates), a softmax over the candidates' first-token log-probs; R-bind = mean s(cross0) − mean s(resample0).
The ``*_sums`` helpers return (sum, count) pairs so that ranks can all-reduce them before dividing.
The ``hfx_*`` helpers and the trainer's ``eval/hfx_loop/*`` metric keys are this crossing gauge's names.
"""

from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn.functional as F

from kotodama.model.strand_decode import PAD_TICK

#: (scene key) -> (queried strand, {partner strand j: the candidate its tick-0 line names}).
SceneInfo = dict[tuple[str, str], tuple[int, dict[int, str]]]

#: The per-source cells that :func:`hfx_loop_source_sums` fills: (condition, partner strand, "comp" | "gold").
HFX_SOURCE_KEYS = [(c, j, role) for j in (1, 2, 3) for role in ("comp", "gold") for c in ("cross0", "resample0")]


def encode_strand(tok: Any, s: dict[str, Any]) -> tuple[list[int], list[int]]:
    """One strand -> (token ids, ticks). An invalid strand is empty."""
    if not s["valid"]:
        return [], []
    segs = [(s["trunk"], -1), (s["tick0"], 0), (s["tick1"], 1)]
    text = "".join(t for t, _ in segs)
    bounds, pos = [], 0
    for t, tk in segs:
        bounds.append((pos, pos + len(t), tk)); pos += len(t)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ticks = []
    for (c0, _c1) in enc["offset_mapping"]:
        tk = next((t for b0, b1, t in bounds if b0 <= c0 < b1), bounds[-1][2])
        ticks.append(tk)
    return list(enc["input_ids"]), ticks


@torch.no_grad()
def score_rows(model: Any, tok: Any, rows: list[dict], k: int, dev: torch.device, asker: int = 0, batch: int = 8,
               pad_to: int = 0, cand_cache: dict[str, int] | None = None,
               feedback_passes: int = 1) -> list[dict[str, Any]]:
    """Per-row results: id, condition, register, k, hit1, margin, p_gold, cand_lps (and argmax_in_mentioned when the
    row names ``mentioned``).

    ``pad_to`` > 0 rounds each batch's length up to a multiple of it (fewer distinct shapes for a compiled model);
    results do not change, since padding is invalid and the answer is read at the asker's last real token. A row
    with fewer strands than K gets blank strands after its own. Raises ValueError for a row with more than K.
    """
    W = model.get_lm_head_weight()
    cache = {} if cand_cache is None else cand_cache

    def first_tok(c: str) -> int:
        if c not in cache:
            cache[c] = tok.encode(c, add_special_tokens=False)[0]
        return cache[c]

    results: list[dict[str, Any]] = []
    for b0 in range(0, len(rows), batch):
        chunk = rows[b0:b0 + batch]
        enc = [[encode_strand(tok, s) for s in r["strands"]] for r in chunk]
        if any(len(e) > k for e in enc):
            raise ValueError(f"a row has more strands than the model's K={k}")
        enc = [e + [([], [])] * (k - len(e)) for e in enc]      # a row with fewer strands than K: blank extra strands
        if asker:                                       # row strand j -> strand (j + asker) % K
            enc = [[e[(j - asker) % k] for j in range(k)] for e in enc]
        L = max(len(ids) for e in enc for ids, _ in e)
        if pad_to:
            L = -(-L // pad_to) * pad_to
        n = len(chunk) * k
        ids = torch.zeros(n, L, dtype=torch.long)
        ticks = torch.full((n, L), PAD_TICK, dtype=torch.long)
        valid = torch.zeros(n, L, dtype=torch.bool)
        last = []
        for i, e in enumerate(enc):
            for j, (sid, stk) in enumerate(e):
                r_ = i * k + j
                if sid:
                    ids[r_, :len(sid)] = torch.tensor(sid); ticks[r_, :len(stk)] = torch.tensor(stk)
                    valid[r_, :len(sid)] = True
            last.append(len(e[asker][0]) - 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(ids.to(dev), strand_ticks=ticks.to(dev), strand_valid=valid.to(dev), return_hidden=True,
                      **({"feedback_passes": feedback_passes} if feedback_passes > 1 else {}))["hidden"]
        for i, r in enumerate(chunk):
            lp = torch.log_softmax(F.linear(h[i * k + asker, last[i]].float(), W.float()), -1)
            cand = [(c, float(lp[first_tok(c)])) for c in r["candidates"]]
            gold = {(" " + g) if not g.startswith(" ") else g for g in (r.get("gold_set") or [r["gold"]])}
            g = [v for c, v in cand if c in gold]
            o = [v for c, v in cand if c not in gold]
            top = max(cand, key=lambda x: x[1])[0]
            pr = torch.softmax(torch.tensor([v for _, v in cand]), 0)     # renormalised over the candidates
            p_gold = float(sum(pr[j] for j, (c, _) in enumerate(cand) if c in gold))
            res = {"id": r["id"], "condition": r["condition"], "register": r.get("register"),
                   "k": r.get("k", (r.get("cell") or [0])[0]), "hit1": float(top in gold),
                   "margin": (max(g) - max(o)) if g and o else float("nan"), "p_gold": p_gold,
                   "cand_lps": {c.strip(): round(v, 4) for c, v in cand}}
            if r.get("mentioned"):
                ment = {(" " + m) if not m.startswith(" ") else m for m in r["mentioned"]}
                res["argmax_in_mentioned"] = float(top in ment)
            results.append(res)
    return results


def scene_s(res: dict[str, Any], gold: str) -> float:
    """s = P(gold) − mean P(others), softmax over the candidates' first-token log-probs (cand_lps)."""
    names = list(res["cand_lps"])
    p = torch.softmax(torch.tensor([res["cand_lps"][c] for c in names]), 0)
    g = gold.strip()
    if g not in names:
        raise ValueError(f"{res['id']}: gold {gold!r} not among candidates {names}")
    gi = names.index(g)
    others = [float(p[j]) for j in range(len(names)) if j != gi]
    return float(p[gi]) - sum(others) / max(1, len(others))


def hfx_loop_sums(rows: list[dict], results: list[dict[str, Any]]) -> dict[str, tuple[float, int]]:
    """Per condition (cross0 / resample0): (sum of s, count), so ranks can all-reduce before dividing."""
    out: dict[str, list[float]] = {"cross0": [0.0, 0], "resample0": [0.0, 0]}
    for r, res in zip(rows, results):
        if res["condition"] in out:
            out[res["condition"]][0] += scene_s(res, r["gold"]); out[res["condition"]][1] += 1
    return {c: (v[0], int(v[1])) for c, v in out.items()}


def hfx_loop_sums_by_q(rows: list[dict], results: list[dict[str, Any]],
                       scenes: SceneInfo | None = None,
                       ) -> dict[tuple[str, int], tuple[float, int]]:
    """As hfx_loop_sums, split by the row's queried strand: {(condition, queried_strand): (sum of s, count)}.

    The keyed / unkeyed split reads from these: unkeyed copy = -(R_s1 + R_s2), keyed = R_s3 - unkeyed (one channel).
    resample0 rows carry no queried strand of their own and inherit their scene's (the cross0 row with the same
    (register, base_id)). Pass ``scenes`` (``hfx_scene_info`` over the whole battery) whenever ``rows`` is one rank's
    shard: a strided shard never holds a scene's cross0 and resample0 rows together.
    """
    if scenes is not None:
        q_of = {k: v[0] for k, v in scenes.items()}
    else:
        q_of = {(r.get("register"), r.get("base_id")): r["queried_strand"] for r in rows
                if r.get("condition") == "cross0" and r.get("queried_strand") is not None}
    out: dict[tuple[str, int], list[float]] = {}
    for r, res in zip(rows, results):
        if res["condition"] not in ("cross0", "resample0"):
            continue
        q = r.get("queried_strand")
        if q is None:
            q = q_of.get((r.get("register"), r.get("base_id")))
        if q is not None:
            key = (res["condition"], int(q))
            acc = out.setdefault(key, [0.0, 0])
            acc[0] += scene_s(res, r["gold"]); acc[1] += 1
    return {k: (v[0], int(v[1])) for k, v in out.items()}


def hfx_scene_info(all_rows: list[dict]) -> SceneInfo:
    """Per scene (register, base_id), from the whole battery's cross0 rows: (queried strand, {partner strand j: the
    candidate named in its tick-0 line}). Raises ValueError for a partner line that names no candidate or more than
    one, a cross0 row without ``queried_strand``, or a battery with no cross0 rows."""
    info: SceneInfo = {}
    for r in all_rows:
        if r.get("condition") != "cross0":
            continue
        cands = [c.strip() for c in r["candidates"]]
        objs: dict[int, str] = {}
        for j, st in enumerate(r["strands"][1:], start=1):
            hit = [c for c in cands if re.search(rf"\b{re.escape(c)}\b", st["tick0"])]
            if len(hit) != 1:
                raise ValueError(f"{r['id']}: partner {j} names {hit}, not one candidate")
            objs[j] = hit[0]
        if r.get("queried_strand") is None:
            raise ValueError(f"{r['id']}: cross0 row without queried_strand")
        info[(r["register"], r["base_id"])] = (int(r["queried_strand"]), objs)
    if not info:
        raise ValueError("hfx_scene_info: no cross0 rows")
    return info


def hfx_loop_source_sums(rows: list[dict], results: list[dict[str, Any]], scenes: SceneInfo,
                         ) -> dict[tuple[str, int, str], tuple[float, int]]:
    """The per-source read as sums that all-reduce across ranks.

    For each cross0 / resample0 row and partner strand j: the raw first-token log-prob of j's object (not
    renormalised over the candidates), keyed (condition, j, "gold" if j is the queried strand else "comp").
    ``hfx_source_reads`` turns the reduced sums into copy_j and keyed_j. Every scene has both conditions in the
    battery, so the difference of means equals the paired per-scene mean once all ranks are summed.
    """
    out: dict[tuple[str, int, str], list[float]] = {}
    for r, res in zip(rows, results):
        cond = res["condition"]
        if cond not in ("cross0", "resample0"):
            continue
        q, objs = scenes[(r["register"], r["base_id"])]
        lps = {k.strip(): float(v) for k, v in res["cand_lps"].items()}
        for j, obj in objs.items():
            acc = out.setdefault((cond, j, "gold" if j == q else "comp"), [0.0, 0])
            acc[0] += lps[obj]; acc[1] += 1
    return {k: (v[0], int(v[1])) for k, v in out.items()}


def hfx_source_reads(sums: dict[tuple[str, int, str], tuple[float, int]]) -> dict[str, float]:
    """copy_j = lift of j's object as a competitor; keyed_j = its lift as the gold minus copy_j (nats, raw log-probs;
    lift = mean cross0 − mean resample0). A source with an empty cell is left out."""
    def mean(key: tuple[str, int, str]) -> float | None:
        t, n = sums.get(key, (0.0, 0))
        return t / n if n else None
    out: dict[str, float] = {}
    for j in (1, 2, 3):
        m = {(c, role): mean((c, j, role)) for c in ("cross0", "resample0") for role in ("comp", "gold")}
        if any(v is None for v in m.values()):
            continue
        copy = m[("cross0", "comp")] - m[("resample0", "comp")]
        out[f"copy_s{j}"] = copy
        out[f"keyed_s{j}"] = (m[("cross0", "gold")] - m[("resample0", "gold")]) - copy
    return out
