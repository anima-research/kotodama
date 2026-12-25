"""Strand prompt-row scoring (kotodama.eval.strands_probes): tick assignment, scoring rows on a tiny strands model
(blank strands for short rows, the asker rotation, padding that changes nothing), and the crossing gauge's sums."""

from __future__ import annotations

import math
import re

import pytest
import torch

from kotodama.eval import strands_probes as sp
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

K = 4
TINY = dict(hidden_size=64, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=32, intermediate_size=128,
            vocab_size=97, max_position_embeddings=256, attn_impl="sdpa", use_liger=False, attn_res=True,
            attn_res_boundaries=[0, 2, 4])


class WordTok:
    """A word-level tokenizer with offsets: each token is a word with its leading whitespace."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def _id(self, w: str) -> int:
        return self.vocab.setdefault(w, 1 + len(self.vocab) % 96)

    def __call__(self, text: str, return_offsets_mapping: bool = False, add_special_tokens: bool = False) -> dict:
        spans = [(m.start(), m.end()) for m in re.finditer(r"\s*\S+", text)]
        return {"input_ids": [self._id(text[a:b]) for a, b in spans], "offset_mapping": spans}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self(text)["input_ids"]


def _strand(trunk: str, t0: str, t1: str = "", valid: bool = True) -> dict:
    return {"trunk": trunk, "tick0": t0, "tick1": t1, "valid": valid}


def _rows() -> list[dict]:
    names = ["Ana", "Bo", "Cy"]
    rows = []
    for i in range(3):
        partners = [_strand("At the fair", f" {n} brought a lamp.") for n in names]
        rows.append({"id": f"s{i}/cross0", "condition": "cross0", "register": "fair", "base_id": f"s{i}",
                     "queried_strand": 1 + i, "gold": names[i], "candidates": [" Ana", " Bo", " Cy"],
                     "strands": [_strand("At the fair", " Who brought the lamp?", " It was")] + partners})
        rows.append({"id": f"s{i}/resample0", "condition": "resample0", "register": "fair", "base_id": f"s{i}",
                     "gold": names[i], "candidates": [" Ana", " Bo", " Cy"],
                     "strands": [_strand("At the fair", " Who brought the lamp?", " It was")]
                     + [_strand("At the fair", " someone brought a lamp.") for _ in names]})
    return rows


@pytest.fixture(scope="module")
def model() -> KotodamaModel:
    torch.manual_seed(0)
    m = KotodamaModel(KotodamaModelConfig(**TINY, strand_k=K, strand_link_layers=[1, 3, 5])).eval()
    for link in m.strand_links.values():                 # a non-zero write, as after some training
        link.r_ema.fill_(1.0)
        with torch.no_grad():
            link.alpha.fill_(torch.atanh(torch.tensor(0.3)).item())
    return m


def test_encode_strand_ticks_follow_segments() -> None:
    tok = WordTok()
    ids, ticks = sp.encode_strand(tok, _strand("one two", " three", " four five"))
    assert len(ids) == 5 and ticks == [-1, -1, 0, 1, 1]
    assert sp.encode_strand(tok, _strand("x", "y", valid=False)) == ([], [])


def test_score_rows_shapes_rotation_and_padding(model: KotodamaModel) -> None:
    tok = WordTok()
    rows = _rows()
    res = sp.score_rows(model, tok, rows, K, torch.device("cpu"), batch=4)
    assert [r["id"] for r in res] == [r["id"] for r in rows]
    for r in res:
        assert set(r["cand_lps"]) == {"Ana", "Bo", "Cy"} and 0.0 <= r["p_gold"] <= 1.0
        assert r["hit1"] in (0.0, 1.0) and math.isfinite(r["margin"]) and r["register"] == "fair"
        assert all(v <= 0 for v in r["cand_lps"].values())
    padded = sp.score_rows(model, tok, rows, K, torch.device("cpu"), batch=4, pad_to=16)
    for a, b in zip(res, padded):
        for c in a["cand_lps"]:
            assert a["cand_lps"][c] == pytest.approx(b["cand_lps"][c], abs=2e-3)
    again = sp.score_rows(model, tok, rows, K, torch.device("cpu"), batch=2)
    for a, b in zip(res, again):
        for c in a["cand_lps"]:
            assert a["cand_lps"][c] == pytest.approx(b["cand_lps"][c], abs=2e-3)
    short = [dict(rows[0], strands=rows[0]["strands"][:2])]           # fewer strands than K: blank strands
    assert len(sp.score_rows(model, tok, short, K, torch.device("cpu"))) == 1
    rotated = sp.score_rows(model, tok, rows[:1], K, torch.device("cpu"), asker=2)
    assert set(rotated[0]["cand_lps"]) == {"Ana", "Bo", "Cy"}
    with pytest.raises(ValueError, match="more strands"):
        sp.score_rows(model, tok, [dict(rows[0], strands=rows[0]["strands"] * 2)], K, torch.device("cpu"))


def _res(rid: str, cond: str, lps: dict[str, float]) -> dict:
    return {"id": rid, "condition": cond, "cand_lps": lps}


def test_crossing_gauge_sums() -> None:
    rows = _rows()
    lp = {"Ana": math.log(0.5), "Bo": math.log(0.3), "Cy": math.log(0.2)}
    flat = {"Ana": math.log(1 / 3), "Bo": math.log(1 / 3), "Cy": math.log(1 / 3)}
    results = [_res(r["id"], r["condition"], lp if r["condition"] == "cross0" else flat) for r in rows]
    assert sp.scene_s(results[0], "Ana") == pytest.approx(0.5 - 0.25)
    assert sp.scene_s(results[1], " Bo") == pytest.approx(0.0)
    with pytest.raises(ValueError, match="not among"):
        sp.scene_s(results[0], "Dee")
    sums = sp.hfx_loop_sums(rows, results)
    s_c = (0.5 - 0.25) + (0.3 - 0.35) + (0.2 - 0.4)
    assert sums["cross0"] == (pytest.approx(s_c), 3) and sums["resample0"] == (pytest.approx(0.0), 3)
    scenes = sp.hfx_scene_info(rows)
    assert scenes[("fair", "s0")] == (1, {1: "Ana", 2: "Bo", 3: "Cy"})
    byq = sp.hfx_loop_sums_by_q(rows, results, scenes)
    assert byq[("cross0", 1)] == (pytest.approx(0.25), 1) and byq[("resample0", 3)][1] == 1
    assert sp.hfx_loop_sums_by_q(rows, results) == byq                 # whole battery: scenes inferred
    # a shard of resample0 rows alone: their queried strand comes from the whole battery's scenes
    assert ("resample0", 1) in sp.hfx_loop_sums_by_q(rows[1::2], results[1::2], scenes)
    assert sp.hfx_loop_sums_by_q(rows[1::2], results[1::2]) == {}
    src = sp.hfx_loop_source_sums(rows, results, scenes)
    assert set(src) == set(sp.HFX_SOURCE_KEYS)
    reads = sp.hfx_source_reads(src)
    # strand 1's object is Ana: gold once (scene s0), competitor twice (s1, s2)
    assert reads["copy_s1"] == pytest.approx(math.log(0.5) - math.log(1 / 3))
    assert reads["keyed_s1"] == pytest.approx(0.0)
    assert set(reads) == {f"{p}_s{j}" for p in ("copy", "keyed") for j in (1, 2, 3)}
    assert sp.hfx_source_reads({}) == {}


def test_scene_info_refusals() -> None:
    rows = _rows()
    bad = [dict(rows[0], strands=[rows[0]["strands"][0], _strand("x", " Ana and Bo came.")])]
    with pytest.raises(ValueError, match="not one candidate"):
        sp.hfx_scene_info(bad)
    no_q = [{k: v for k, v in rows[0].items() if k != "queried_strand"}]
    with pytest.raises(ValueError, match="queried_strand"):
        sp.hfx_scene_info(no_q)
    with pytest.raises(ValueError, match="no cross0"):
        sp.hfx_scene_info(rows[1::2])
