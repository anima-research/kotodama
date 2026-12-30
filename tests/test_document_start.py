"""Aligned body tokens, UTF-8 coverage and direct likelihood controls for both input conditions."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import math

import pytest
import torch

from kotodama import presets
from kotodama.eval import document_start as ds, uncheatable as u


class Groups:
    is_fast = True

    def __init__(self, size=1):
        self.size = size
        self.pieces = {}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        assert not add_special_tokens
        spans = [(i, min(i + self.size, len(text))) for i in range(0, len(text), self.size)]
        ids = []
        for i, j in spans:
            item = text[i:j]
            if item not in self.pieces:
                self.pieces[item] = len(self.pieces) + 1
            ids.append(self.pieces[item])
        return {"input_ids": ids, "offset_mapping": spans}

    def decode(self, ids, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join({v: k for k, v in self.pieces.items()}[i] for i in ids)


def settings(**kwargs):
    ref = u.Settings(checkpoint="fixture", config_section="smoke", attn_res=False, attn_res_boundaries=None,
                     rope_fp32=True, tokenizer="fixture", bos_mode="fixed", bos_id=0, chunk_size=7,
                     loss_precision="fp32", max_docs_per_domain=None, max_tokens_per_domain=None,
                     data_source="fixture", device="cpu")
    return replace(ref, **kwargs)


def predict(x):
    values = torch.zeros(x.numel(), 64)
    if x[0, 0] == 0:
        values[:, 1] = 5
    return values


def flat(x):
    return torch.zeros(x.numel(), 64)


def fixture(t, text, cfg, model, peer=None):
    result = u.evaluate(model, lambda s: t(s)["input_ids"], {"test": [text]}, cfg, document_scores=True)
    evidence = result["document_scores"]["domains"]["test"][0]
    return ds.body_row(model, t, peer, cfg, text, evidence), evidence


@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_unchanged_targets_and_one_token_remainder(precision, padded):
    cfg = settings(loss_precision=precision, static_shapes=padded)
    log, official = fixture(Groups(), "a"*15, cfg, predict)
    assert log["chunks"] == 3 and log["tokens"] == 12
    assert log["bare"] == pytest.approx(12 * math.log(64))
    expected = math.log(1 + 63 * math.exp(-5))
    assert log["with_start"] == pytest.approx(12 * expected)
    assert log["excluded_nll"] == log["first_nll"] == pytest.approx(3 * expected)
    if precision == "fp32":
        assert log["with_start"] + log["excluded_nll"] == pytest.approx(official["nll"])
    assert log["bins"][0]["tokens"] == 12
    assert all(b["bare"] == b["with_start"] == 0 for b in log["bins"][1:])


def test_bins_keep_every_reference_transition():
    cfg = settings(chunk_size=1280)
    row, _ = fixture(Groups(), "a" * 1059, cfg, flat)
    assert [b["start"] for b in row["bins"]] == [2, 33, 257, 1025]
    assert [b["tokens"] for b in row["bins"]] == [31, 224, 768, 35]
    assert row["bare"] == row["with_start"] == pytest.approx(1058 * math.log(64))


def test_mismatched_chunks_share_the_same_utf8_bytes(monkeypatch):
    a, b = Groups(1), Groups(2)
    text = "π🌿山é δd Ωβ🦉 ☃ab"
    cfg = settings(chunk_size=6)
    left, _ = fixture(a, text, cfg, flat, b)
    right, _ = fixture(b, text, cfg, flat, a)
    assert left["byte_ranges"] == right["byte_ranges"]
    assert left["tokens_sha256"] == right["peer_tokens_sha256"]
    assert left["peer_tokens_sha256"] == right["tokens_sha256"]
    assert left["tokens"] > right["tokens"] and left["bytes"] == right["bytes"]
    raw = text.encode()
    end = count = 0
    for start, body, stop in left["byte_ranges"]:
        assert start == end and start < body <= stop
        assert raw[start:body].decode()
        assert raw[body:stop].decode()
        count += stop - body
        end = stop
    assert count == left["bytes"] and end == len(raw)
    docs = {"toy": [text, text[::-1]]}
    plain = u.evaluate(flat, lambda t: a(t)["input_ids"], docs, cfg, document_scores=True)
    before = plain.copy()
    monkeypatch.setattr(presets, "load_tokenizer", lambda _: b)
    ds.add_body(plain, flat, a, docs, cfg, "peer")
    extra = plain.pop("body_scores")
    assert before == plain and extra["alignment"] == "shared_utf8"
    assert extra["domains"]["toy"][0] == left
    assert all(x["bytes"] > 0 for x in extra["domains"]["toy"])


def test_mismatched_text_or_encoding_and_normalization_are_refused():
    a, b = Groups(), Groups(2)
    t = "abc defgh"
    cfg = settings()
    _, record = fixture(a, t, cfg, flat)
    with pytest.raises(ValueError, match="text changed"):
        ds.body_row(flat, a, None, cfg, t[::-1], record)
    with pytest.raises(ValueError, match="Encoded"):
        ds.body_row(flat, b, None, cfg, t, record)
    b.decode = lambda *args, **kwargs: "different"
    with pytest.raises(ValueError, match="decode"):
        ds.shared_spans(t, a, b, 7)
    with pytest.raises(ValueError, match="fit"):
        ds.shared_spans(t * 2, a, Groups(8), 4)
    with pytest.raises(ValueError, match="common body"):
        ds.shared_spans(t, a, Groups(30), 64)
    b.is_fast = False
    with pytest.raises(ValueError, match="fast tokenizer"):
        ds.shared_spans(t, a, b, 7)
    assert record["sha256"] == sha256(t.encode()).hexdigest()


def test_perfectly_causal_order_matches_a_manual_score():
    ids = torch.arange(64)

    def logits(x):
        return (x[0].cumsum(0)[:, None] % 7) * (ids.float()[None, :] / 64)

    cfg = settings(chunk_size=7)
    t = Groups()
    text = "abcbdab"
    values, _ = fixture(t, text, cfg, logits)
    expected = []
    for start in (True, False):
        x = torch.tensor(([0] if start else []) + t(text)["input_ids"])
        logp = logits(x[None, :]).double().log_softmax(-1)
        expected.append(sum(-float(logp[i-1, x[i]]) for i in range(1+int(start), len(x))))
    assert values["with_start"] == pytest.approx(expected[0])
    assert values["bare"] == pytest.approx(expected[1])


def test_overlapping_offsets_do_not_cut_inside_a_character():
    class SplitMark:
        is_fast = True
        pieces = list("🌱".encode("utf-8"))

        def __call__(self, text, **kwargs):
            assert text == "🌱ab"
            return {"input_ids": self.pieces + [97, 98],
                    "offset_mapping": [(0, 1)] * len(self.pieces) + [(1, 2), (2, 3)]}

        def decode(self, ids, **kwargs):
            return bytes(ids).decode("utf-8", "replace")

    _, _, left = ds.shared_spans("🌱ab", SplitMark(), Groups(1), 8)
    _, _, right = ds.shared_spans("🌱ab", Groups(1), SplitMark(), 8)
    assert left == [ds.Span(0, 4, 6, (0, 4, 6))]
    assert right == [ds.Span(0, 1, 3, (0, 4, 6))]


def test_first_token_effect_has_the_correct_sign_and_uses_the_configured_start():
    def scores(ids):
        out = torch.zeros(ids.numel(), 64)
        if ids[0, 0] == 61:
            out[:, 1] = 4
        return out

    read, _ = fixture(Groups(), "a"*11, settings(bos_id=61), scores)
    control, _ = fixture(Groups(), "a"*11, settings(), scores)
    assert read["bare"] == control["bare"] == control["with_start"]
    assert read["with_start"] < read["bare"]
