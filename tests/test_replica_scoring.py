"""A scoring replica owns its encoder. The exact-ID protocol does not retokenize."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from kotodama.posttrain import corpus, lawbench, loom  # noqa: E402
from kotodama.serve import server  # noqa: E402
from kotodama.serve.score_client import ScoreEncoders, ScoringMismatch  # noqa: E402


class _Model:
    def __init__(self):
        self.config = SimpleNamespace(vocab_size=5, tokenizer="nested/encoder.json", tokenizer_sha256="a" * 64)

    def __call__(self, x):
        logits = torch.zeros(*x.shape, 5)
        logits[..., 3] = 10
        return {"logits": logits}


class _Encoder:
    east = 3

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"sky": [1], " east": [self.east], "long": [2, 2, 1], " long": [3, 4, 2],
                "<|endoftext|>": [0], "": []}[text]


@pytest.fixture
def replica(monkeypatch):
    async def run(fn, req):
        return fn(req)
    model, tokenizer = _Model(), _Encoder()
    monkeypatch.setattr(server, "_device", "cpu")
    monkeypatch.setattr(server, "_max_seq_len", 12)
    monkeypatch.setattr(server, "_model_name", lambda: "toy")
    monkeypatch.setattr(server, "_model", model)
    monkeypatch.setattr(server, "_tokenizer", tokenizer)
    monkeypatch.setattr(server, "_run_generation", run)
    return TestClient(server.app), model, tokenizer


def test_exact_response_and_mixed_request(replica):
    client, _, _ = replica
    ids = {"items": [{"id": "x", "prompt_ids": [1], "completion_ids": []}]}
    r = client.post("/score_tokens", json=ids)
    assert r.content == b'{"results":[{"id":"x","n_tokens":0,"sum_nll":0.0,"mean_nll":null}],"model":"toy"}'
    text = {"pairs": [{"id": "y", "prompt": "sky", "completion": " east"}]}
    assert client.post("/score_tokens", json={**ids, **text}).status_code == 422
    assert client.post("/score_tokens", json={"pairs": ids["items"]}).status_code == 422


def test_text_uses_the_replica_and_keeps_order(replica, monkeypatch):
    client, m, t = replica
    monkeypatch.setattr(server, "LOGPROB_MAX_TOTAL_TOKENS", 4)
    pairs = [{"id": "x", "prompt": "long", "completion": " long", "max_prompt_tokens": 2, "max_completion_tokens": 2},
             {"id": "y", "prompt": "sky", "completion": " east"},
             {"id": "z", "prompt": "<|endoftext|>", "completion": ""}]
    response = client.post("/score_tokens", json={"pairs": pairs})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["tokenizer"] == "encoder.json" and body["tokenizer_sha256"] == "a" * 64
    assert [r["id"] for r in body["results"]] == ["x", "y", "z"]
    exact = client.post("/score_tokens", json={"items": [{"id": "x", "prompt_ids": [2, 1],
                                                           "completion_ids": [3, 4]}]}).json()
    assert body["results"][0] == exact["results"][0]
    assert body["results"][1]["sum_nll"] < .01 and body["results"][2]["n_tokens"] == 0
    t.east = 4
    m.config.tokenizer_sha256 = "b" * 64
    other = client.post("/score_tokens", json={"pairs": pairs}).json()
    assert other["results"][1]["sum_nll"] > 9.
    check = ScoreEncoders()
    check.check(body, pairs)
    with pytest.raises(ScoringMismatch, match="different tokenizers"):
        check.check(other, pairs)
    with pytest.raises(ScoringMismatch, match="in order"):
        check.check(body, pairs[::-1])


def test_text_fluency_includes_encoder_across_workers(replica):
    client, m, _ = replica
    rows = [{"cell": "c", "item": "i", "kind": "completion", "draws": [{"text": " east"}]}]
    items = lawbench.fluency_items(rows, {"i": {"prompt": "sky"}})
    assert items == [{"id": "c|i", "prompt": "sky", "completion": " east",
                      "max_prompt_tokens": 3000, "max_completion_tokens": 512}]
    def handle(request):
        answer = client.post("/score_tokens", json=json.loads(request.content))
        return httpx.Response(answer.status_code, json=answer.json())
    encoders = ScoreEncoders()
    def score():
        return corpus.score_fluency(items, "http://example", transport=httpx.MockTransport(handle),
                                    per_item=True, encoders=encoders)
    result = score()
    assert result["tokens"] == 1 and result["items"]["c|i"][1] == 1
    assert result["tokenizer_sha256"] == "a" * 64
    m.config.tokenizer_sha256 = "b" * 64
    with pytest.raises(ScoringMismatch, match="different tokenizers"):
        score()


def test_loom_sends_text_and_keeps_models_separate():
    sent = []
    def handle(request):
        body = json.loads(request.content)
        sent.append(body)
        if body["model"] == "old":
            return httpx.Response(422)
        key = "a" if len(sent) == 1 else "b"
        return httpx.Response(200, json={"tokenizer": "encoder.json", "tokenizer_sha256": key * 64,
                                         "results": [{"id": "0", "n_tokens": 2, "mean_nll": 1., "sum_nll": 2.}]})
    async def call():
        scorer, close = loom.http_scorer(["http://example"], transport=httpx.MockTransport(handle), model="base",
                                         max_completion_tokens=1024)
        pair = [("<|endoftext|>", " east")]
        try:
            assert await scorer(pair) == [-1.]
            assert await scorer(pair, model="carry") == [-1.]
            with pytest.raises(ScoringMismatch, match="different tokenizers"):
                await scorer(pair)
            with pytest.raises(ScoringMismatch, match="422"):
                await scorer(pair, model="old")
        finally:
            await close()
    asyncio.run(call())
    assert [s["model"] for s in sent] == ["base", "carry", "base", "old"]
    assert sent[0]["pairs"] == [{"id": "0", "prompt": "<|endoftext|>", "completion": " east",
                                 "max_prompt_tokens": 3500, "max_completion_tokens": 1024}]
