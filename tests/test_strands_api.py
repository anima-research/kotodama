"""Strands serving (kotodama.serve.strands_api) on a tiny looped diamond, CPU, float64, through the HTTP router.

Greedy generation must equal a greedy loop over the uncached strand forward: per row (prefixes of different lengths,
so rows wait in (tick, column) order, with the links live, cut and under a hearing mask) and merged (the token and
the merge weights of the position that predicted it). The confidence mix must equal softmax(-H) of the uncached
links-cut rows' next-token entropies; score must equal the forward's log-probabilities; a stream must end with the
whole response; the model's switches must be restored after every request."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from kotodama.model.strand_decode import PAD_TICK, advance_mask
from kotodama.serve import strands_api

K = 3
# the decoder tests' tiny looped diamond: 2 prelude + a 3-layer core run twice (the band, joint links in both passes)
# + 2 coda; deltas with an extra delta and a grown strand, roles, the merge at the loop's end
TINY_LOOP = dict(hidden_size=64, num_layers=10, num_attention_heads=2, num_kv_heads=1, head_dim=32,
                 intermediate_size=128, vocab_size=97, max_position_embeddings=64, attn_impl="sdpa",
                 use_liger=False, attn_res=True, attn_res_boundaries=[0, 2, 5, 8],
                 loop_start=2, loop_len=3, loop_times=2)
BAND = dict(strand_k=K, strand_link_layers=[3, 6], strand_team=True, strand_band_start=2, strand_merge_layer=8,
            strand_delta_rank=4, strand_link_partners="all", strand_role_bias=True, strand_delta_extra_rank=2,
            strand_k_grown=1)


def _model(seed: int = 0):
    from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

    torch.manual_seed(seed)
    m = KotodamaModel(KotodamaModelConfig(**TINY_LOOP, **BAND)).double().eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if any(s in name for s in ("strand_delta", "src_k", "trunk_k", "null_k", "strand_merge.down",
                                       "strand_role", "strand_embed", "gate.weight")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        for link in m.strand_links.values():
            link.r_ema.fill_(1.0)
            link.alpha.fill_(torch.atanh(torch.tensor(0.4)).item())
    return m

V = 97


class CharTok:
    """Printable ASCII as ids 1..95, eos 0."""

    eos_token_id = 0

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) - 31 for c in s if 32 <= ord(c) <= 126]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i + 31) if 1 <= i <= 95 else "�" for i in ids)


TOK = CharTok()


@pytest.fixture()
def served():
    m = _model()
    ex = ThreadPoolExecutor(max_workers=1)
    strands_api.attach(m, TOK, torch.device("cpu"), ex, max_len=64)
    app = FastAPI()
    app.include_router(strands_api.router)
    with TestClient(app) as client:
        yield m, client
    strands_api.detach()
    ex.shutdown(wait=True)


def _logits(m, h: torch.Tensor) -> torch.Tensor:
    return h.float() @ m.get_lm_head_weight().detach().float().T


def _penalised(logits: torch.Tensor, ids: list[int], penalty: float) -> torch.Tensor:
    """The server's /generate law: over the unique ids, positive logits / penalty, negative * penalty."""
    out = logits.clone()
    if penalty != 1.0 and ids:
        u = torch.tensor(sorted(set(ids)))
        out[u] = torch.where(out[u] > 0, out[u] / penalty, out[u] * penalty)
    return out


def _ref_rows_greedy(m, trunk: list[int], prefixes: list[list[int]], n_new: int, penalty: float = 1.0,
                     scope: str = "generated") -> list[list[int]]:
    """Greedy rows decode by recomputing the uncached forward each step, rows advancing as the server orders them."""
    rows = [list(trunk) + list(p) for p in prefixes]
    ticks = [[-1] * len(trunk) + [0] * len(p) for p in prefixes]
    fed = [len(trunk)] * K          # tokens whose state exists (the trunk is prefilled)
    out: list[list[int]] = [[] for _ in range(K)]
    while any(len(o) < n_new for o in out):
        active = torch.tensor([len(o) < n_new for o in out])
        go = advance_mask(torch.zeros(K, dtype=torch.long), torch.tensor(fed), active, K, not m.strand_cut)
        L = max(len(r) for r in rows)
        ids = torch.zeros(K, L, dtype=torch.long)
        tk = torch.full((K, L), PAD_TICK, dtype=torch.long)
        va = torch.zeros(K, L, dtype=torch.bool)
        for r in range(K):
            ids[r, :len(rows[r])] = torch.tensor(rows[r])
            tk[r, :len(rows[r])] = torch.tensor(ticks[r])
            va[r, :len(rows[r])] = True
        with torch.no_grad():
            h = m(ids, strand_ticks=tk, strand_valid=va, return_hidden=True)["hidden"]
        for r in range(K):
            if not go[r]:
                continue
            if fed[r] < len(rows[r]):          # a prefix token: feed it, nothing generated
                fed[r] += 1
                continue
            counted = (rows[r][:len(trunk) + len(prefixes[r])] if scope == "row" else []) + out[r]
            t = int(_penalised(_logits(m, h[r, fed[r] - 1]), counted, penalty).argmax())
            rows[r].append(t); ticks[r].append(0); out[r].append(t); fed[r] += 1
    return out


@pytest.mark.parametrize("switch", ["live", "cut", "hear"])
def test_rows_greedy_equals_the_uncached_loop(served, switch: str) -> None:
    m, client = served
    body = {"trunk": "Q: why?", "row_prefix": ["A:", "Bee:", ""], "mode": "rows", "max_new_tokens": 6,
            "temperature": 0.0}
    if switch == "cut":
        body["cut"] = True
    if switch == "hear":
        body["hear"] = [[0, 1, 0], [1, 0, 0], [1, 1, 0]]
    r = client.post("/strands/generate", json=body)
    assert r.status_code == 200, r.text
    got = [row["token_ids"] for row in r.json()["rows"]]
    m.strand_cut = switch == "cut"
    m.strand_hear = torch.tensor(body["hear"], dtype=torch.float32) if switch == "hear" else None
    ref = _ref_rows_greedy(m, TOK.encode(body["trunk"]), [TOK.encode(p) for p in body["row_prefix"]], 6)
    m.strand_cut, m.strand_hear = False, None
    # eos (id 0) ends a row early in both
    for g, rr in zip(got, ref):
        assert g == rr[:len(g)] and (len(g) == 6 or rr[len(g)] == 0)


def _ref_merged_greedy(m, trunk: list[int], n_new: int, confidence: bool = False, mix=None):
    seq, tk = list(trunk), [-1] * len(trunk)
    toks, ws = [], []
    for _ in range(n_new):
        ids = torch.tensor([seq] * K)
        ticks = torch.tensor([tk] * K)
        with torch.no_grad():
            if confidence:
                m.strand_cut = True
                hc = m(ids, strand_ticks=ticks, return_hidden=True)["hidden"]
                m.strand_cut = False
                mix = strands_api.confidence_weights(_logits(m, hc))[0, -1]
                m.strand_merge.mix = mix.tolist()
            if mix is not None:
                m.strand_merge.mix = mix
            o = m(ids, strand_ticks=ticks, return_hidden=True, strand_merge_mid=True)
            m.strand_merge.mix = None
        t = int(_logits(m, o["hidden"][0, -1]).argmax())
        if t == 0:
            break
        toks.append(t); ws.append(o["merge_w"][0, -1].tolist())
        seq.append(t); tk.append(0)
    return toks, ws


@pytest.mark.parametrize("confidence", [False, True])
def test_merged_greedy_equals_the_uncached_loop_with_its_weights(served, confidence: bool) -> None:
    m, client = served
    body = {"trunk": "Question: is it?\nRuling:", "mode": "merged", "max_new_tokens": 6, "temperature": 0.0}
    if confidence:
        body["mix"] = "confidence"
    r = client.post("/strands/generate", json=body)
    assert r.status_code == 200, r.text
    res = r.json()
    toks, ws = _ref_merged_greedy(m, TOK.encode(body["trunk"]), 6, confidence)
    assert res["token_ids"] == toks
    assert torch.allclose(torch.tensor(res["merge_w"]), torch.tensor(ws, dtype=torch.float32), atol=1e-4)
    assert res["lead"] == [max(range(K), key=lambda j: w[j]) for w in res["merge_w"]]


def test_score_equals_the_forward_log_probs(served) -> None:
    m, client = served
    body = {"trunk": "Vote on: tea.", "row_prefix": ["V:", "Vote:", "V:"], "candidates": [" YES", " NO"]}
    r = client.post("/strands/score", json=body)
    assert r.status_code == 200, r.text
    res = r.json()
    trunk = TOK.encode(body["trunk"])
    for c, cand in enumerate(body["candidates"]):
        ct = TOK.encode(cand)
        rows = [trunk + TOK.encode(p) + ct for p in body["row_prefix"]]
        L = max(map(len, rows))
        ids = torch.zeros(K, L, dtype=torch.long)
        tk = torch.full((K, L), PAD_TICK, dtype=torch.long)
        va = torch.zeros(K, L, dtype=torch.bool)
        for r_, row in enumerate(rows):
            ids[r_, :len(row)] = torch.tensor(row)
            tk[r_, :len(trunk)] = -1
            tk[r_, len(trunk):len(row)] = 0
            va[r_, :len(row)] = True
        with torch.no_grad():
            lp = torch.log_softmax(_logits(m, m(ids, strand_ticks=tk, strand_valid=va, return_hidden=True)["hidden"]),
                                   -1)
        for r_, row in enumerate(rows):
            start = len(row) - len(ct)
            want = sum(float(lp[r_, start - 1 + j, t]) for j, t in enumerate(ct))
            assert abs(res["rows"][r_]["logprob"][c] - want) < 1e-4
    for row in res["rows"]:
        assert abs(sum(row["prob"]) - 1.0) < 1e-4


@pytest.mark.parametrize("mix", [None, [1.0, 1.0, 1.0], [2.0, 0.5, 1.0]])
def test_merged_score_equals_the_merged_forward_log_probs(served, mix) -> None:
    m, client = served
    body = {"trunk": "Q: tea?\nRuling: the council says", "candidates": [" yes", " no!"], "mode": "merged"}
    if mix is not None:
        body["mix"] = mix
    r = client.post("/strands/score", json=body)
    assert r.status_code == 200, r.text
    res = r.json()["merged"]
    trunk = TOK.encode(body["trunk"])
    for c, cand in enumerate(body["candidates"]):
        ct = TOK.encode(cand)
        row = trunk + ct
        ids = torch.tensor([row] * K)
        tk = torch.tensor([[-1] * len(trunk) + [0] * len(ct)] * K)
        m.strand_merge.mix = mix
        with torch.no_grad():
            h = m(ids, strand_ticks=tk, return_hidden=True, strand_merge_mid=True)["hidden"]
        m.strand_merge.mix = None
        lp = torch.log_softmax(_logits(m, h[0]), -1)
        want = sum(float(lp[len(trunk) - 1 + j, t]) for j, t in enumerate(ct))
        assert abs(res["logprob"][c] - want) < 1e-4
    assert abs(sum(res["prob"]) - 1.0) < 1e-4
    assert m.strand_merge.mix is None and not m.strand_cut


def test_merged_score_refuses_prefixes_and_the_confidence_mix(served) -> None:
    _, client = served
    base = {"trunk": "Q: tea?", "candidates": [" yes", " no"], "mode": "merged"}
    assert client.post("/strands/score", json={**base, "row_prefix": ["A:", "B:", "C:"]}).status_code == 400
    assert client.post("/strands/score", json={**base, "mix": "confidence"}).status_code == 400


def test_stream_ends_with_the_whole_response_and_switches_are_restored(served) -> None:
    m, client = served
    body = {"trunk": "Say:", "mode": "rows", "max_new_tokens": 5, "temperature": 0.9, "seed": 7, "cut": True,
            "hear": [[0, 1, 1], [1, 0, 1], [1, 1, 0]], "delta_off": True}
    whole = client.post("/strands/generate", json=body).json()
    with client.stream("POST", "/strands/generate", json={**body, "stream": True}) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[-1]["done"] and events[-1]["rows"] == whole["rows"]
    streamed = ["".join(e["text"] for ev in events[:-1] for e in ev["rows"] if e["row"] == r_) for r_ in range(K)]
    assert streamed == [row["text"] for row in whole["rows"]]
    assert m.strand_cut is False and m.strand_hear is None and m.strand_delta_off is False


def test_stop_strings_trim_and_end_a_row(served) -> None:
    _, client = served
    res = client.post("/strands/generate", json={"trunk": "x", "mode": "merged", "max_new_tokens": 12,
                                                  "temperature": 0.0}).json()
    if len(res["text"]) < 3:
        pytest.skip("greedy text too short to cut")
    stop = res["text"][1:3]
    cut = client.post("/strands/generate", json={"trunk": "x", "mode": "merged", "max_new_tokens": 12,
                                                  "temperature": 0.0, "stop": [stop]}).json()
    assert cut["stop"] == "stop" and cut["text"] == res["text"][:res["text"].find(stop)]


def test_bad_requests_are_400_and_no_model_is_404(served) -> None:
    _, client = served
    assert client.post("/strands/generate", json={"trunk": "x", "hear": [[1]]}).status_code == 400
    assert client.post("/strands/generate", json={"trunk": "x", "mode": "merged",
                                                  "row_prefix": ["a", "", ""]}).status_code == 400
    assert client.post("/strands/generate", json={"trunk": "x", "mix": "confidence"}).status_code == 400
    assert client.post("/strands/generate", json={"trunk": "x" * 60, "max_new_tokens": 10}).status_code == 400
    info = client.get("/strands/info").json()
    assert info["strand_k"] == K and info["modes"] == ["rows", "merged"]
    strands_api.detach()
    assert client.get("/strands/info").status_code == 404


def test_pooled_decoders_are_reused_without_changing_results_and_the_pool_stays_bounded(served) -> None:
    _, client = served
    body = {"trunk": "Q: why?", "row_prefix": ["A:", "Bee:", ""], "max_new_tokens": 5, "temperature": 0.0}
    first = client.post("/strands/generate", json=body).json()
    again = client.post("/strands/generate", json=body).json()
    assert [r["token_ids"] for r in first["rows"]] == [r["token_ids"] for r in again["rows"]]
    for j in range(6):
        hear = [[0.0 if (r == s or (r + s + j) % 2) else 1.0 for s in range(K)] for r in range(K)]
        assert client.post("/strands/generate", json={**body, "hear": hear}).status_code == 200
    assert len(strands_api._state.pool) <= strands_api.POOL_SIZE



@pytest.mark.parametrize("scope", ["generated", "row"])
def test_repetition_penalty_is_the_generate_law_per_row(scope: str) -> None:
    """strands_api.sample's penalty per row equals the server's sample_next_token on that row (greedy), and min_p
    drops every token below min_p times the likeliest."""
    from kotodama.serve.server import sample_next_token

    g = torch.Generator().manual_seed(3)
    logits = torch.randn(K, V, generator=g) * 3
    prompts = [[5, 6, 7], [8], [9, 9, 10]]
    generated = [[11, 5], [], [10, 12, 13]]
    seen = strands_api._seen(K, V, prompts, scope, torch.device("cpu"))
    for r, ids in enumerate(generated):
        if ids:
            seen[r, ids] = True
    got = strands_api.sample(logits, 0.0, 1.0, None, 1.7, seen)
    for r in range(K):
        counted = (prompts[r] if scope == "row" else []) + generated[r]
        assert int(got[r]) == sample_next_token(logits[r].clone(), 0.0, 0, 0.0, 1.7, counted)
    probs = torch.softmax(logits, -1)
    draws = torch.stack([strands_api.sample(logits, 1.0, 1.0, torch.Generator().manual_seed(i), min_p=0.2)
                         for i in range(64)])
    for r in range(K):
        assert bool((probs[r, draws[:, r]] >= 0.2 * probs[r].max() - 1e-6).all())


@pytest.mark.parametrize("scope", ["generated", "row"])
def test_rows_greedy_with_a_penalty_equals_the_uncached_loop(served, scope: str) -> None:
    m, client = served
    body = {"trunk": "Q: why why why?", "row_prefix": ["A: I", "Bee: I", ""], "mode": "rows", "max_new_tokens": 8,
            "temperature": 0.0, "repetition_penalty": 1.8, "penalty_scope": scope}
    got = [row["token_ids"] for row in client.post("/strands/generate", json=body).json()["rows"]]
    ref = _ref_rows_greedy(m, TOK.encode(body["trunk"]), [TOK.encode(p) for p in body["row_prefix"]], 8, 1.8, scope)
    for g_, r_ in zip(got, ref):
        assert g_ == r_[:len(g_)] and (len(g_) == 8 or r_[len(g_)] == 0)
    plain = [row["token_ids"] for row in client.post("/strands/generate", json={**body, "repetition_penalty": 1.0}
                                                     ).json()["rows"]]
    assert plain != got


def test_a_request_without_a_penalty_takes_the_server_default(served) -> None:
    _, client = served
    body = {"trunk": "Q: why why why?", "mode": "merged", "max_new_tokens": 8, "temperature": 0.0}
    strands_api._state.default_penalty = 1.8
    default = client.post("/strands/generate", json=body).json()["token_ids"]
    named = client.post("/strands/generate", json={**body, "repetition_penalty": 1.8}).json()["token_ids"]
    off = client.post("/strands/generate", json={**body, "repetition_penalty": 1.0}).json()["token_ids"]
    assert default == named and default != off


# ── batched episodes: one decoder step for every episode; each episode as if it ran alone ──────────────────────────

EPISODES = [{"trunk": "Q: why?", "row_prefix": ["A:", "Bee:", ""]},
            {"trunk": "Is it so, then?", "row_prefix": ["", "No:", "Hm"]},
            {"trunk": "Go.", "row_prefix": ["Yes", "", "C:"]}]


@pytest.mark.parametrize("switch", ["live", "cut", "hear"])
def test_batched_rows_greedy_equal_each_episode_alone(served, switch: str) -> None:
    """Episodes of different trunk and prefix lengths in one batch: each episode's greedy rows equal the uncached loop
    over that episode alone (the decoder pads the shorter trunks with invalid slots)."""
    m, client = served
    body = {"episodes": EPISODES, "mode": "rows", "max_new_tokens": 6, "temperature": 0.0}
    if switch == "cut":
        body["cut"] = True
    if switch == "hear":
        body["hear"] = [[0, 1, 0], [1, 0, 0], [1, 1, 0]]
    r = client.post("/strands/generate", json=body)
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["done"] and len(res["episodes"]) == len(EPISODES)
    m.strand_cut = switch == "cut"
    m.strand_hear = torch.tensor(body["hear"], dtype=torch.float32) if switch == "hear" else None
    for ep, got_ep in zip(EPISODES, res["episodes"]):
        ref = _ref_rows_greedy(m, TOK.encode(ep["trunk"]), [TOK.encode(p) for p in ep["row_prefix"]], 6)
        got = [row["token_ids"] for row in got_ep["rows"]]
        for g, rr in zip(got, ref):
            assert g == rr[:len(g)] and (len(g) == 6 or rr[len(g)] == 0)
    m.strand_cut, m.strand_hear = False, None


@pytest.mark.parametrize("confidence", [False, True])
def test_batched_merged_greedy_equal_each_episode_alone_with_its_weights(served, confidence: bool) -> None:
    m, client = served
    trunks = ["Question: is it?\nRuling:", "Q: tea?\nSay:", "Why not?"]
    body = {"episodes": [{"trunk": t} for t in trunks], "mode": "merged", "max_new_tokens": 6, "temperature": 0.0}
    if confidence:
        body["mix"] = "confidence"
    r = client.post("/strands/generate", json=body)
    assert r.status_code == 200, r.text
    for t, got in zip(trunks, r.json()["episodes"]):
        toks, ws = _ref_merged_greedy(m, TOK.encode(t), 6, confidence)
        assert got["token_ids"] == toks
        assert torch.allclose(torch.tensor(got["merge_w"]), torch.tensor(ws, dtype=torch.float32), atol=1e-4)


def test_batched_score_equals_each_episode_alone(served) -> None:
    _, client = served
    cands = [" YES", " NO"]
    eps = [{"trunk": "Vote on: tea.", "row_prefix": ["V:", "Vote:", "V:"]}, {"trunk": "Vote: go?"},
           {"trunk": "Should we, then, vote?", "row_prefix": ["", "", "Me:"]}]
    r = client.post("/strands/score", json={"episodes": eps, "candidates": cands})
    assert r.status_code == 200, r.text
    got = r.json()["episodes"]
    for ep, g in zip(eps, got):
        alone = client.post("/strands/score", json={**ep, "candidates": cands}).json()
        for gr, ar in zip(g["rows"], alone["rows"]):
            assert max(abs(x - y) for x, y in zip(gr["logprob"], ar["logprob"])) < 1e-6
    merged = client.post("/strands/score", json={"episodes": [{"trunk": "Q: tea?"}, {"trunk": "Q: go?"}],
                                                 "candidates": [" yes", " no"], "mode": "merged"}).json()
    for t, g in zip(["Q: tea?", "Q: go?"], merged["episodes"]):
        alone = client.post("/strands/score", json={"trunk": t, "candidates": [" yes", " no"], "mode": "merged"}).json()
        assert g["merged"]["logprob"] == alone["merged"]["logprob"]


@pytest.mark.parametrize("mode", ["rows", "merged"])
def test_a_sampled_episode_is_the_same_batched_and_alone(served, mode: str) -> None:
    """Each episode samples from its own seed: batched with others it says what it says alone."""
    _, client = served
    eps = ([{**e, "seed": 11 + i} for i, e in enumerate(EPISODES)] if mode == "rows"
           else [{"trunk": t, "seed": 11 + i} for i, t in enumerate(["Q: is it?\nR:", "Say it:", "Why?"])])
    base = {"mode": mode, "max_new_tokens": 6, "temperature": 0.9}
    batched = client.post("/strands/generate", json={**base, "episodes": eps}).json()["episodes"]
    for ep, b in zip(eps, batched):
        alone = client.post("/strands/generate", json={**base, **ep}).json()
        if mode == "rows":
            assert [row["token_ids"] for row in b["rows"]] == [row["token_ids"] for row in alone["rows"]]
        else:
            assert b["token_ids"] == alone["token_ids"]


def test_batched_stream_ends_with_every_episodes_result(served) -> None:
    _, client = served
    body = {"episodes": [{**e, "seed": 3} for e in EPISODES], "mode": "rows", "max_new_tokens": 5, "temperature": 0.9}
    whole = client.post("/strands/generate", json=body).json()
    with client.stream("POST", "/strands/generate", json={**body, "stream": True}) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert events[-1]["done"] and events[-1]["episodes"] == whole["episodes"]
    for e, ep in enumerate(whole["episodes"]):
        for row in ep["rows"]:
            said = "".join(s["text"] for ev in events[:-1] for m_ in ev["episodes"] if m_["episode"] == e
                           for s in m_["rows"] if s["row"] == row["row"])
            assert said == row["text"]


def test_bad_batches_are_400(served) -> None:
    _, client = served
    assert client.post("/strands/generate", json={"trunk": "x", "episodes": [{"trunk": "y"}]}).status_code == 400
    assert client.post("/strands/generate", json={"episodes": [{"trunk": "x"}, {"trunk": ""}]}).status_code == 400
    assert client.post("/strands/generate", json={"episodes": [{"trunk": "x"}, {"trunk": "y" * 60}],
                                                  "max_new_tokens": 10}).status_code == 400
    assert client.post("/strands/generate", json={"episodes": [{"trunk": "x", "row_prefix": ["a"]}]}).status_code == 400
    assert client.post("/strands/generate", json={"episodes": [{"trunk": "x"}] * (strands_api.MAX_EPISODES + 1)}
                       ).status_code == 422


@pytest.mark.parametrize("batched", [False, True])
def test_merged_with_a_fixed_mix_equals_the_merge_with_that_mix(served, batched: bool) -> None:
    """A fixed mix runs as decoder merge weights (so a CUDA step keeps its graph): the tokens and weights the merge
    itself gives with that mix, alone and batched; the model's mix is restored."""
    m, client = served
    mix = [2.0, 0.5, 1.0]
    trunks = ["Question: is it?\nRuling:", "Why so?"] if batched else ["Question: is it?\nRuling:"]
    base = {"mode": "merged", "max_new_tokens": 6, "temperature": 0.0, "mix": mix}
    body = {**base, "episodes": [{"trunk": t} for t in trunks]} if batched else {**base, "trunk": trunks[0]}
    r = client.post("/strands/generate", json=body)
    assert r.status_code == 200, r.text
    got = r.json()["episodes"] if batched else [r.json()]
    for t, g in zip(trunks, got):
        toks, ws = _ref_merged_greedy(m, TOK.encode(t), 6, mix=mix)
        assert g["token_ids"] == toks
        assert torch.allclose(torch.tensor(g["merge_w"]), torch.tensor(ws, dtype=torch.float32), atol=1e-4)
    assert m.strand_merge.mix is None


# ── the row budget and batch buckets ──────────────────────────────────────────────────────────────────────────────


def test_a_padded_batch_equals_each_episode_alone(served) -> None:
    """5 episodes run in a batch of 6 (an idle episode pads it to its bucket): each equals itself alone; the idle one is
    not reported."""
    m, client = served
    eps = EPISODES + [{"trunk": "And?", "row_prefix": ["", "A", ""]}, {"trunk": "Then go, now.", "row_prefix": None}]
    r = client.post("/strands/generate", json={"episodes": eps, "mode": "rows", "max_new_tokens": 5,
                                               "temperature": 0.0})
    assert r.status_code == 200, r.text
    got = r.json()["episodes"]
    assert len(got) == 5
    for ep, g in zip(eps, got):
        alone = client.post("/strands/generate", json={**ep, "mode": "rows", "max_new_tokens": 5,
                                                       "temperature": 0.0}).json()
        assert [row["token_ids"] for row in g["rows"]] == [row["token_ids"] for row in alone["rows"]]
    assert any(d.b == 6 for d in strands_api._state.pool.values())


def test_the_row_budget_refuses_and_bounds_the_pool() -> None:
    m = _model()
    ex = ThreadPoolExecutor(max_workers=1)
    strands_api.attach(m, TOK, torch.device("cpu"), ex, max_len=64, max_rows=4 * K)
    app = FastAPI()
    app.include_router(strands_api.router)
    try:
        with TestClient(app) as client:
            base = {"mode": "rows", "max_new_tokens": 3, "temperature": 0.0}
            # 5 episodes pad to 6 > the 4-episode budget; a 2-episode confidence merge needs 2 decoders x 2 x K
            assert client.post("/strands/generate", json={**base, "episodes": [{"trunk": "x"}] * 5}).status_code == 400
            assert client.post("/strands/generate", json={"mode": "merged", "mix": "confidence", "max_new_tokens": 2,
                                                          "episodes": [{"trunk": "x"}] * 3}).status_code == 400
            ok = client.post("/strands/generate", json={"mode": "merged", "mix": "confidence", "max_new_tokens": 2,
                                                        "temperature": 0.0, "episodes": [{"trunk": "x"}] * 2})
            assert ok.status_code == 200, ok.text
            for b in (1, 2, 3, 1, 2):
                assert client.post("/strands/generate", json={**base, "episodes": [{"trunk": "yo"}] * b}
                                   ).status_code == 200
                assert sum(d.n_rows for d in strands_api._state.pool.values()) <= 4 * K
            # a score over the budget's rows x context
            big = {"episodes": [{"trunk": "y" * 40}] * 20, "candidates": [" a", " b", " c"]}
            assert client.post("/strands/score", json=big).status_code == 400
    finally:
        strands_api.detach()
        ex.shutdown(wait=True)
