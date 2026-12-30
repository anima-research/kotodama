"""kotodama.eval.uncheatable: BPB math (known answers), chunking, trimming,
data layouts, result schema, the CLI end to end on a tiny checkpoint, and the
hm_backfill mapping."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from kotodama.eval import uncheatable as U
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

V = 300  # stub vocab: byte b -> id b + 1, id 0 = BOS


def encode(text: str) -> list[int]:
    return [b + 1 for b in text.encode("utf-8")]


def uniform_logits(ids: torch.Tensor) -> torch.Tensor:
    return torch.zeros(ids.shape[-1], V)


DOCS = {
    "alpha": ["hello world, this is a document", "tiny bit", "ümlaut ç 字 ok"],
    "beta": ["x" * 50, "print('hi')\n" * 3],
}


def _settings(**kw) -> U.Settings:
    base = dict(checkpoint="stub", config_section="smoke", attn_res=False,
                attn_res_boundaries=None, rope_fp32=False, tokenizer="stub",
                bos_mode="add_default_bos", bos_id=0, chunk_size=4000,
                loss_precision="fp32", max_docs_per_domain=None,
                max_tokens_per_domain=None, data_source="mem", device="cpu")
    base.update(kw)
    return U.Settings(**base)


# ── known answers ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("chunk", [3, 7, 4000])
def test_uniform_model_bpb_known_answer(chunk):
    texts = DOCS["alpha"]
    r = U.eval_domain(uniform_logits, encode, texts, bos_id=0, chunk_size=chunk,
                      loss_precision="fp32")
    n_tok = sum(len(encode(t)) for t in texts)
    n_bytes = sum(len(t.encode()) for t in texts)
    assert r.n_tokens == n_tok and r.n_bytes == n_bytes  # 1 byte = 1 token here
    expect = n_tok * math.log(V) / (n_bytes * math.log(2))
    assert r.bpb == pytest.approx(expect, rel=1e-6)  # fp32 CE: ln V to ~1e-8
    # every token scored exactly once, whatever the chunking
    assert r.nll_mean == pytest.approx(n_tok * math.log(V) / len(texts), rel=1e-6)


def test_bf16_mode_replicates_original_rounding():
    """bf16: per-token loss AND its per-chunk sum are rounded to bf16."""
    ids = encode("x" * 40)
    chunk = 16
    got = U.doc_nll(uniform_logits, ids, 0, chunk, "bf16")
    lnv_bf16 = torch.tensor(math.log(V)).bfloat16()
    expect = 0.0
    for b in range(0, len(ids), chunk):
        n = len(ids[b:b + chunk])
        expect += torch.full((n,), lnv_bf16.item(), dtype=torch.bfloat16).sum().item()
    assert got == expect
    assert got == pytest.approx(len(ids) * math.log(V), rel=5e-3)


def test_bos_prepended_per_chunk_and_scored_targets():
    seen: list[list[int]] = []

    def spy(ids: torch.Tensor) -> torch.Tensor:
        seen.append(ids[0].tolist())
        return torch.zeros(ids.shape[-1], V)

    ids = list(range(1, 11))
    U.doc_nll(spy, ids, bos_id=0, chunk_size=4, loss_precision="fp32")
    assert seen == [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10]]


def test_peaked_model_matches_direct_cross_entropy():
    torch.manual_seed(0)
    table = torch.randn(V, V)

    def bigram(ids: torch.Tensor) -> torch.Tensor:  # logits depend on current token
        return table[ids[0]]

    ids = encode("the quick brown fox")
    got = U.doc_nll(bigram, ids, 0, 4000, "fp32")
    full = torch.tensor([0, *ids])
    ref = F.cross_entropy(table[full[:-1]], full[1:], reduction="sum").item()
    assert got == pytest.approx(ref, rel=1e-6)


def test_short_doc_rejected():
    with pytest.raises(ValueError):
        U.doc_nll(uniform_logits, [5], 0)


# ── trimming ─────────────────────────────────────────────────────────────────

def test_select_docs():
    counts = [10, 20, 30, 40]
    assert U.select_docs(counts) == 4
    assert U.select_docs(counts, max_docs=2) == 2
    assert U.select_docs(counts, max_tokens=25) == 2      # crossing doc kept
    assert U.select_docs(counts, max_tokens=30) == 2      # exactly met
    assert U.select_docs(counts, max_tokens=10_000) == 4
    assert U.select_docs(counts, max_docs=1, max_tokens=1000) == 1
    with pytest.raises(ValueError):
        U.select_docs(counts, max_docs=0)


def test_trimmed_domain_is_prefix_exact():
    texts = DOCS["alpha"]
    full = U.eval_domain(uniform_logits, encode, texts[:2], 0, loss_precision="fp32")
    trimmed = U.eval_domain(uniform_logits, encode, texts, 0, loss_precision="fp32",
                            max_docs=2)
    assert trimmed.trimmed and not full.trimmed
    assert trimmed.n_docs == 2 and trimmed.n_docs_total == 3
    assert trimmed.bpb == full.bpb and trimmed.n_bytes == full.n_bytes
    by_tok = U.eval_domain(uniform_logits, encode, texts, 0, loss_precision="fp32",
                           max_tokens=len(encode(texts[0])) + 1)
    assert by_tok.n_docs == 2


# ── data layouts ─────────────────────────────────────────────────────────────

def test_load_domains_jsonl_and_json(tmp_path):
    (tmp_path / "alpha.jsonl").write_text(
        "\n".join(json.dumps({"content": t}) for t in DOCS["alpha"]) + "\n")
    (tmp_path / "beta.json").write_text(json.dumps(DOCS["beta"]))
    d = U.load_domains(tmp_path)
    assert d == DOCS
    assert U.load_domains(tmp_path / "beta.json") == {"beta": DOCS["beta"]}


def test_load_domains_parquet_groups_in_row_order(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [("beta", "b0"), ("alpha", "a0"), ("beta", "b1"), ("alpha", "a1")]
    table = pa.table({"category": [r[0] for r in rows],
                      "content": [r[1] for r in rows],
                      "date": ["2026-04-01"] * 4})
    sub = tmp_path / "snap" / "data"
    sub.mkdir(parents=True)
    pq.write_table(table, sub / "test-00000-of-00001.parquet")
    d = U.load_domains(tmp_path / "snap")
    assert list(d) == ["beta", "alpha"]
    assert d == {"beta": ["b0", "b1"], "alpha": ["a0", "a1"]}


def test_load_domains_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        U.load_domains(tmp_path)  # empty dir
    with pytest.raises(FileNotFoundError):
        U.load_domains(tmp_path / "nope" / "deeper")


# ── result schema ────────────────────────────────────────────────────────────

def test_evaluate_schema_and_mean():
    res = U.evaluate(uniform_logits, encode, DOCS, _settings(), step=7, tokens=99)
    json.dumps(res)  # serializable
    assert res["schema"] == U.SCHEMA
    assert res["step"] == 7 and res["tokens"] == 99
    assert set(res["domains"]) == {"alpha", "beta"}
    for d in res["domains"].values():
        assert {"bpb", "bpc", "nll_mean", "n_docs", "n_docs_total", "n_tokens",
                "n_bytes", "n_chars", "trimmed"} <= set(d)
    bpbs = [d["bpb"] for d in res["domains"].values()]
    assert res["mean_bpb"] == pytest.approx(sum(bpbs) / 2)
    assert res["n_domains"] == 2 and res["trimmed"] is False
    assert res["settings"]["bos_mode"] == "add_default_bos"


def test_parse_boundaries_and_resolve_arch():
    assert U.parse_boundaries("dd3b") == [0, 1, 3, 7, 15, 19, 24]
    assert U.parse_boundaries("0,2") == [0, 2]
    assert U.parse_boundaries("none") is None
    with pytest.raises(ValueError):
        U.parse_boundaries("bogus")
    # nothing stated: the loader decides from the weights, the published config, then the preset
    assert U.resolve_arch("/no/such.pt", "1b", None) == ("1b", {})
    assert U.resolve_arch("/no/such.pt", "model", "none") == ("3b", {"attn_res": False})
    assert U.resolve_arch("/no/such.pt", "1b", "0,2") == (
        "1b", {"attn_res": True, "attn_res_boundaries": [0, 2]})
    assert U.resolve_arch("kotodama-3b-base-final", None, None) == (
        "3b", {"attn_res": True, "attn_res_boundaries": [0, 1, 3, 7, 15, 19, 24]})


def test_resolve_arch_reads_a_published_directory(tmp_path):
    """A published-weights directory's own config.json gives the shape; its AttnRes is left to the loader."""
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "config.json").write_text(json.dumps({"model_size": "1b-deep", "attn_res": False}))
    assert U.resolve_arch(str(tmp_path), None, None) == ("1b-deep", {})


def test_no_attnres_checkpoint_is_built_without_attnres(tmp_path):
    """A checkpoint trained without AttnRes loads without it when no boundaries are stated (it once got the
    preset's boundaries and zero-init routing)."""
    from kotodama.eval.model_loader import load_model

    cfg = KotodamaModelConfig(hidden_size=64, num_layers=4, num_attention_heads=4, num_kv_heads=2,
                              head_dim=16, intermediate_size=128, vocab_size=256,
                              max_position_embeddings=128, attn_res=False)
    path = tmp_path / "noattn.pt"
    torch.save({"model": KotodamaModel(cfg).state_dict()}, path)
    section, geometry = U.resolve_arch(str(path), "proxy", None)
    model = load_model(str(path), config_section="proxy",
                       attn_res_config=geometry, device="cpu",
                       overrides={k: getattr(cfg, k) for k in ("hidden_size", "num_layers",
                                  "num_attention_heads", "num_kv_heads", "head_dim",
                                  "intermediate_size", "vocab_size", "max_position_embeddings")})
    assert model.config.attn_res is False


# ── CLI end to end on a tiny checkpoint ──────────────────────────────────────

class _StubTok:
    bos_token_id = 0

    def __len__(self) -> int:
        return V

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": encode(text)}


def test_cli_end_to_end(tmp_path, monkeypatch):
    import transformers

    from kotodama import presets

    torch.manual_seed(0)
    shape = presets.shape("smoke")
    cfg = KotodamaModelConfig(**shape, attn_res=True, attn_res_boundaries=[0, 2],
                           rope_fp32=True, attn_impl="sdpa")
    model = KotodamaModel(cfg).eval()
    ck = tmp_path / "run" / "step_00000050.pt"
    ck.parent.mkdir()
    torch.save({"model": model.state_dict(), "step": 123,
                "tokens_consumed": 4567}, ck)
    data = tmp_path / "data"
    data.mkdir()
    for name, texts in DOCS.items():
        (data / f"{name}.json").write_text(json.dumps(texts))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **k: _StubTok()))
    out = tmp_path / "res.json"
    U.main(["--checkpoint", str(ck), "--config-section", "smoke",
            "--attn-res-boundaries", "0,2", "--rope-fp32", "--data-dir", str(data),
            "--domains", "alpha", "--chunk-size", "8", "--loss-precision", "fp32",
            "--device", "cpu", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["step"] == 123 and res["tokens"] == 4567
    assert list(res["domains"]) == ["alpha"]
    s = res["settings"]
    assert s["rope_fp32"] and s["attn_res_boundaries"] == [0, 2]
    assert s["extra"]["attn_impl"] == "sdpa" and s["chunk_size"] == 8

    # independent reference: same weights, chunks of 8 with BOS, fp32 CE
    nll, nbytes = 0.0, 0
    with torch.no_grad():
        for t in DOCS["alpha"]:
            ids = encode(t)
            nbytes += len(t.encode())
            for b in range(0, len(ids), 8):
                x = torch.tensor([[0, *ids[b:b + 8]]])
                lg = model(input_ids=x)["logits"][0]
                nll += F.cross_entropy(lg[:-1], x[0, 1:], reduction="sum").item()
    assert res["domains"]["alpha"]["bpb"] == pytest.approx(
        nll / nbytes / math.log(2), rel=1e-5)


def test_cli_scores_with_the_checkpoints_recorded_tokenizer(tmp_path, monkeypatch):
    """main() encodes with presets.tokenizer_for(model.config) and records that name in the result settings."""
    from kotodama import presets

    torch.manual_seed(0)
    cfg = KotodamaModelConfig(**presets.shape("smoke"), attn_res=True, attn_res_boundaries=[0, 2],
                              rope_fp32=True, attn_impl="sdpa")
    ck = tmp_path / "step_00000001.pt"
    torch.save({"model": KotodamaModel(cfg).state_dict(), "step": 1}, ck)
    data = tmp_path / "data"
    data.mkdir()
    (data / "alpha.json").write_text(json.dumps(DOCS["alpha"]))
    asked = []
    monkeypatch.setattr(presets, "tokenizer_for", lambda config=None: "trained-bpe.json")
    monkeypatch.setattr(presets, "load_tokenizer", lambda name=None: asked.append(name) or _StubTok())
    out = tmp_path / "res.json"
    U.main(["--checkpoint", str(ck), "--config-section", "smoke", "--attn-res-boundaries", "0,2", "--rope-fp32",
            "--data-dir", str(data), "--domains", "alpha", "--chunk-size", "8", "--loss-precision", "fp32",
            "--device", "cpu", "--out", str(out)])
    assert "document_scores" not in json.loads(out.read_text())
    assert asked == ["trained-bpe.json"]
    assert json.loads(out.read_text())["settings"]["tokenizer"] == "trained-bpe.json"
    evidence = tmp_path / "scored.json"
    U.main(["--checkpoint", str(ck), "--config-section", "smoke", "--attn-res-boundaries", "0,2", "--rope-fp32",
            "--data-dir", str(data), "--domains", "alpha", "--chunk-size", "8", "--loss-precision", "fp32",
            "--device", "cpu", "--document-scores", "--out", str(evidence)])
    measured = json.loads(evidence.read_text())
    assert measured["mean_bpb"] == json.loads(out.read_text())["mean_bpb"]
    assert len(measured["document_scores"]["domains"]["alpha"]) == len(DOCS["alpha"])
    assert "body_scores" not in measured
    U.main(["--checkpoint", str(ck), "--config-section", "smoke", "--attn-res-boundaries", "0,2", "--rope-fp32",
            "--data-dir", str(data), "--domains", "alpha", "--chunk-size", "8", "--loss-precision", "fp32",
            "--device", "cpu", "--body-reference", "self", "--out", str(evidence)])
    trial = json.loads(evidence.read_text())
    assert trial["mean_bpb"] == measured["mean_bpb"]
    assert trial["document_scores"] == measured["document_scores"]
    for detail, reference in zip(trial["body_scores"]["domains"]["alpha"],
                                 measured["document_scores"]["domains"]["alpha"], strict=True):
        assert detail["with_start"] + detail["excluded_nll"] == pytest.approx(reference["nll"])
        assert detail["tokens"] == reference["tokens"] - detail["chunks"]


# ── hm_backfill mapping ──────────────────────────────────────────────────────

def _hm():
    spec = importlib.util.spec_from_file_location(
        "hm_backfill", Path(__file__).parent.parent / "scripts" / "eval" / "hm_backfill.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hm_backfill"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_hm_backfill_uncheatable_mapping():
    hm = _hm()
    res = U.evaluate(uniform_logits, encode, DOCS, _settings(), step=340,
                     tokens=50282496)
    pts = hm.uncheatable_to_points(res)
    assert len(pts) == 1 and pts[0]["step"] == 340
    m = pts[0]["metrics"]
    assert set(m) == {"uncheatable/alpha", "uncheatable/beta", "uncheatable/mean",
                      "tokens_seen"}
    assert m["uncheatable/mean"] == pytest.approx(res["mean_bpb"])
    assert m["tokens_seen"] == 50282496.0
    # step override; missing step refused; merge with other sweeps by step
    assert hm.uncheatable_to_points(res, step=9)[0]["step"] == 9
    res["step"] = None
    with pytest.raises(ValueError):
        hm.uncheatable_to_points(res)
    with pytest.raises(ValueError):
        hm.uncheatable_to_points({"schema": "other"})
    merged = hm.merge_points(hm.uncheatable_to_points(res, step=340),
                             [{"step": 340, "metrics": {"gates/x": 1.0}}])
    assert set(merged[0]["metrics"]) >= {"gates/x", "uncheatable/mean"}


def test_static_shape_padding_leaves_nll_unchanged():
    """Right-padding each chunk to one fixed length (the default static-shape path) scores exactly
    the unpadded NLL on a real causal AttnRes + looped-depth model: later positions cannot reach
    earlier logits."""
    from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
    torch.manual_seed(7)
    cfg = KotodamaModelConfig(hidden_size=64, num_layers=7, num_attention_heads=4, num_kv_heads=2,
                              head_dim=16, intermediate_size=128, vocab_size=199,
                              max_position_embeddings=96, attn_impl="sdpa", attn_res=True,
                              attn_res_boundaries=[0, 2, 5], use_liger=False,
                              loop_start=1, loop_len=2, loop_times=2)
    model = KotodamaModel(cfg).eval()

    @torch.no_grad()
    def logits_fn(ids: torch.Tensor) -> torch.Tensor:
        return model(input_ids=ids)["logits"][0]

    ids = torch.randint(3, 199, (53,)).tolist()          # 53 tokens, chunk 20 → chunks of 21, 21, 14 (+BOS)
    plain = U.doc_nll(logits_fn, ids, 0, chunk_size=20, loss_precision="fp32")
    padded = U.doc_nll(logits_fn, ids, 0, chunk_size=20, loss_precision="fp32", pad_to=21)
    assert padded == pytest.approx(plain, rel=1e-5, abs=1e-5)


def test_document_scores_preserve_totals_and_identify_equal_length_replacements(monkeypatch):
    import hashlib

    from types import SimpleNamespace

    monkeypatch.setattr(U, "time", SimpleNamespace(time=lambda: 100.0))
    settings = _settings(chunk_size=5)
    plain = U.evaluate(uniform_logits, encode, DOCS, settings)
    audited = U.evaluate(uniform_logits, encode, DOCS, settings, document_scores=True)
    assert "document_scores" not in plain
    record = audited.pop("document_scores")
    assert json.dumps(plain) == json.dumps(audited)
    assert record["version"] == 1
    for name, texts in DOCS.items():
        values = record["domains"][name]
        assert len(values) == len(texts)
        assert U.bpb_from_sums([r["nll"] for r in values], [r["bytes"] for r in values]) == plain["domains"][name]["bpb"]
        for t, r in zip(texts, values, strict=True):
            assert t not in json.dumps(record)
            assert r["sha256"] == hashlib.sha256(t.encode()).hexdigest()
            assert r["bytes"] == len(t.encode()) and r["tokens"] == len(encode(t))
    other = {**DOCS, "beta": ["y" * 50, DOCS["beta"][1]]}
    moved = U.evaluate(uniform_logits, encode, other, settings, document_scores=True)
    assert moved["domains"] == plain["domains"]
    assert record["domains"]["beta"][0]["sha256"] != moved["document_scores"]["domains"]["beta"][0]["sha256"]
    assert record["sha256"] != moved["document_scores"]["sha256"]


def test_different_tokenizers_can_cross_a_budget_on_different_documents():
    settings = _settings(chunk_size=6, max_tokens_per_domain=12)
    texts = {"words": ["abcde", "fghij", "klmno", "pqrst"]}
    before = U.evaluate(uniform_logits, encode, texts, settings, document_scores=True)
    after = U.evaluate(uniform_logits, lambda s: encode(s * 2), texts, settings, document_scores=True)
    left = before["document_scores"]["domains"]["words"]
    right = after["document_scores"]["domains"]["words"]
    assert (len(left), len(right)) == (3, 2)
    assert left[0]["sha256"] == right[0]["sha256"]
    assert left[0]["tokens_sha256"] != right[0]["tokens_sha256"]
    assert sum(x["bytes"] for x in left) == before["domains"]["words"]["n_bytes"]
    assert sum(x["bytes"] for x in right) == after["domains"]["words"]["n_bytes"]


@pytest.mark.parametrize("score", [-1., float("inf"), float("nan")])
def test_invalid_document_loss_refused(score):
    values = []
    with pytest.raises(ValueError, match="loss"):
        U.domain_summary(["sample"], [[1, 2]], [score], 0, values)
    assert not values
