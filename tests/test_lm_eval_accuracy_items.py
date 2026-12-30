"""Per-document accuracy records can only be paired across identical ordered requests."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

lm_eval = pytest.importorskip("lm_eval")
from scripts.eval import run_lm_eval, run_lm_eval_hf  # noqa: E402
from kotodama.eval import lm_eval_adapter  # noqa: E402


class Tokenizer:
    eos_token = "EOS"
    eos_token_id = 0
    pad_token = "EOS"
    pad_token_id = 0

    def encode(self, text, **_):
        return [ord(c) % 63 + 1 for c in text]


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(64))

    def forward(self, ids):
        scores = torch.nn.functional.one_hot((ids + 1) % 64, 64).float()
        return {"logits": scores + self.bias}


def _text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _result(lm, *, reverse=False):
    examples = []
    data = [("synthetic-long-context", [" A", " B"]), ("P", [" xx", " z"])]
    for i, (context, choices) in enumerate(data):
        args = [(context, c) for c in (choices[::-1] if reverse else choices)]
        lm._loglikelihood_tokens([(pair, lm.tok_encode(pair[0]), lm.tok_encode(pair[1])) for pair in args])
        examples.append(dict(doc_id=i, doc_hash=_text_hash(str(i)), target_hash=_text_hash("0"),
                             filter="none", arguments=args, doc={"secret": "Never store this"},
                             acc=i, acc_norm=1 - i))
    return {"results": {"copa": {"acc,none": .5, "acc_norm,none": .5}},
            "samples": {"copa": examples}, "n-shot": {"copa": 0}, "versions": {"copa": "1.0"},
            "n-samples": {"copa": {"effective": 2, "original": 2}}}


def _runner():
    from scripts.eval.lm_eval_results import AccuracyItems

    lm = run_lm_eval_hf.make_hf_eval_lm(Network(), Tokenizer(), "cpu", 4, 8, 2048, "tiny")
    recorder = AccuracyItems()
    lm.model.config = SimpleNamespace(rope_fp32=True)
    recorder.attach(lm)
    return lm, recorder


def test_cli_is_opt_in(monkeypatch):
    for module, argv in [(run_lm_eval, ["--checkpoint", "file"]), (run_lm_eval_hf, ["--model", "tiny", "--output-dir", "target"])]:
        monkeypatch.setattr(sys, "argv", ["run", *argv])
        assert not module.parse_args().accuracy_items
        monkeypatch.setattr(sys, "argv", ["run", *argv, "--accuracy-items"])
        assert module.parse_args().accuracy_items


def test_only_ids_hashes_counts_and_binary_scores_are_persisted():
    server, recorder = _runner()
    report = recorder.build(_result(server), "test", "a"*64, 8)
    raw = json.dumps(report)
    assert "synthetic-long-context" not in raw and "Never store" not in raw
    task = report["tasks"]["copa"]
    assert task["n"] == 2 and task["shots"] == 0
    assert [r["acc_norm"] for r in task["items"]] == [1, 0]
    assert task["items"][0]["trimmed"] == 2
    assert task["items"][1]["trimmed"] == 0
    server, other = _runner()
    reversed_task = other.build(_result(server, reverse=True), "test", "a"*64, 8)["tasks"]["copa"]
    assert task["items"][0]["id"] != reversed_task["items"][0]["id"]


@pytest.mark.parametrize("fault", ["absent", "duplicate", "nonbinary", "mismatch", "missing-key", "coverage",
                                   "filter", "bad-target", "unscored", "empty", "unknown"])
def test_incomplete_or_inconsistent_records_fail(fault):
    lm, recorder = _runner()
    result = _result(lm)
    rows = result["samples"]["copa"]
    if fault == "absent":
        result.pop("samples")
    if fault == "duplicate":
        rows[0]["doc_id"] = 1
    if fault == "nonbinary":
        rows[1]["acc_norm"] = .1
    if fault == "mismatch":
        rows[1]["acc_norm"] = 1
    if fault == "missing-key":
        rows[1].pop("acc")
    if fault == "coverage":
        result["n-samples"]["copa"]["effective"] = 4
    if fault == "filter":
        rows[1]["filter"] = "another"
    if fault == "bad-target":
        rows[1]["target_hash"] = ""
    if fault == "unscored":
        rows[0]["arguments"] = [("other", " text")]
    if fault == "empty":
        result["samples"]["copa"] = []
    if fault == "unknown":
        result["results"]["copa"] = {"f1,none": .5}
    with pytest.raises(ValueError):
        recorder.build(result, "test", "b"*64, 8)


def test_modified_tokens_are_not_a_repeat():
    _, recorder = _runner()
    recorder.observe(("Q", " A"), [2], [3], 0)
    with pytest.raises(ValueError, match="token"):
        recorder.observe(("Q", " A"), [2], [4], 0)


def test_both_launchers_keep_summary_and_bind_same_questions(tmp_path: Path, monkeypatch):
    from scripts.eval.lm_eval_results import ITEM_FILE, stable_hash

    net = Network()

    def load(*_, **__):
        return net, Tokenizer(), dict(local=True, commit=None, tokenizer_revision="main",
            weight_fingerprint=run_lm_eval_hf.weight_fingerprint(net), n_params=64, context=8)

    def evaluate(*, model, log_samples, **_):
        assert log_samples
        return deepcopy(_result(model))

    monkeypatch.setattr(lm_eval, "simple_evaluate", evaluate)
    monkeypatch.setattr(lm_eval_adapter, "load_model", lambda **_: net)
    monkeypatch.setattr(lm_eval_adapter.presets, "load_tokenizer", lambda _: Tokenizer())
    monkeypatch.setattr(run_lm_eval_hf, "load_hf_model", load)
    net.config = SimpleNamespace(tokenizer=None, tokenizer_sha256=None, max_position_embeddings=8)
    common = ["--device", "cpu", "--tasks", "copa", "--accuracy-items"]
    reference = None
    for module, subdir, args in [(run_lm_eval, "a", ["--checkpoint", "a.pt"]),
                                  (run_lm_eval_hf, "external", ["--model", "local"])]:
        dest = tmp_path / subdir
        root = tmp_path if module is run_lm_eval else dest
        monkeypatch.setattr(sys, "argv", ["run", *common, *args, "--output-dir", str(root)])
        module.main()
        summary = json.loads((dest / "results.json").read_text())
        data = json.loads((dest / ITEM_FILE).read_text())
        assert set(summary) == {"copa"}
        assert data["summary_sha256"] == stable_hash(summary)
        assert data["record_sha256"] == stable_hash({k:v for k,v in data.items() if k!="record_sha256"})
        if reference is None:
            reference = data
        else:
            assert reference == data


def test_tasks_without_accuracy_are_explicit():
    lm, records = _runner()
    res = _result(lm)
    res["results"]["ppl"] = {"word_perplexity,none": 3.2}
    report = records.build(res, "test", "a" * 64, 8)
    assert list(report["tasks"]) == ["copa"] and report["skipped"] == ["ppl"]


@pytest.mark.parametrize("fault", ["none", "omitted", "wrong-model", "other-window", "other-scorer", "other-rope", "edited"])
def test_merge_all_item_records_or_refuse(tmp_path, monkeypatch, fault):
    from scripts.eval import merge_lmeval_shards as merge
    from scripts.eval.lm_eval_results import ITEM_FILE, load_accuracy, publish_results

    dest = tmp_path / "results.json"
    for i, task in enumerate(("copa", "boolq")):
        folder = tmp_path / f"shard{i}" / "run"
        lm, record = _runner()
        if i and fault == "other-rope":
            lm.model.config.rope_fp32 = False
            record.attach(lm)
        source = _result(lm)
        totals = {k: {task: v["copa"]} for k, v in source.items()}
        publish_results(folder / "results.json", totals["results"])
        fp = ("b" if i and fault == "wrong-model" else "a") * 64
        scores = record.build(totals, "other" if i and fault == "other-scorer" else "test",
                              fp, 12 if i and fault == "other-window" else 8)
        if i and fault == "edited":
            scores["tasks"][task]["items"][1]["id"] = "edited"
        if not (i and fault == "omitted"):
            record.write(folder, scores)
    monkeypatch.setattr(sys, "argv", ["merge", "--shard-root", str(tmp_path), "--output", str(dest)])
    if fault == "none":
        assert merge.main() == 0
        summary = json.loads(dest.read_text())
        evidence = load_accuracy(tmp_path / ITEM_FILE, summary)
        assert set(evidence["tasks"]) == set(summary) == {"copa", "boolq"}
        with pytest.raises(ValueError):
            load_accuracy(tmp_path / ITEM_FILE, {**summary, "boolq": {"acc,none": 0}})
    else:
        assert merge.main() != 0
        assert not (tmp_path / ITEM_FILE).exists() and not dest.exists()
