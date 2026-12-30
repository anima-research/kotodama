"""A comparison must contain one result per distinct checkpoint, including equal-step siblings."""
from __future__ import annotations

import json
import sys

import pytest

harness = pytest.importorskip("lm_eval")
from kotodama.eval import lm_eval_adapter  # noqa: E402
from scripts.eval import run_lm_eval as run  # noqa: E402
from scripts.eval import merge_lmeval_shards as merge  # noqa: E402


def _run(tmp, monkeypatch, paths, *extra):
    seen = []

    def fake_lm(checkpoint_path, **_):
        seen.append(checkpoint_path)
        return checkpoint_path

    def evaluate(model, **_):
        if "bad" in model:
            raise ValueError("bad fixture")
        if "partial" in model:
            return {"results": {"boolq": {"acc,none": .9}}}
        if "empty" in model:
            return {"results": {}}
        return {"results": {"copa": {"acc,none": .7 if model.startswith("a/") else .3}}}

    monkeypatch.setattr(lm_eval_adapter, "KotodamaEvalLM", fake_lm)
    monkeypatch.setattr(harness, "simple_evaluate", evaluate)
    monkeypatch.setattr(sys, "argv", ["run", "--checkpoint", paths, "--tasks", "copa",
                                     "--output-dir", str(tmp), *extra])
    run.main()
    return seen


def test_same_stem_needs_distinct_labels(tmp_path, monkeypatch):
    paths = "a/step_001.pt,b/step_001.pt"
    with pytest.raises(ValueError, match="labels"):
        _run(tmp_path, monkeypatch, paths)
    assert not list(tmp_path.rglob("results.json"))
    assert len(_run(tmp_path, monkeypatch, paths, "--labels", "left,right")) == 2
    data = json.loads((tmp_path / "comparison.json").read_text())
    for label, value in [("left", .7), ("right", .3)]:
        assert data[label]["copa"]["acc,none"] == value
        assert data[label] == json.loads((tmp_path / label / "results.json").read_text())


@pytest.mark.parametrize("labels", ["both,both", "a,../b", "a,b,c", "a,", "a,.", "a,..", "comparison.json,single"])
def test_unsafe_or_ambiguous_directories_refused(tmp_path, monkeypatch, labels):
    with pytest.raises(ValueError, match="labels"):
        _run(tmp_path, monkeypatch, "a.pt,b.pt", "--labels", labels)
    assert not list(tmp_path.rglob("results.json"))


@pytest.mark.parametrize("broken", ["bad", "empty", "partial"])
def test_failure_keeps_individual_successes_but_cannot_publish_comparison(tmp_path, monkeypatch, broken):
    with pytest.raises(RuntimeError, match=broken):
        _run(tmp_path, monkeypatch, f"a/first.pt,{broken}.pt,b/last.pt")
    assert (tmp_path / "first/results.json").is_file()
    assert (tmp_path / "last/results.json").is_file()
    assert not (tmp_path / broken / "results.json").exists()
    assert not (tmp_path / "comparison.json").exists()


def test_existing_results_are_preserved(tmp_path, monkeypatch):
    file = tmp_path / "step/results.json"
    file.parent.mkdir()
    file.write_text("independent result")
    with pytest.raises(FileExistsError):
        _run(tmp_path, monkeypatch, "x/step.pt")
    assert file.read_text() == "independent result"
    _run(tmp_path, monkeypatch, "x/step.pt", "--overwrite")
    assert json.loads(file.read_text())["copa"]["acc,none"] == .3


def test_shard_merge_requires_complete_nonoverlapping_tasks(tmp_path, monkeypatch):
    dest = tmp_path / "merged.json"

    def write(i, name):
        f = tmp_path / f"shard{i}" / "results.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps({name: {"acc,none": 0.5}}))

    monkeypatch.setattr(sys, "argv", ["merge", "--shard-root", str(tmp_path), "--output", str(dest),
                                     "--expected-tasks", "copa,piqa"])
    write(1, "copa")
    assert merge.main() != 0 and not dest.exists()
    write(2, "copa")
    assert merge.main() != 0 and not dest.exists()
    write(2, "piqa")
    assert merge.main() == 0 and set(json.loads(dest.read_text())) == {"copa", "piqa"}
    dest.unlink()
    write(3, "copa")
    assert merge.main() != 0 and not dest.exists()


def test_failed_rerun_cannot_replace_one_side_of_a_published_pair(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "a/one.pt,b/two.pt")
    original = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    assert len(original) == 3
    with pytest.raises(RuntimeError, match="two"):
        _run(tmp_path, monkeypatch, "b/one.pt,bad/two.pt", "--overwrite")
    assert {p: p.read_bytes() for p in original} == original


def test_publication_refuses_a_nonfinite_metric(tmp_path):
    path = tmp_path / "result.json"
    with pytest.raises(ValueError):
        merge.publish_results(path, {"copa": {"acc,none": float("nan")}})
    assert not list(tmp_path.iterdir())
