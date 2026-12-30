"""scripts/eval/sweep_branches.py: each branch's own geometry reaches both evals, finished results are skipped, and the
staging cleanup refuses anything outside its directory."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.eval import sweep_branches as sw


def test_geometry_flags_state_each_branch_s_own_geometry():
    lm, unch = sw.geometry_flags({"attn_res": True, "attn_res_boundaries": [0, 1, 7, 9], "rope_fp32": True})
    assert lm == ["--attn-res-boundaries", "0,1,7,9", "--rope-fp32"]
    assert unch == ["--attn-res-boundaries", "0,1,7,9", "--rope-fp32"]
    lm, unch = sw.geometry_flags({"attn_res": False, "attn_res_boundaries": [0, 1, 7, 9]})
    assert lm == ["--no-attn-res"]
    assert unch == ["--attn-res-boundaries", "none"]


def test_commands_skip_finished_results(tmp_path: Path):
    cfg = {"model_size": "1b-deep", "attn_res": True, "attn_res_boundaries": [0, 2, 6]}
    unch = tmp_path / "unch200"
    unch.mkdir()
    kw = dict(batch_size=16, max_docs=200, skip_lmeval=False, skip_unch=False)
    cmds = sw.commands(tmp_path / "b1", "b1", cfg, tmp_path, unch, **kw)
    assert [c[2] for c in cmds] == ["scripts.eval.run_lm_eval", "kotodama.eval.uncheatable"]
    assert cmds[0][cmds[0].index("--config-section") + 1] == "1b-deep"
    assert cmds[1][-2:] == ["--max-docs-per-domain", "200"]
    (tmp_path / "lm_eval" / "b1").mkdir(parents=True)
    (unch / "b1.json").write_text("{}")
    todo = sw.commands(tmp_path / "b1", "b1", cfg, tmp_path, unch, **kw)
    assert len(todo) == 1 and todo[0][2] == "scripts.eval.run_lm_eval"
    (tmp_path / "lm_eval" / "b1" / "results.json").write_text('{"copa":{"acc,none":1.0}}')
    assert sw.commands(tmp_path / "b1", "b1", cfg, tmp_path, unch, **kw) == []


def test_remove_deletes_one_staged_branch_and_refuses_anything_else(tmp_path: Path):
    stage = tmp_path / "stage"
    d = stage / "b1"
    (d / ".cache" / "huggingface").mkdir(parents=True)
    for f in sw.FILES:
        (d / f).write_text("x")
    (d / ".cache" / "huggingface" / "meta").write_text("x")
    sw.remove(d, stage)
    assert not d.exists() and stage.exists()
    other = tmp_path / "elsewhere" / "b2"
    other.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="refusing"):
        sw.remove(other, stage)
    assert other.exists()


def test_a_shard_outside_the_range_is_refused():
    with pytest.raises(SystemExit):
        sw.main(["--repo", "org/repo", "--branches", "a,b", "--out", "/tmp/x", "--shard", "2", "--n-shards", "2"])


def test_branch_label_keeps_the_whole_name(tmp_path: Path):
    cfg = {"model_size": "1b-deep"}
    cmds = sw.commands(tmp_path / "repeat.2", "repeat.2", cfg, tmp_path, tmp_path / "unch",
                       batch_size=16, max_docs=None, skip_lmeval=False, skip_unch=True)
    assert cmds[0][cmds[0].index("--labels") + 1] == "repeat.2"


@pytest.mark.parametrize("bundled", [False, True])
def test_sweep_stages_the_published_tokenizer_only_when_required(tmp_path, monkeypatch, bundled):
    import json

    import huggingface_hub

    from kotodama import ckpt

    called = []

    def download(repo, filename, revision, local_dir):
        assert repo == "org/model" and revision == "b1"
        called.append(filename)
        if filename == "config.json":
            content = json.dumps({"tokenizer": ckpt.TOKENIZER_FILE if bundled else None})
        else:
            content = "file"
        (Path(local_dir) / filename).write_text(content)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    path = sw.fetch("org/model", "b1", tmp_path)
    expected = {f for f in ckpt.HF_FILES if bundled or f != ckpt.TOKENIZER_FILE}
    assert set(called) == expected and len(called) == len(expected)
    assert {p.name for p in path.iterdir()} == expected
    sw.remove(path, tmp_path)
    assert not path.exists()


def test_unrelated_tokenizer_survives_stage_cleanup(tmp_path):
    from kotodama import ckpt

    d = tmp_path / "branch"
    d.mkdir()
    (d / "config.json").write_text("{}")
    path = d / ckpt.TOKENIZER_FILE
    path.write_text("unrelated")
    with pytest.raises(RuntimeError, match="unrelated"):
        sw.remove(d, tmp_path)
    assert path.read_text() == "unrelated"
    assert (d / "config.json").exists()
