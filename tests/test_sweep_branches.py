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
