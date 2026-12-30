"""The strands trainer's setup (kotodama.training.strands_train), without a process group or a GPU: the flags, the
sources spec and its routes, the model-config overrides, the per-step kind draw, partner replacement, the save
schedule, config resolution and the code version."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from kotodama.model.llama import KotodamaModelConfig
from kotodama.training import strands_train as stt

BASE = ["--init", "scratch", "--sources", "spec.json", "--out", "out", "--total_steps", "100"]


def _spec() -> list[dict]:
    return [{"name": "prose", "dir": "d/prose", "kind": "own", "weight": 3.0},
            {"name": "team", "kind": "team", "weight": 1.0},
            {"name": "diet", "dir": "d/diet", "kind": "diet", "weight": 1.0, "start_pct": 0.5},
            {"name": "aware", "dir": "d/aware", "kind": "aware", "weight": 1.0}]


def test_parse_defaults_and_no_tree_flag() -> None:
    a = stt.parse(BASE)
    assert (a.k, a.links, a.strand_len, a.episodes, a.plain_mb, a.config) == (
        4, "8,12,16,20,24,28", 2048, 16, 32, "configs/strand-250m.yaml")
    assert (a.link_lr, a.alpha_lr, a.delta_lr, a.delta_wd, a.floor, a.floor_pct) == (3e-4, 3e-3, 0.004, -1.0, 0.05, 0.25)
    assert (a.pass_mix, a.plain_seed, a.seed, a.decay_pct, a.routed_start_pct) == ("0.31,0.69", 4317, 1, 0.2, 0.1)
    with pytest.raises(SystemExit):
        stt.parse(BASE + ["--kotodama", "/some/tree"])
    assert stt.parse(BASE + ["--strand_embed_scope", "all"]).strand_embed_scope == "all"
    with pytest.raises(SystemExit):
        stt.parse(BASE + ["--strand_embed_scope", "branch"])      # the model has one scope


def test_validate_sources_defaults_and_routes() -> None:
    spec, routes = stt.validate_sources(_spec(), link_off=False, team=True, linear=False, delta_rank=8)
    assert [s["route"] for s in spec] == ["all", "all", "deltas", "links"]
    assert [s["start_pct"] for s in spec] == [0.0, 0.0, 0.5, 0.0]
    assert routes == {"own": "all", "team": "all", "diet": "deltas", "aware": "links"}
    spec, routes = stt.validate_sources(_spec(), link_off=True, team=True, linear=False, delta_rank=8)
    assert "aware" not in routes and len(spec) == 3
    s = _spec()
    s[0]["route"] = "links+embed"
    _, routes = stt.validate_sources(s, link_off=False, team=True, linear=False, delta_rank=8)
    assert routes["own"] == "links+embed"


@pytest.mark.parametrize("mutate, kw, match", [
    (lambda s: s[0].update(kind="nope"), {}, "unknown kind"),
    (lambda s: None, {"team": False}, "needs --team"),
    (lambda s: None, {"delta_rank": 0}, "needs --delta_rank"),
    (lambda s: s[0].update(route="links+brain"), {}, "route"),
    (lambda s: s.append({"name": "p2", "dir": "x", "kind": "own", "weight": 1, "route": "all-deltas"}), {},
     "share one route"),
])
def test_validate_sources_refusals(mutate, kw, match) -> None:
    s = _spec()
    mutate(s)
    args = dict(link_off=False, team=True, linear=False, delta_rank=8) | kw
    with pytest.raises(ValueError, match=match):
        stt.validate_sources(s, **args)


def test_validate_sources_linear_needs_no_team_or_deltas() -> None:
    stt.validate_sources(_spec(), link_off=False, team=False, linear=True, delta_rank=0)


def test_strand_config_overrides() -> None:
    a = stt.parse(BASE + ["--k", "3", "--links", "1,3", "--team", "--delta_rank", "16", "--link_partners", "all",
                          "--band_start", "2", "--merge_layer", "4"])
    assert stt.strand_config_overrides(a) == {
        "strand_k": 3, "strand_link_layers": [1, 3], "strand_team": True, "strand_link_partners": "all",
        "strand_band_start": 2, "strand_merge_layer": 4, "strand_band_embed_scale": "abs",
        "strand_delta_rank": 16, "strand_delta_targets": "o,gate,up,down"}
    assert stt.strand_config_overrides(stt.parse(BASE + ["--linear"])) == {}
    with pytest.raises(ValueError, match="extra_delta_rank"):
        stt.strand_config_overrides(stt.parse(BASE + ["--delta_rank", "8", "--extra_delta_rank", "4"]))


def test_apply_config_overrides_refuses_unknown_fields() -> None:
    cfg = KotodamaModelConfig(hidden_size=64, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=32,
                              intermediate_size=128, vocab_size=97, max_position_embeddings=64, attn_impl="sdpa",
                              use_liger=False, attn_res=True, attn_res_boundaries=[0, 2, 4])
    out = stt.apply_config_overrides(cfg, {"strand_k": 2, "strand_link_layers": [1, 3]})
    assert out.strand_k == 2 and cfg.strand_k == 0
    with pytest.raises(ValueError, match="strand_no_such_field"):
        stt.apply_config_overrides(cfg, {"strand_no_such_field": 1})


def test_trunk_config_from_repo_root_restores_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)                      # the default config is relative and absent here
    path = stt.resolve_config("configs/strand-250m.yaml")
    assert path == stt.repo_root() / "configs" / "strand-250m.yaml"
    argv = list(sys.argv)
    targs = stt.trunk_args(path)
    assert sys.argv == argv and targs.model_size == "strand-250m"
    a = stt.parse(BASE + ["--delta_rank", "8", "--team"])
    cfg = stt.apply_config_overrides(stt.ktrain.build_model_config(targs), stt.strand_config_overrides(a))
    assert (cfg.strand_k, cfg.strand_link_layers, cfg.strand_delta_rank, cfg.strand_team) == (
        4, [8, 12, 16, 20, 24, 28], 8, True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "strand-250m.yaml").write_text("model_size: strand-250m\n")
    assert stt.resolve_config("configs/strand-250m.yaml") == Path("configs/strand-250m.yaml")
    with pytest.raises(FileNotFoundError):
        stt.resolve_config("configs/no-such-config.yaml")
    with pytest.raises(FileNotFoundError):
        stt.resolve_config(str(tmp_path / "absent.yaml"))


def test_code_version(tmp_path: Path) -> None:
    v = stt.code_version()
    assert v == "unknown" or (len(v) == 40 and all(c in "0123456789abcdef" for c in v))
    assert stt.code_version(tmp_path) == "unknown"


def test_pass_mix_hear_and_merge_present() -> None:
    assert stt.parse_pass_mix("0.31,0.69", required=True) == [0.31, 0.69]
    assert stt.parse_pass_mix("0.5,0.6", required=False) == [0.5, 0.6]
    with pytest.raises(ValueError, match="summing to 1"):
        stt.parse_pass_mix("0.5,0.6", required=True)
    h = stt.hear_mask("0:1,0:2,3:0", 4)
    assert h.shape == (4, 4) and h.sum() == 3 and h[0, 1] == h[0, 2] == h[3, 0] == 1
    with pytest.raises(ValueError):
        stt.hear_mask("0:4", 4)
    assert stt.parse_merge_present("3,1", 4, True) == [1, 3]
    for spec, has in (("1,1", True), ("5", True), ("1", False)):
        with pytest.raises(ValueError, match="merge_present"):
            stt.parse_merge_present(spec, 4, has)


def test_save_steps() -> None:
    assert stt.save_steps(100, 0.1) == {10, 20, 30, 40, 50, 60, 70, 80, 90}
    assert stt.save_steps(7, 0.5) == {4}


def _by_kind(spec: list[dict]) -> dict[str, list[dict]]:
    spec, _ = stt.validate_sources(spec, link_off=False, team=True, linear=False, delta_rank=8)
    return {k: [s for s in spec if s["kind"] == k] for k in stt.KINDS}


def test_draw_kind_gates_routed_kinds_and_start_pct() -> None:
    bk = _by_kind(_spec())
    kw = dict(total_steps=100, routed_from=10, linear=False, seed=1)
    early = {stt.draw_kind(bk, s, **kw) for s in range(10)}
    assert early <= {"own", "team"}
    mid = {stt.draw_kind(bk, s, **kw) for s in range(10, 50)}
    assert "aware" in mid and "diet" not in mid             # diet starts at start_pct 0.5
    late = {stt.draw_kind(bk, s, **kw) for s in range(50, 100)}
    assert "diet" in late
    assert [stt.draw_kind(bk, s, **kw) for s in range(100)] == [stt.draw_kind(bk, s, **kw) for s in range(100)]
    assert stt.kind_weight(bk, "diet", 49, 100) == 0 and stt.kind_weight(bk, "diet", 50, 100) == 1.0
    lin = {stt.draw_kind(bk, s, **(kw | {"linear": True, "routed_from": 100})) for s in range(40)}
    assert lin & {"aware"}                                  # the linear control has no warm-up gate
    routed_only = _by_kind([{"name": "a", "dir": "x", "kind": "aware", "weight": 1.0}])
    assert stt.draw_kind(routed_only, 0, **kw) == "aware"   # every source routed: no warm-up phase


def test_episodes_per_step() -> None:
    assert stt.episodes_per_step("own", 16, 16, 4, False) == 16
    assert stt.episodes_per_step("aware", 16, 16, 4, False) == 256
    assert stt.episodes_per_step("diet", 16, 16, 4, False) == 16
    assert stt.episodes_per_step("diet", 16, 16, 4, True) == 64


def test_take_episodes_and_replace_partners() -> None:
    srcs = [{"name": "a", "weight": 1.0}, {"name": "b", "weight": 0.0}]
    iters = {"a": iter(range(100)), "b": iter(range(1000, 1100))}
    assert stt.take_episodes(srcs, iters, 5, np.random.default_rng(0)) == [0, 1, 2, 3, 4]
    eps = [[(e, j) for j in range(4)] for e in range(6)]
    same, n = stt.replace_partners(eps, 0.0, 4, np.random.default_rng(0))
    assert same is eps and n == 0
    out1, n1 = stt.replace_partners(eps, 1.0, 4, np.random.default_rng(3))
    out2, n2 = stt.replace_partners(eps, 1.0, 4, np.random.default_rng(3))
    assert out1 == out2 and n1 == n2 == 6
    for e, ep in enumerate(out1):
        assert ep[0] == (e, 0)                              # strand 0 is never replaced
        moved = [j for j in range(4) if ep[j][0] != e]
        assert len(moved) == 1 and ep[moved[0]][1] == moved[0]   # one partner, from the same strand of another episode
    assert eps[0] == [(0, j) for j in range(4)]             # the input is left as it was


def test_route_tables_cover_every_kind() -> None:
    assert set(stt.DEFAULT_ROUTE) == set(stt.KINDS) and set(stt.ROUTED) < set(stt.KINDS)
    assert all(r == "all" or set(r.split("+")) <= set(stt.ROUTE_PARTS) for r in stt.DEFAULT_ROUTE.values())


def test_launcher_runs_the_module() -> None:
    sh = (stt.repo_root() / "tools" / "run_strands_train.sh").read_text()
    assert "-m kotodama.training.strands_train" in sh and "_env.sh" in sh and "DONE" in sh
    assert os.access(stt.repo_root() / "tools" / "run_strands_train.sh", os.X_OK)


def test_hear_mask_is_float() -> None:
    assert stt.hear_mask("1:0", 2).dtype == torch.float32


@pytest.mark.parametrize("place", ["config", "model_record"])
def test_episode_training_checks_both_input_and_saved_vocabulary(place):
    from kotodama import presets

    stt.check_episode_tokenizer({}, {})
    stt.check_episode_tokenizer({"tokenizer": presets.TOKENIZER_NAME}, {"config": {"tokenizer": None}})
    custom = {"tokenizer": "example/other", "vocab_size": 49152}
    with pytest.raises(ValueError, match="episode.*tokenizer"):
        stt.check_episode_tokenizer(custom)
    with pytest.raises(ValueError, match="episode.*tokenizer"):
        stt.check_episode_tokenizer({}, {place: custom})
