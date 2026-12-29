"""Compiled AttnRes epsilon policy belongs to the individual model that selects its kernels."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from kotodama import ckpt, presets
from kotodama.eval.model_loader import load_model
from kotodama.model import llama
from kotodama.training import checkpoint as cp
from kotodama.training import train


def model(enabled):
    cfg = llama.KotodamaModelConfig(**presets.shape("smoke"), attn_res=True, attn_res_boundaries=[0, 2],
                                    attn_impl="sdpa", attnres_eps_fp64_compat=enabled)
    return llama.KotodamaModel(cfg)


def test_training_carries_both_explicit_policies_without_changing_the_process(monkeypatch):
    monkeypatch.delenv("KOTODAMA_ATTNRES_EPS_FP64_COMPAT", raising=False)
    for extra, expected in (([], True), (["--no_attnres_eps_fp64_compat"], False)):
        monkeypatch.setattr(sys, "argv", ["train.py", "--config", "configs/tsumugi-1b.yaml", *extra])
        cfg = train.build_model_config(train.parse_args())
        assert cp.model_record(cfg)["attnres_eps_fp64_compat"] is expected


@pytest.mark.parametrize("enabled", [False, True])
def test_model_record_keeps_both_policies_through_the_readers(tmp_path, enabled):
    m = model(enabled)
    path = cp.save_weights_only(tmp_path, 3, m, 256)
    stripped = ckpt.strip(path, tmp_path / "stripped.pt")
    bundle = tmp_path / "published"
    ckpt.main(["export", str(stripped), str(bundle), "--model_size", "smoke"])
    for source in (path, stripped, bundle):
        assert ckpt.load(source)["model_record"]["attnres_eps_fp64_compat"] is enabled
        loaded = load_model(source, config_section="smoke", device="cpu")
        assert loaded.config.attnres_eps_fp64_compat is enabled
        assert all(norm.eps_fp64_compat is enabled for _, norm in loaded._attn_res_query_norm_pairs())
        with pytest.raises(ValueError, match="attnres_eps_fp64_compat"):
            load_model(source, config_section="smoke", device="cpu", overrides={"attnres_eps_fp64_compat": not enabled})


@pytest.mark.parametrize("enabled", [False, True])
def test_full_resume_checks_only_recorded_compatibility(enabled):
    m = model(enabled)
    saved = {"model_record": cp.model_record(model(not enabled).config)}
    with pytest.raises(ValueError, match="attnres_eps_fp64_compat"):
        cp._check_resume_record(m, saved)
    # Old numerical records do not state the epsilon mode.
    cp._check_resume_record(m, {"model_record": {"rope_fp32": False, "rope_table_exact": False}})


def test_interleaved_models_pass_their_own_flags_to_each_op(monkeypatch):
    pytest.importorskip("triton")
    from kotodama.model.flash_attn_res.ops import phase_1, phase_2

    if not llama._TRITON_ATTN_RES_AVAILABLE:
        pytest.skip("AttnRes Triton wrappers unavailable")
    a, b, legacy = model(True), model(False), model(None)
    observed = []
    empty = torch.zeros(1)

    def observe(*args):
        observed.append(args[-1])
        return empty, empty, empty, empty

    monkeypatch.setattr(phase_1, "_phase_1_batched_attention_forward_with_aux_triton_op", observe)
    monkeypatch.setattr(phase_2, "_phase_2_online_softmax_merge_forward_with_aux_triton_op",
                        lambda *args: observe(*args)[:3])
    stack = SimpleNamespace(is_cuda=True, shape=(2, 1, 1, 256))
    for ambient in (False, True):
        monkeypatch.setattr(phase_1, "EPS_FP64_COMPAT", ambient)
        monkeypatch.setattr(phase_2, "EPS_FP64_COMPAT", ambient)
        for m, expected in ((a, True), (b, False), (legacy, ambient), (a, True)):
            observed.clear()
            q, norm = m.final_res_query, m.final_res_norm
            m._route_p12(stack, 2, empty, q, norm)
            m._route_static(stack, q, norm, empty, num_active=2)
            with patch.object(phase_1._Phase1RouteChained, "apply", return_value=(empty, empty, empty)) as chained:
                m._route_p12(stack, 2, empty, q, norm, link=empty)
                assert chained.call_args.args[-1] is expected
            assert observed == [expected] * 4
            assert cp.model_record(m.config)["attnres_eps_fp64_compat"] is expected


def test_explicit_off_beats_environment_and_tsumugi_defaults(monkeypatch):
    monkeypatch.setenv("KOTODAMA_ATTNRES_EPS_FP64_COMPAT", "1")
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", "configs/tsumugi-1b.yaml",
                                     "--no_attnres_eps_fp64_compat"])
    assert train.build_model_config(train.parse_args()).attnres_eps_fp64_compat is False


def test_posttrain_inherits_route_and_checks_overrides(tmp_path, monkeypatch):
    from kotodama.posttrain import common

    monkeypatch.setitem(presets.DEFAULT_BOUNDARIES, "smoke", (0, 1, 2, 3))
    path = cp.save_weights_only(tmp_path, 3, model(True), 256)
    args = SimpleNamespace(checkpoint=str(path), attn_res_boundaries=None, no_attn_res=False, rope_fp32=False,
                           attn_impl="sdpa", model_size="smoke", device="cpu", use_liger=False,
                           activation_checkpointing=False, attnres_eps_fp64_compat=None)
    policy = common.load_policy(args)
    assert policy.config.attnres_eps_fp64_compat is True and policy.config.attn_res_boundaries == [0, 2]
    args.attnres_eps_fp64_compat = False
    with pytest.raises(ValueError, match="attnres_eps_fp64_compat"):
        common.load_policy(args)
