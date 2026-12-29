"""Mixed FFN precision identifies unique modules. The monitor follows each call to a watched module."""

from __future__ import annotations

import argparse
import sys

import pytest
import torch
from torch import nn

from kotodama.model import mxfp8
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.monitoring.geometric import GeometricMonitor, MonitorConfig
from kotodama.training import train


def _config(**kw):
    return argparse.Namespace(fp8=True, fp8_recipe="mxfp8", geo_monitor=True, **kw)


def _loop(attn_res=True):
    torch.manual_seed(39)
    return KotodamaModel(KotodamaModelConfig(
        hidden_size=64, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=32,
        intermediate_size=128, vocab_size=97, max_position_embeddings=32, attn_impl="sdpa", attn_res=attn_res,
        attn_res_boundaries=[0, 1, 3, 5] if attn_res else None, loop_start=1, loop_len=2, loop_times=2,
    ))


def test_unique_ffn_exclusions_cover_both_calls_and_leave_attention_swapped(monkeypatch):
    # The conversion uses ordinary Parameters. The hardware math of the swapped linear is not invoked here.
    monkeypatch.setattr(mxfp8, "MXFP8_AVAILABLE", True)
    m = _loop()
    before = dict(m.named_parameters())
    kept, watch = train.ffn_policy(_config(mxfp8_bf16_ffns="1,3", geo_watch_ffns="2-3"), m)
    assert kept == (1, 3, 5)
    assert watch == (1, 2, 3, 4, 5)
    count = mxfp8.convert_to_mxfp8_training(m, keep_bf16=[m.layers[i].ffn for i in kept])
    assert count == 4 * 7 - 2 * 3
    assert m.layers[1].ffn is m.layers[3].ffn
    assert m.layers[2].ffn is m.layers[4].ffn
    for i, layer in enumerate(m.layers):
        assert type(layer.attn.q_proj) is mxfp8.MXFP8Linear
        kind = nn.Linear if i in kept else mxfp8.MXFP8Linear
        for name in ("gate_proj", "up_proj", "down_proj"):
            assert type(getattr(layer.ffn, name)) is kind
    after = dict(m.named_parameters())
    assert list(before) == list(after) and all(after[k] is p for k, p in before.items())


def test_parse_and_validate_ffns(monkeypatch):
    m = _loop()
    assert train.ffn_policy(_config(), m) == ((), ())
    assert train.ffn_policy(_config(mxfp8_bf16_ffns=0), m) == ((0,), (0,))
    monkeypatch.setattr(sys, "argv", ["train", "--fp8", "--fp8_recipe", "mxfp8",
                                     "--mxfp8_bf16_ffns", "2", "--geo_monitor", "--geo_watch_ffns", "0"])
    assert train.ffn_policy(train.parse_args(), m) == ((2, 4), (0, 2, 4))
    with pytest.raises(ValueError, match="unique FFN"):
        train.ffn_policy(_config(mxfp8_bf16_ffns="4"), m)
    with pytest.raises(ValueError, match="mxfp8"):
        train.ffn_policy(argparse.Namespace(fp8=False, mxfp8_bf16_ffns="1"), m)
    with pytest.raises(ValueError, match="geo_monitor"):
        train.ffn_policy(argparse.Namespace(geo_monitor=False, geo_watch_ffns="2"), m)
    with pytest.raises(ValueError, match="mxfp8_bf16_ffns"):
        train.ffn_policy(_config(mxfp8_bf16_ffns=","), m)


@pytest.mark.parametrize("attn_res", [False, True])
def test_watching_ffns_adds_each_site_without_changing_the_baseline_sample(attn_res):
    m = _loop(attn_res).eval()
    ids = torch.randint(1, 97, (2, 16))
    opts = dict(tier1_sample_layers=[0, 1, 5], tier2_twonn_layers=[0])
    reference = GeometricMonitor(m, MonitorConfig(**opts))
    observed = GeometricMonitor(m, MonitorConfig(**opts, watch_ffn_sites=(1, 3)))
    def measure(mon):
        h, a = mon._probe_forward(ids)
        assert set(a) == {0, 1, 5}
        return mon._eoc_metrics(h, torch.device("cpu"), n_iters=3)
    old, new = measure(reference), measure(observed)
    for k, v in old.items():
        assert new[k] == pytest.approx(v)
    for i in (1, 3):
        expected = observed._power_iterate(observed._mlp_inputs[i],
            lambda h: h + m.layers[i].ffn(m.layers[i].ffn_norm(h)), torch.device("cpu"), 3)
        assert new[f"eoc/jacobian_sigma/layer_{i}/mlp"] == pytest.approx(expected.sigma)
        assert new[f"eoc/jacobian_gain/layer_{i}/mlp"] == pytest.approx(expected.gain)
        assert new[f"eoc/jacobian_drift/layer_{i}/mlp"] == pytest.approx(expected.drift)
    assert not torch.equal(observed._mlp_inputs[1], observed._mlp_inputs[3])
    assert "eoc/jacobian_sigma/layer_3/attn" not in new
    assert not any(lyr.ffn_norm._forward_pre_hooks for lyr in m.layers)
