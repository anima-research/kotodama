"""The probe reads each sublayer at its own input, including both uses of a looped FFN."""
from __future__ import annotations

import pytest
import torch

from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.monitoring.geometric import GeometricMonitor, MonitorConfig


def _loop(attn_res: bool):
    torch.manual_seed(23)
    options = {"attn_res_boundaries": [0, 1, 3, 5]} if attn_res else {}
    model = KotodamaModel(KotodamaModelConfig(
        hidden_size=64, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=32,
        intermediate_size=128, vocab_size=97, max_position_embeddings=24, attn_impl="sdpa",
        attn_res=attn_res, loop_start=1, loop_len=2, loop_times=2, **options,
    )).eval()
    return model, torch.randint(1, 97, (2, 16))


@pytest.mark.parametrize("attn_res", [False, True])
@pytest.mark.parametrize("sites", [[1], [1, 3], [3]])
def test_loop_activity_is_labeled_by_call_site(attn_res, sites):
    m, tokens = _loop(attn_res)
    down = m.layers[1].ffn.down_proj
    assert down is m.layers[3].ffn.down_proj
    expected = []
    handle = down.register_forward_pre_hook(
        lambda _, args: expected.append(args[0].detach().abs().flatten(0, 1).mean(0)))
    try:
        with torch.no_grad():
            m(tokens)
    finally:
        handle.remove()
    assert len(expected) == 2 and not torch.allclose(expected[0], expected[1])
    mon = GeometricMonitor(m, MonitorConfig(tier1_sample_layers=sites))
    mon._probe_forward(tokens)
    assert set(mon._mlp_mean_abs) == set(sites)
    for i in sites:
        assert torch.equal(mon._mlp_mean_abs[i], expected[(i - 1) // 2])
    assert not down._forward_pre_hooks and not any(layer.ffn_norm._forward_pre_hooks for layer in m.layers)


@pytest.mark.parametrize("attn_res", [False, True])
def test_eoc_uses_the_input_to_the_last_attention_and_keeps_the_final_read_for_rankme(attn_res, monkeypatch):
    m, tokens = _loop(attn_res)
    inputs, last = [], []
    hooks = [m.layers[-1].attn_norm.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach())),
             m.norm.register_forward_pre_hook(lambda _, args: last.append(args[0].detach()))]
    try:
        with torch.no_grad():
            m(tokens)
    finally:
        for h in hooks:
            h.remove()
    assert not torch.allclose(inputs[0], last[0])
    mon = GeometricMonitor(m, MonitorConfig(tier1_sample_layers=[5]))
    hs, _ = mon._probe_forward(tokens)
    assert torch.equal(hs[5], last[0])
    samples = []
    old = mon._power_iterate

    def observe(h, *args):
        samples.append(h.detach().clone())
        return old(h, *args)

    monkeypatch.setattr(mon, "_power_iterate", observe)
    mon._eoc_metrics(hs, torch.device("cpu"), n_iters=2)
    assert torch.equal(samples[0], inputs[0])


def test_full_probe_releases_sublayer_inputs():
    m, tokens = _loop(True)
    mon = GeometricMonitor(m, MonitorConfig(tier1_sample_layers=[1, 5], tier2_twonn_layers=[1]))
    mon.set_probe_batch(tokens)
    metrics = mon.compute_all(0, n_eoc_iters=3)
    assert "eoc/jacobian_sigma/layer_5/attn" in metrics
    assert not mon._attn_inputs and not mon._mlp_inputs
