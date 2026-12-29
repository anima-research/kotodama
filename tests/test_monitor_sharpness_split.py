"""Directional curvature in the two parts of one normalized gradient."""

from __future__ import annotations

import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.monitoring.geometric import GeometricMonitor, MonitorConfig
from kotodama.training import train
from rank_spawn import spawn_ranks  # noqa: E402


class _Quadratic(nn.Module):
    """L(x, y) = 2x² + 3xy + 5y² with a supplied training gradient (3, ±4)."""

    def __init__(self, sign: int = 1):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].q_proj = nn.Linear(1, 1, bias=False)
        self.embed_tokens = nn.Embedding(2, 1)
        self.final_res_query = nn.Parameter(torch.zeros(1))
        self.layers[0].q_proj.weight.data.zero_()
        self.layers[0].q_proj.weight.grad = torch.tensor([[3.]])
        self.final_res_query.grad = torch.tensor([4. * sign])
        self.calls = 0
        self.fail_on = None

    def forward(self, batch, labels):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("injected probe failure")
        x = self.layers[0].q_proj.weight.squeeze()
        y = self.final_res_query.squeeze()
        return {"loss": 2 * x.square() + 3 * x * y + 5 * y.square()}


def _measure(model, split, ids=None):
    mon = GeometricMonitor(model, MonitorConfig(sharpness_split=split))
    mon.set_probe_batch(torch.ones(2, 4, dtype=torch.long) if ids is None else ids)
    return mon.compute_sharpness(1)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("split", ["projections", "final_query"])
def test_same_normalization_and_signed_interaction(sign, split):
    model = _Quadratic(sign)
    out = _measure(model, split)
    assert model.calls == 7
    assert out["eos/grad_norm"] == 5.
    assert out["eos/final_query_grad_frac"] == pytest.approx(.64)
    matrix, query, interaction = 4 * .6**2, 10 * .8**2, 6 * .6 * .8 * sign
    selected, rest = (matrix, query) if split == "projections" else (query, matrix)
    assert out[f"eos/sharpness_{split}"] == pytest.approx(selected)
    assert out[f"eos/sharpness_except_{split}"] == pytest.approx(rest)
    assert out[f"eos/sharpness_interaction_{split}"] == pytest.approx(interaction)
    assert out["eos/sharpness"] == pytest.approx(matrix + query + interaction)
    assert out[f"eos/sharpness_except_{split}"] == pytest.approx(out["eos/sharpness"] - selected - interaction)
    assert out[f"eos/eps_landed_frac_{split}"] == pytest.approx(.6 if split == "projections" else .8)
    assert model.training


def test_config_and_cli_default(monkeypatch):
    model = _Quadratic()
    base = _measure(model, "none")
    assert model.calls == 3 and "eos/final_query_grad_frac" not in base
    assert MonitorConfig().sharpness_split == "none"
    monkeypatch.setattr(sys, "argv", ["train", "--config", "configs/tsumugi-1b.yaml",
                                     "--geo_sharpness_split", "projections"])
    assert train.parse_args().geo_sharpness_split == "projections"
    monkeypatch.setattr(sys, "argv", ["train", "--geo_sharpness_split", "final_query", "--no_geo_monitor"])
    with pytest.raises(SystemExit):
        train.parse_args()
    monkeypatch.setattr(sys, "argv", ["train", "--geo_monitor", "--geo_sharpness_split", "projections",
                                     "--tp_size", "2"])
    with pytest.raises(SystemExit):
        train.parse_args()
    with pytest.raises(ValueError, match="sharpness_split"):
        MonitorConfig(sharpness_split="invalid")


@pytest.mark.parametrize("unit", [False, True])
def test_real_loop_preserves_weights_gradients_and_total(unit):
    torch.manual_seed(4)
    cfg = KotodamaModelConfig(hidden_size=64, num_layers=4, num_attention_heads=2, num_kv_heads=1, head_dim=32,
                              intermediate_size=128, vocab_size=97, max_position_embeddings=32, attn_impl="sdpa",
                              attn_res=True, attn_res_boundaries=[0, 1, 2, 3], attn_res_query_norm=unit,
                              attn_res_gain="folded" if unit else "learned", loop_start=1, loop_len=1, loop_times=2)
    m = KotodamaModel(cfg).bfloat16()
    ids = torch.randint(0, 97, (4, 20))
    m(ids, labels=ids)["loss"].backward()
    saved = {n: (p.detach().clone(), None if p.grad is None else p.grad.clone()) for n, p in m.named_parameters()}
    total = sum(g.float().square().sum() for _, g in saved.values() if g is not None)
    final = sum(g.float().square().sum() for n, (_, g) in saved.items() if "final_res_query" in n and g is not None)
    matrix = sum(g.float().square().sum() for n, (_, g) in saved.items() if n.endswith("_proj.weight"))
    assert 0 < final < total and 0 < matrix < total
    base = _measure(m, "none", ids)
    for split in ("projections", "final_query"):
        out = _measure(m, split, ids)
        for k in base:
            if k != "eos/time_s":
                assert out[k] == base[k]
        assert out["eos/final_query_grad_frac"] == pytest.approx(float(final / total))
        if split == "projections":
            assert out["eos/projections_grad_frac"] == pytest.approx(float(matrix / total))
        assert m.training
        for n, p in m.named_parameters():
            v, g = saved[n]
            assert torch.equal(p, v)
            assert p.grad is None if g is None else torch.equal(p.grad, g)


def test_missing_component_is_a_zero_direction():
    m = _Quadratic().eval()
    m.final_res_query.grad = None
    out = _measure(m, "final_query")
    assert out["eos/final_query_grad_frac"] == 0
    assert out["eos/sharpness_final_query"] == 0
    assert out["eos/sharpness_except_final_query"] == out["eos/sharpness"]
    assert out["eos/sharpness_interaction_final_query"] == 0
    assert not m.training


def test_interrupted_split_restores_exactly_even_when_the_error_propagates():
    m = _Quadratic()
    m.fail_on = 6
    saved = [p.detach().clone() for p in m.parameters()]
    mon = GeometricMonitor(m, MonitorConfig(sharpness_split="projections"))
    mon.set_probe_batch(torch.ones(2, 4, dtype=torch.long))
    mon._shard.on = True
    mon._shard.take = lambda batch: batch
    mon._shard.sum_ = lambda x: None
    with pytest.raises(RuntimeError, match="injected probe failure"):
        mon.compute_sharpness(1)
    assert m.training
    assert all(torch.equal(p, old) for p, old in zip(m.parameters(), saved))


def _sharded_worker(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        model = _Quadratic(-1)
        mon = GeometricMonitor(model, MonitorConfig(sharded=True, sharpness_split="projections"))
        mon.set_probe_batch(torch.ones(1, 4, dtype=torch.long))  # rank one participates with zero local rows
        observed = mon.compute_sharpness(1)
        assert model.calls == (0 if rank else 7)
        for k, v in _measure(_Quadratic(-1), "projections").items():
            if k != "eos/time_s":
                assert observed[k] == v
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_sharded_split_includes_ranks_without_rows(tmp_path):
    spawn_ranks(_sharded_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)
