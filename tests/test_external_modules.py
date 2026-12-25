"""Pluggable FFN / attention modules (KotodamaModelConfig.ffn_module / attn_module): construction per layer, their own
init, loop aliasing, the post-step call, declared optimizer groups, and the paths that refuse them."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from kotodama.model.llama import GQAttention, KotodamaModel, KotodamaModelConfig, SwiGLUFFN, load_external_module
from kotodama.training.muon import build_hybrid_optimizer

TINY = dict(hidden_size=64, num_layers=3, num_attention_heads=4, num_kv_heads=2, head_dim=16, intermediate_size=128,
            vocab_size=128, max_position_embeddings=32, attn_impl="sdpa", use_liger=False)


class TinyBank(nn.Module):
    """A stand-in external FFN: a matrix, a 3-D bank, a bias; counts its post-step calls."""

    def __init__(self, config: KotodamaModelConfig, layer_idx: int, width: int = 32, fill: float = 0.5) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.w = nn.Linear(config.hidden_size, width, bias=False)
        self.out = nn.Linear(width, config.hidden_size, bias=False)
        self.leaves = nn.Parameter(torch.zeros(2, width, width))
        self.bias = nn.Parameter(torch.zeros(config.hidden_size))
        nn.init.constant_(self.w.weight, fill)              # its own init, which the model must keep
        nn.init.constant_(self.out.weight, 0.01)
        self.steps: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.w(x)) @ self.leaves.sum(0)
        return self.out(h) + self.bias

    def after_optimizer_step(self, step: int) -> None:
        self.steps.append(step)

    def kotodama_optim_groups(self) -> dict[str, str]:
        return {"w.weight": "muon", "out.weight": "muon", "leaves": "adamw", "bias": "adamw_no_wd"}


def make_bank(config, layer_idx, **options):
    return TinyBank(config, layer_idx, **options)


class RecordingAttention(nn.Module):
    """A stand-in external attention: records the keyword arguments of the standard call, returns zeros."""

    calls: list[set[str]] = []

    def __init__(self, config: KotodamaModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x, rope_cos, rope_sin, mask, **kw):
        RecordingAttention.calls.append(set(kw))
        return self.proj(x) * 0.0


def make_attention(config, layer_idx):
    return RecordingAttention(config, layer_idx)


def not_a_module(config, layer_idx):
    return object()


HERE = __name__


def _model(**kw) -> KotodamaModel:
    torch.manual_seed(0)
    return KotodamaModel(KotodamaModelConfig(**{**TINY, **kw}))


def test_external_ffn_builds_on_the_listed_layers_and_keeps_its_own_init():
    m = _model(ffn_module=f"{HERE}:make_bank", ffn_module_layers=[1], ffn_module_options={"fill": 0.25})
    assert isinstance(m.layers[0].ffn, SwiGLUFFN) and isinstance(m.layers[2].ffn, SwiGLUFFN)
    bank = m.layers[1].ffn
    assert isinstance(bank, TinyBank) and bank.layer_idx == 1
    assert torch.all(bank.w.weight == 0.25)               # the model's init pass left it alone
    ids = torch.randint(0, 128, (2, 8))
    m(ids)["logits"].sum().backward()
    assert bank.w.weight.grad is not None


def test_a_model_without_external_modules_initializes_exactly_as_before():
    a, b = _model(), _model(ffn_module=None)
    for (n, p), (_, q) in zip(a.named_parameters(), b.named_parameters()):
        assert torch.equal(p, q), n


def test_loop_repeats_alias_the_core_external_module():
    m = _model(num_layers=5, loop_start=1, loop_len=2, loop_times=2, ffn_module=f"{HERE}:make_bank")
    assert m.layers[3].ffn is m.layers[1].ffn and m.layers[4].ffn is m.layers[2].ffn


def test_external_attention_receives_the_standard_call():
    RecordingAttention.calls.clear()
    m = _model(attn_module=f"{HERE}:make_attention", attn_module_layers=[0])
    assert isinstance(m.layers[0].attn, RecordingAttention) and isinstance(m.layers[1].attn, GQAttention)
    m(torch.randint(0, 128, (1, 8)))
    assert RecordingAttention.calls and {"position_ids", "cu_seqlens", "max_seqlen"} <= RecordingAttention.calls[0]


def test_post_step_modules_are_found_once_each():
    from kotodama.training.train import post_step_modules
    m = _model(num_layers=5, loop_start=1, loop_len=2, loop_times=2, ffn_module=f"{HERE}:make_bank")
    found = post_step_modules(m)
    assert len(found) == 3 and all(isinstance(f, TinyBank) for f in found)   # layers 0, 1, 2 (3, 4 are aliases)


def test_declared_optimizer_groups_override_the_rules():
    m = _model(ffn_module=f"{HERE}:make_bank", ffn_module_layers=[1])
    muon, adamw = build_hybrid_optimizer(m, muon_fp32_master=True)
    bank = m.layers[1].ffn
    in_muon = {id(p) for g in muon.param_groups for p in g["params"]}
    by_group = {id(p): g for g in adamw.param_groups for p in g["params"]}
    assert id(bank.w.weight) in in_muon and id(bank.out.weight) in in_muon
    assert id(bank.leaves) in by_group and by_group[id(bank.leaves)]["weight_decay"] > 0
    assert by_group[id(bank.bias)]["weight_decay"] == 0.0


def test_a_3d_parameter_declared_for_muon_is_refused():
    class Bad(TinyBank):
        def kotodama_optim_groups(self):
            return {"leaves": "muon"}
    import sys
    sys.modules[HERE].make_bad = lambda c, i: Bad(c, i)
    m = _model(ffn_module=f"{HERE}:make_bad", ffn_module_layers=[0])
    with pytest.raises(ValueError, match="Muon needs 2-D"):
        build_hybrid_optimizer(m)


def test_fast_paths_refuse_external_modules():
    from kotodama.model.capture import instrumented_forward
    from kotodama.model.decode_engine import DecodeEngine
    from kotodama.model.init_schemes import apply_init_scheme
    m = _model(ffn_module=f"{HERE}:make_bank", ffn_module_layers=[1], attn_res=True, attn_res_n_blocks=3)
    with pytest.raises(NotImplementedError, match="training and reference forward only"):
        DecodeEngine(m, max_seq_len=16)
    with pytest.raises(NotImplementedError, match="training and reference forward only"):
        instrumented_forward(m, torch.randint(0, 128, (1, 8)))
    with pytest.raises(NotImplementedError):
        apply_init_scheme(m, "small_attn_out")


def test_bad_specs_are_refused_with_a_reason():
    cfg = KotodamaModelConfig(**TINY)
    with pytest.raises(ValueError, match="package.module:factory"):
        load_external_module("no_colon_here", cfg, 0)
    with pytest.raises(ImportError, match="PYTHONPATH"):
        load_external_module("kotodama.nonexistent_module:make", cfg, 0)
    with pytest.raises(TypeError, match="not an nn.Module"):
        load_external_module(f"{HERE}:not_a_module", cfg, 0)
