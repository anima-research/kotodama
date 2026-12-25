"""kotodama.ckpt's writer of the published layout: shared tensors stored once, an exact round trip, and its refusals.

The tie map reproduces the aliases.json of `hf:LuxiaSL/kotodama-tsumugi-1b` (180 aliases, key for key)."""

from __future__ import annotations

import json

import pytest
import torch

from kotodama import ckpt
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

# A looped, tied, AttnRes model small enough for CPU: 6 effective layers from 4 unique (core 1..2 run twice).
TINY = dict(hidden_size=64, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=32, intermediate_size=128,
            vocab_size=256, max_position_embeddings=64, loop_start=1, loop_len=2, loop_times=2,
            attn_res=True, attn_res_boundaries=[0, 2, 4], attn_impl="sdpa", use_liger=False)


def _model(seed: int = 0) -> KotodamaModel:
    torch.manual_seed(seed)
    return KotodamaModel(KotodamaModelConfig(**TINY)).eval()


def test_tied_keys_names_the_loop_repeats():
    aliases = ckpt.tied_keys(TINY)
    assert aliases, "a looped, tied model has aliases"
    # effective layers 3 and 4 are the core's second pass: they read layers 1 and 2's weights
    assert any(k.startswith("layers.3.attn.") and v.startswith("layers.1.attn.") for k, v in aliases.items())
    assert any(k.startswith("layers.4.ffn.") and v.startswith("layers.2.ffn.") for k, v in aliases.items())
    assert not any(k.startswith("layers.3.attn_norm.") for k in aliases)        # norms stay per position
    state = _model().state_dict()
    assert all(k in state and v in state for k, v in aliases.items())


def test_save_hf_layout_round_trips_exactly_and_reproduces_the_forward(tmp_path):
    model = _model()
    state = model.state_dict()
    config = {**TINY, "model_size": "tiny", "step": 7, "tokens_consumed": 123}
    aliases = ckpt.save_hf_layout(state, tmp_path / "out", config, dtype=None)

    stored = json.loads((tmp_path / "out" / "aliases.json").read_text())
    assert stored == aliases
    back = ckpt.load(tmp_path / "out")
    assert back["step"] == 7 and back["tokens_consumed"] == 123
    assert set(back["model"]) == set(state)

    again = KotodamaModel(KotodamaModelConfig(**TINY), init_weights=False).eval()
    again.load_state_dict(back["model"], strict=True)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.no_grad():
        assert torch.equal(model(ids)["logits"], again(ids)["logits"])


def test_save_hf_layout_refuses_a_tied_pair_that_differs(tmp_path):
    state = {k: v.clone() for k, v in _model().state_dict().items()}
    alias, src = next(iter(ckpt.tied_keys(TINY).items()))
    state[alias] = state[src] + 1.0
    with pytest.raises(ValueError, match="tied keys differ"):
        ckpt.save_hf_layout(state, tmp_path / "out", dict(TINY))


def test_save_hf_layout_refuses_a_non_empty_directory(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        ckpt.save_hf_layout(_model().state_dict(), tmp_path / "out", dict(TINY))


def test_export_cli_writes_the_layout_from_a_checkpoint_with_its_own_config(tmp_path, capsys):
    src = tmp_path / "step_00000005.pt"
    torch.save({"model": _model().state_dict(), "step": 5, "tokens_consumed": 640, "config": dict(TINY)}, src)
    assert ckpt.main(["export", str(src), str(tmp_path / "pub"), "--name", "tiny-test"]) == 0
    assert "read back exact" in capsys.readouterr().out
    cfg = json.loads((tmp_path / "pub" / "config.json").read_text())
    assert cfg["name"] == "tiny-test" and cfg["step"] == 5 and cfg["loop_times"] == 2
    assert cfg["attn_res_boundaries"] == [0, 2, 4]
    back = ckpt.load(tmp_path / "pub")["model"]
    assert all(v.dtype in (torch.bfloat16,) for v in back.values() if v.is_floating_point())


def test_export_config_needs_a_preset_when_the_checkpoint_carries_no_config():
    with pytest.raises(ValueError, match="--model_size"):
        ckpt.export_config({"model": {}}, None)
