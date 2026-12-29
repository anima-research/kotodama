"""Checkpoints record what a size preset cannot supply (training.checkpoint.model_record), and the loaders apply it."""

from __future__ import annotations

import torch

from kotodama import presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training.checkpoint import model_record, save_weights_only


def _cfg(**kw) -> KotodamaModelConfig:
    return KotodamaModelConfig(**presets.shape("smoke"), attn_impl="sdpa", use_liger=False, **kw)


def test_a_default_model_records_nothing():
    assert model_record(_cfg()) == {}


def test_numerics_switches_are_recorded_when_on():
    assert model_record(_cfg(rope_fp32=True, rope_table_exact=True)) == {"rope_fp32": True, "rope_table_exact": True}


def test_eval_loader_applies_the_weight_files_record(tmp_path):
    """load_model rebuilds the recorded numerics before its load, so an eval of an exact-RoPE run needs no flag."""
    from kotodama.eval.model_loader import load_model

    torch.manual_seed(0)
    m = KotodamaModel(_cfg(rope_fp32=True, rope_table_exact=True))
    path = save_weights_only(tmp_path, 5, m, tokens_consumed=0)
    assert torch.load(path, map_location="cpu", weights_only=False)["model_record"] == {
        "rope_fp32": True, "rope_table_exact": True}
    loaded = load_model(path, config_section="smoke", attn_res_config={"attn_res": False}, device="cpu",
                        overrides={"attn_impl": "sdpa", "use_liger": False})
    assert loaded.config.rope_fp32 and loaded.config.rope_table_exact
    assert torch.equal(loaded.embed_tokens.weight, m.embed_tokens.weight)
