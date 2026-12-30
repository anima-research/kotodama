"""A checkpoint's rotary tables belong to the trained model, including extended contexts."""
from __future__ import annotations

import sys
from dataclasses import replace

import pytest
import torch

from kotodama import ckpt, presets
from kotodama.eval.model_loader import load_model
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training import checkpoint as cp, train

SIZE = "tiny-positions"
SHAPE = dict(hidden_size=32, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=16,
             intermediate_size=64, vocab_size=97, max_position_embeddings=32, loop_start=1, loop_len=2, loop_times=2)


@pytest.fixture(autouse=True)
def preset(monkeypatch):
    for mapping in (presets.SHAPES, train.MODEL_CONFIGS):
        monkeypatch.setitem(mapping, SIZE, SHAPE)


def _model(size, theta):
    torch.manual_seed(8)
    cfg = KotodamaModelConfig(**{**SHAPE, "max_position_embeddings": size}, rope_theta=theta, attn_impl="sdpa",
                              attn_res=True, attn_res_boundaries=[0, 1, 3, 5], rope_fp32=True, rope_table_exact=True)
    return KotodamaModel(cfg).eval()


@pytest.mark.parametrize(("size", "theta"), [(64, 10000.), (32, 10000.), (32768, 500000.)])
@torch.no_grad()
def test_positions_reopen_including_strip_mean_and_export(tmp_path, size, theta):
    source = _model(size, theta).bfloat16()
    path = cp.start_trajectory(None)
    a, b = [cp.save_weights_only(tmp_path, s, source, (s + 1) * 32, lineage=path, phase="plateau") for s in (3, 6)]
    mean = ckpt.average([a, b], tmp_path / "mean.pt")
    stripped = ckpt.strip(a, tmp_path / "strip.pt")
    out = tmp_path / "out"
    ckpt.main(["export", str(a), str(out), "--model_size", SIZE])
    # Exercise the final table entry without a quadratic attention allocation.
    ids = torch.tensor([[8, 1, 3, 9]])
    pos = torch.tensor([[0, 3, size // 2, size - 1]])
    expected = source(ids, position_ids=pos)["logits"]
    for file in (a, mean, stripped, out):
        reloaded = load_model(file, config_section=SIZE, device="cpu", overrides={"attn_impl": "sdpa"}).bfloat16()
        assert reloaded.config.max_position_embeddings == size
        assert reloaded.config.rope_theta == theta
        assert reloaded.config.rope_table_exact and reloaded.config.rope_fp32
        assert torch.equal(reloaded.rope_cos, source.rope_cos)
        assert torch.equal(reloaded.rope_sin, source.rope_sin)
        assert torch.equal(reloaded(ids, position_ids=pos)["logits"], expected)


def test_trainer_selected_window_reopens_on_the_preset(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--model_size", SIZE, "--attn_impl", "sdpa",
                                     "--no_attn_res", "--sequence_length", "32768"])
    cfg = train.build_model_config(train.parse_args())
    assert cfg.max_position_embeddings == 32768
    path = cp.save_weights_only(tmp_path, 0, KotodamaModel(cfg), 32768)
    loaded = load_model(path, config_section=SIZE, device="cpu")
    assert len(loaded.rope_cos) == len(loaded.rope_sin) == 32768


@pytest.mark.parametrize(("field", "bad"), [("max_position_embeddings", True), ("max_position_embeddings", 0),
                                             ("rope_theta", -1), ("rope_theta", "10000"), ("rope_theta", float("nan"))])
def test_invalid_positions_fail_closed(field, bad):
    with pytest.raises(ValueError, match=field):
        ckpt.checked_model_record({"model_record": {field: bad}})


def test_weight_and_full_resume_verify_the_rotation_frequency():
    cfg = _model(64, 10000.).config
    rec = cp.model_record(cfg)
    wrong = KotodamaModel(replace(cfg, rope_theta=500000.))
    with pytest.raises(ValueError, match="rope_theta"):
        cp.check_weight_routing(wrong, {"model_record": rec})
    with pytest.raises(ValueError, match="rope_theta"):
        cp._check_resume_record(wrong, {"model_record": rec})
    # A deliberate context extension leaves the existing rotations unchanged.
    cp._check_resume_record(KotodamaModel(replace(cfg, max_position_embeddings=128)), {"model_record": rec})


def test_unrecorded_positions_use_the_preset_and_support_explicit_eval_overrides(tmp_path):
    original = _model(64, 10000.)
    payload = {"model": original.state_dict()}
    path = tmp_path / "unrecorded.pt"
    torch.save(payload, path)
    args = dict(config_section=SIZE, device="cpu", attn_res_config={"attn_res_boundaries": [0, 1, 3, 5]})
    default = load_model(path, **args)
    assert default.config.max_position_embeddings == 32 and default.config.rope_theta == KotodamaModelConfig.rope_theta
    explicit = load_model(path, overrides={"max_position_embeddings": 64, "rope_theta": 10000.,
                                           "rope_fp32": True, "rope_table_exact": True}, **args)
    assert torch.equal(explicit.rope_cos, original.rope_cos)
    assert torch.equal(explicit.rope_sin, original.rope_sin)


def test_reference_server_opens_long_tables_with_a_shorter_serving_limit(tmp_path, monkeypatch):
    import types

    pytest.importorskip("fastapi")
    from kotodama.serve import server

    for name in server.load_model.__code__.co_names:
        value = getattr(server, name, None)
        if hasattr(server, name) and not callable(value) and not isinstance(value, types.ModuleType):
            monkeypatch.setattr(server, name, value)
    monkeypatch.setitem(server.MODEL_CONFIGS, SIZE, SHAPE)
    class Vocabulary:
        pad_token = eos_token = "<eos>"
        eos_token_id = 0

        def __len__(self):
            return SHAPE["vocab_size"]

        def decode(self, ids):
            return "word"

    monkeypatch.setattr(presets, "load_tokenizer", lambda name: Vocabulary())
    model = _model(32768, 10000.)
    source = cp.save_weights_only(tmp_path, 2, model, 1024)
    result, _ = server.load_model(str(source), device="cpu", engine="reference", model_size=SIZE, max_seq_len=256)
    assert result.config.rope_theta == 10000. and server._max_seq_len == 256
    assert torch.equal(result.rope_cos, model.rope_cos) and torch.equal(result.rope_sin, model.rope_sin)
