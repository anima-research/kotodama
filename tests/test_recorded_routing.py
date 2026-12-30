"""Checkpoint routing settings determine a model even when the state dict keys are unchanged."""
from __future__ import annotations

import json
import types

import pytest
import torch

from kotodama import ckpt, presets
from kotodama.eval.model_loader import load_model
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training import checkpoint as cp
from kotodama.training.muon import HybridScheduler, MasterAdamW
from kotodama.training.train import _NoOpOptimizer

SHAPE = dict(hidden_size=32, num_layers=7, num_attention_heads=2, num_kv_heads=1, head_dim=16,
             intermediate_size=64, vocab_size=128, max_position_embeddings=32, attn_impl="sdpa")
NAME = "routed-test"
LOOP = dict(loop_start=1, loop_len=2, loop_times=2)
ROUTES = dict(attn_res=True, attn_res_boundaries=[0, 1, 4])
UNIT = dict(attn_res_query_norm=True, attn_res_gain="frozen", attn_res_query_temp_gain=4.)
ENERGY = dict(attn_res_energy_rank=4, attn_res_energy_steps=2, attn_res_energy_damped=True)
IDS = torch.tensor([[2, 8, 3, 5, 9, 12]])


@pytest.fixture(autouse=True)
def shape(monkeypatch):
    monkeypatch.setitem(presets.SHAPES, NAME, SHAPE)
    monkeypatch.setitem(presets.DEFAULT_BOUNDARIES, NAME, (0, 3, 6))


def model(**options):
    m = KotodamaModel(KotodamaModelConfig(**{**SHAPE, **ROUTES, **options}))
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("temperature"):
                p.fill_(.3)
            elif n.endswith("res_query") or n.endswith("energy_sigma"):
                p.normal_(0, .15)
    return m


@torch.no_grad()
@pytest.mark.parametrize("options", [{}, LOOP, {**LOOP, **UNIT}, ENERGY])
def test_routing_survives_weights_strip_and_publishing(tmp_path, options):
    torch.manual_seed(17)
    ref = model(**options).bfloat16().eval()
    path = cp.save_weights_only(tmp_path, 7, ref, 256)
    stripped = ckpt.strip(path, tmp_path / "stripped.pt", bf16=True)
    published = tmp_path / "published"
    ckpt.main(["export", str(stripped), str(published), "--model_size", NAME])
    for source in (path, stripped, published):
        loaded = load_model(source, config_section=NAME, device="cpu").bfloat16()
        assert loaded._attn_res_block_ranges == ref._attn_res_block_ranges
        assert loaded.config.num_unique_layers == ref.config.num_unique_layers
        assert cp.model_record(loaded.config) == cp.model_record(ref.config)
        assert torch.equal(ref(IDS)["logits"], loaded(IDS)["logits"])
        with pytest.raises(ValueError, match="attn_res_boundaries"):
            load_model(source, config_section=NAME, device="cpu", attn_res_config={"attn_res_boundaries": [0, 3, 6]})


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize(("saved", "changes", "field"), [
    ({}, dict(attn_res_boundaries=[0, 2, 4]), "attn_res_boundaries"),
    (LOOP, dict(loop_start=2), "loop_start"),
    (ENERGY, dict(attn_res_energy_steps=1), "attn_res_energy_steps"),
    (UNIT, dict(attn_res_query_temp_gain=1.), "attn_res_query_temp_gain"),
])
def test_full_resume_refuses_same_key_different_route_before_mutation(tmp_path, sharded, saved, changes, field):
    def bundle(opts):
        m = model(**opts)
        return m, _NoOpOptimizer(), MasterAdamW(m.parameters())

    manager = (cp.ShardedCheckpointManager if sharded else cp.CheckpointManager)(tmp_path)
    ref, blank, opt = bundle(saved)
    manager.save(3, ref, blank, opt, HybridScheduler(blank, opt, total_steps=10, warmup_steps=2))
    wrong, blank, other = bundle({**saved, **changes})
    assert {k: v.shape for k, v in wrong.state_dict().items()} == {k: v.shape for k, v in ref.state_dict().items()}
    original = wrong.embed_tokens.weight.detach().clone()
    with pytest.raises(ValueError, match=field):
        manager.load_latest(wrong, blank, other, torch.device("cpu"))
    assert torch.equal(original, wrong.embed_tokens.weight)
    right, blank, other = bundle(saved)
    state = manager.load_latest(right, blank, other, torch.device("cpu"))
    assert state["step"] == 3 and torch.equal(ref.embed_tokens.weight, right.embed_tokens.weight)


def test_explicit_fields_must_agree_including_overrides_and_equal_blocks(tmp_path):
    m = model(attn_res_boundaries=None, attn_res_n_blocks=4)
    file = cp.save_weights_only(tmp_path, 2, m, 384)
    rec = ckpt.load(file)["model_record"]
    assert rec["attn_res_boundaries"] == [0, 2, 4, 6]
    for value in ({"attn_res": False}, {"attn_res_n_blocks": 3}, {"attn_res_boundaries": [0, 1]},
                  {"attn_res_energy_steps": 2}, {"num_layers": 8}):
        for arg in ("attn_res_config", "overrides"):
            with pytest.raises(ValueError, match="attn_res|num_layers"):
                load_model(file, config_section=NAME, device="cpu", **{arg: value})
    for value in ({"attn_res_n_blocks": 4}, {"attn_res_boundaries": (0, 2, 4, 6)}):
        loaded = load_model(file, config_section=NAME, device="cpu", attn_res_config=value)
        assert loaded._attn_res_block_ranges == m._attn_res_block_ranges


def test_legacy_route_priority_and_dd3b_export_keep_the_preset(tmp_path):
    torch.manual_seed(11)
    m = model()
    state = {"model": m.state_dict(), "step": 7}
    path = tmp_path / "legacy.pt"
    torch.save(state, path)
    # Strict key matching alone cannot establish the function.
    fallback = load_model(path, config_section=NAME, device="cpu")
    fallback.load_state_dict(m.state_dict(), strict=True)
    assert fallback.config.attn_res_boundaries == [0, 3, 6]
    assert not torch.equal(m(IDS)["logits"], fallback(IDS)["logits"])
    explicit = load_model(path, config_section=NAME, device="cpu", attn_res_config=ROUTES)
    assert torch.equal(m(IDS)["logits"], explicit(IDS)["logits"])
    with pytest.raises(ValueError, match="vocabulary"):
        ckpt.export_config(state, "3b")
    # Preserve the legacy routing markers and supply the embedding shape that the preset expects.
    preset = presets.shape("3b")
    embedding = torch.empty(preset["vocab_size"], preset["hidden_size"], device="meta")
    state["model"]["embed_tokens.weight"] = embedding
    assert ckpt.export_config(state, "3b")["attn_res_boundaries"] == list(presets.DD3B)


def test_config_extras_do_not_become_recorded_module_factories(tmp_path):
    m = model()
    out = tmp_path / "bundle"
    config = ckpt.export_config({"model": m.state_dict(), "model_record": cp.model_record(m.config)}, NAME)
    ckpt.save_hf_layout(m.state_dict(), out, config)
    path = out / "config.json"
    path.write_text(json.dumps({**config, "ffn_module": "test:factory", "custom": 11}))
    assert ckpt.load_hf_layout(out)["model_record"] == cp.model_record(m.config)


def test_server_respects_record_with_preset_and_rejects_explicit_conflict(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from kotodama.serve import server

    for key in server.load_model.__code__.co_names:
        value = getattr(server, key, None)
        if hasattr(server, key) and not callable(value) and not isinstance(value, types.ModuleType):
            monkeypatch.setattr(server, key, value)

    class Tokenizer:
        pad_token = None
        eos_token = "<eos>"

        def __len__(self):
            return SHAPE["vocab_size"]

        def decode(self, ids):
            return f"t{ids[0]}"

    monkeypatch.setattr(server.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setitem(server.MODEL_CONFIGS, NAME, presets.model_config(NAME))
    m = model(**ENERGY).eval()
    path = cp.save_weights_only(tmp_path, 3, m, 768)
    served, _ = server.load_model(str(path), device="cpu", model_size=NAME, engine="reference")
    with torch.no_grad():
        assert torch.equal(m(IDS)["logits"], served(IDS)["logits"])
    monkeypatch.setattr(server, "_attn_res_boundaries_override", "0,3,6")
    with pytest.raises(ValueError, match="attn_res_boundaries"):
        server.load_model(str(path), device="cpu", model_size=NAME, engine="reference")


@pytest.mark.parametrize(("field", "wrong"), [
    ("attn_res_energy_rank", 3), ("attn_res_energy_steps", 1), ("attn_res_energy_damped", False),
    ("attn_res_boundaries", [0, 7]), ("attn_res_boundaries", [False, True]), ("attn_res_query_norm", "False"),
])
def test_broken_record_or_contradictory_energy_buffer_is_refused(tmp_path, field, wrong):
    m = model(**ENERGY)
    record = {**cp.model_record(m.config), field: wrong}
    path = tmp_path / "bad.pt"
    state = {"model": m.state_dict(), "model_record": record}
    torch.save(state, path)
    with pytest.raises(ValueError, match=field):
        load_model(path, config_section=NAME, device="cpu")
    with pytest.raises(ValueError, match=field):
        ckpt.export_config(state, NAME)


def test_weight_import_checks_routes_and_accepts_a_new_backend_and_optimizer_policy():
    original = model(**ENERGY)
    state = {"model_record": cp.model_record(original.config)}
    other = model(**ENERGY, attn_res_gain="frozen", attn_res_energy_impl="fused",
                  attn_res_freeze_unused=False)
    cp.check_weight_routing(other, state)
    wrong = model(**ENERGY, attn_res_boundaries=[0, 1, 3])
    with pytest.raises(ValueError, match="attn_res_boundaries"):
        cp.check_weight_routing(wrong, state)
    cp.check_weight_routing(wrong, {})


def test_export_refuses_a_conflicting_embedded_config_and_preserves_legacy_priority(tmp_path):
    m = model()
    cfg = {**SHAPE, "attn_res": True, "attn_res_boundaries": [0, 6]}
    with pytest.raises(ValueError, match="attn_res_boundaries"):
        ckpt.export_config({"model": m.state_dict(), "model_record": cp.model_record(m.config), "config": cfg}, NAME)
    ckpt.save_hf_layout(m.state_dict(), tmp_path / "legacy", cfg)
    explicit = load_model(tmp_path / "legacy", config_section=NAME, device="cpu",
                          attn_res_config={"attn_res_boundaries": [0, 2, 6]})
    assert explicit.config.attn_res_boundaries == [0, 2, 6]


def test_none_override_cannot_erase_a_recorded_cut(tmp_path):
    path = cp.save_weights_only(tmp_path, 7, model(), 256)
    with pytest.raises(ValueError, match="attn_res_boundaries"):
        load_model(path, config_section=NAME, device="cpu", overrides={"attn_res_boundaries": None})


def test_missing_query_cannot_be_replaced_with_a_fresh_zero_route(tmp_path):
    m = model()
    state = m.state_dict()
    del state["layers.3.attn_res_query"]
    path = tmp_path / "damaged.pt"
    torch.save({"model": state, "model_record": cp.model_record(m.config)}, path)
    with pytest.raises(ValueError, match="layers.3.attn_res_query"):
        load_model(path, config_section=NAME, device="cpu")
