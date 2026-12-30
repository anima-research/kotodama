"""Checkpoints record what a size preset cannot supply (training.checkpoint.model_record), and the loaders apply it."""

from __future__ import annotations

import json

import pytest
import torch

from kotodama import presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training.checkpoint import model_record, save_weights_only


def _cfg(**kw) -> KotodamaModelConfig:
    return KotodamaModelConfig(**presets.shape("smoke"), attn_impl="sdpa", use_liger=False, **kw)


def _positions():
    return {"max_position_embeddings": presets.shape("smoke")["max_position_embeddings"],
            "rope_theta": KotodamaModelConfig.rope_theta}


def test_a_default_model_records_just_the_rotary_table():
    assert model_record(_cfg()) == _positions()


def test_numerics_switches_are_recorded_when_on():
    assert model_record(_cfg(rope_fp32=True, rope_table_exact=True)) == {
        **_positions(), "rope_fp32": True, "rope_table_exact": True}


def test_eval_loader_applies_the_weight_files_record(tmp_path):
    """load_model rebuilds the recorded numerics before its load, so an eval of an exact-RoPE run needs no flag."""
    from kotodama.eval.model_loader import load_model

    torch.manual_seed(0)
    m = KotodamaModel(_cfg(rope_fp32=True, rope_table_exact=True))
    path = save_weights_only(tmp_path, 5, m, tokens_consumed=0)
    assert torch.load(path, map_location="cpu", weights_only=False)["model_record"] == {
        **_positions(), "rope_fp32": True, "rope_table_exact": True}
    loaded = load_model(path, config_section="smoke", attn_res_config={"attn_res": False}, device="cpu",
                        overrides={"attn_impl": "sdpa", "use_liger": False})
    assert loaded.config.rope_fp32 and loaded.config.rope_table_exact
    assert torch.equal(loaded.embed_tokens.weight, m.embed_tokens.weight)


@pytest.mark.parametrize("exact", [False, True])
def test_strip_and_export_preserve_rotations_and_logits(tmp_path, exact):
    from kotodama import ckpt
    from kotodama.eval.model_loader import load_model

    torch.manual_seed(41)
    model = KotodamaModel(_cfg(rope_fp32=True, rope_table_exact=exact)).bfloat16().eval()
    ids = torch.randint(1, model.config.vocab_size, (1, 32))
    weights = save_weights_only(tmp_path / "source", 8, model, tokens_consumed=9216)
    stripped = ckpt.strip(weights, tmp_path / "stripped.pt", bf16=True)
    published = tmp_path / "published"
    ckpt.main(["export", str(weights), str(published), "--model_size", "smoke"])
    config = ckpt.load(published)["config"]
    assert config["rope_fp32"] and config["rope_table_exact"] is exact
    for path in (stripped, published):
        loaded = load_model(path, config_section="smoke", device="cpu",
                            overrides={"use_liger": False, "attn_impl": "sdpa"}).bfloat16()
        assert loaded.config.rope_fp32 and loaded.config.rope_table_exact is exact
        assert torch.equal(loaded.rope_cos, model.rope_cos)
        assert torch.equal(loaded.rope_sin, model.rope_sin)
        with torch.no_grad():
            assert torch.equal(loaded(ids)["logits"], model(ids)["logits"])


def test_published_config_only_supplies_declared_numerics(tmp_path):
    from kotodama import ckpt

    m = KotodamaModel(_cfg(rope_fp32=True, rope_table_exact=True))
    cfg = {**presets.shape("smoke"), **_positions(), "rope_fp32": True, "rope_table_exact": True}
    ckpt.save_hf_layout(m.state_dict(), tmp_path, cfg)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**cfg, "ffn_module": "test:factory", "unrelated": True}))
    assert ckpt.load_hf_layout(tmp_path)["model_record"] == model_record(m.config)
    path.write_text(json.dumps({**cfg, "rope_table_exact": "false"}))
    with pytest.raises(ValueError, match="rope_table_exact"):
        ckpt.load_hf_layout(tmp_path)


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("saved_exact", [False, True])
def test_full_resume_checks_table_policy_before_overwriting_weights(tmp_path, sharded, saved_exact):
    from kotodama.training import checkpoint as cp
    from kotodama.training.muon import HybridScheduler, MasterAdamW
    from kotodama.training.train import _NoOpOptimizer

    def make(exact):
        model = KotodamaModel(_cfg(rope_fp32=True, rope_table_exact=exact))
        opt = MasterAdamW(model.parameters())
        return model, _NoOpOptimizer(), opt

    m, blank, opt = make(saved_exact)
    manager = (cp.ShardedCheckpointManager if sharded else cp.CheckpointManager)(tmp_path)
    scheduler = HybridScheduler(blank, opt, total_steps=8, warmup_steps=2)
    manager.save(3, m, blank, opt, scheduler, tokens_consumed=256)
    wrong, _, opt2 = make(not saved_exact)
    untouched = wrong.embed_tokens.weight.detach().clone()
    with pytest.raises(ValueError, match="rope_table_exact"):
        manager.load_latest(wrong, blank, opt2, torch.device("cpu"))
    assert torch.equal(wrong.embed_tokens.weight, untouched)
    match, _, opt3 = make(saved_exact)
    state = manager.load_latest(match, blank, opt3, torch.device("cpu"))
    assert state["step"] == 3 and state["model_record"]["rope_fp32"]
    assert state["model_record"]["rope_table_exact"] is saved_exact
    assert torch.equal(match.embed_tokens.weight, m.embed_tokens.weight)


@pytest.mark.parametrize("metadata", [{}, {"model_record": {"vocab_size": 1024}}])
def test_unrecorded_numerics_remain_loadable(tmp_path, metadata):
    from kotodama.training.checkpoint import CheckpointManager
    from kotodama.training.muon import MasterAdamW
    from kotodama.training.train import _NoOpOptimizer

    m = KotodamaModel(_cfg(rope_fp32=True))
    blank = _NoOpOptimizer()
    opt = MasterAdamW(m.parameters())
    torch.save({**metadata, "model": m.state_dict(), "step": 2, "muon_optimizer": blank.state_dict(),
                "adamw_optimizer": opt.state_dict()}, tmp_path / "step_00000002.pt")
    with torch.no_grad():
        m.embed_tokens.weight.zero_()
    assert CheckpointManager(tmp_path).load_latest(m, blank, opt, torch.device("cpu"))["step"] == 2
    assert m.embed_tokens.weight.count_nonzero() > 0


def test_metric_settings_report_the_restored_policy_without_cli_overrides(tmp_path, monkeypatch):
    import transformers

    from kotodama.eval import uncheatable

    class Tokenizer:
        bos_token_id = 0

        def __len__(self):
            return 64

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2, 3, 4]}

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kw: Tokenizer())
    monkeypatch.setattr(uncheatable, "load_domains", lambda root: {"test": ["abcd"]})
    model = KotodamaModel(_cfg(rope_fp32=True, rope_table_exact=True))
    weights = save_weights_only(tmp_path / "run", 3, model, 256)
    out = tmp_path / "result.json"
    uncheatable.main(["--checkpoint", str(weights), "--config-section", "smoke", "--device", "cpu",
                      "--chunk-size", "8", "--out", str(out)])
    settings = json.loads(out.read_text())["settings"]
    assert settings["rope_fp32"] and settings["extra"]["rope_table_exact"]


def test_explicit_default_policy_is_distinct_from_absent_metadata(tmp_path):
    from kotodama.training.checkpoint import CheckpointManager
    from kotodama.training.muon import HybridScheduler, MasterAdamW
    from kotodama.training.train import _NoOpOptimizer

    m = KotodamaModel(_cfg())
    first = _NoOpOptimizer()
    second = MasterAdamW(m.parameters())
    manager = CheckpointManager(tmp_path)
    scheduler = HybridScheduler(first, second, total_steps=8, warmup_steps=1)
    path = manager.save(3, m, first, second, scheduler)
    fields = torch.load(path, weights_only=True)["model_record"]
    assert fields == {**_positions(), "rope_fp32": False, "rope_table_exact": False}
    from kotodama.eval.model_loader import load_model

    loaded = load_model(path, config_section="smoke", device="cpu", attn_res_config={"rope_fp32": True},
                        overrides={"use_liger": False, "attn_impl": "sdpa"})
    assert loaded.config.rope_fp32 and not loaded.config.rope_table_exact
    new = KotodamaModel(_cfg(rope_fp32=True, rope_table_exact=True))
    with pytest.raises(ValueError, match="rope_fp32"):
        manager.load_latest(new, first, MasterAdamW(new.parameters()), torch.device("cpu"))


@pytest.mark.parametrize("read", ["eval", "export", "resume", "weights"])
def test_unknown_checkpoint_field_is_never_filtered_like_a_yaml_extra(tmp_path, read):
    from kotodama import ckpt
    from kotodama.eval.model_loader import load_model
    from kotodama.training.checkpoint import CheckpointManager, load_checkpoint_file
    from kotodama.training.muon import MasterAdamW
    from kotodama.training.train import _NoOpOptimizer

    m = KotodamaModel(_cfg(rope_fp32=True))
    blank, opt = _NoOpOptimizer(), MasterAdamW(m.parameters())
    state = {"step": 1, "model": m.state_dict(), "model_record": {"rope_fp32": True, "unknown_rotation": True},
             "muon_optimizer": blank.state_dict(), "adamw_optimizer": opt.state_dict()}
    file = tmp_path / "step_00000001.pt"
    torch.save(state, file)
    with pytest.raises(ValueError, match="unknown_rotation"):
        if read == "eval":
            load_model(file, config_section="smoke", device="cpu")
        elif read == "export":
            ckpt.export_config(state, "smoke")
        elif read == "weights":
            load_checkpoint_file(file, "cpu")
        else:
            CheckpointManager(tmp_path).load_latest(m, blank, opt, torch.device("cpu"))


def test_posttrained_weights_keep_the_model_record_and_their_logits(tmp_path):
    from kotodama.eval.model_loader import load_model
    from kotodama.posttrain.common import save_weights

    torch.manual_seed(29)
    config = _cfg(attn_res=True, attn_res_boundaries=[0, 2], rope_fp32=True, rope_table_exact=True,
                  attnres_eps_fp64_compat=True)
    ref = KotodamaModel(config).eval()
    with torch.no_grad():
        ref.final_res_query.normal_(0, .2)
    path = save_weights(tmp_path / "policy.pt", ref, 2, {"base": "tiny"})
    state = torch.load(path, weights_only=True)
    assert state["posttrain"]["base"] == "tiny"
    assert state["model_record"] == model_record(ref.config)
    policy = load_model(path, config_section="smoke", device="cpu", overrides={"attn_impl": "sdpa"})
    ids = torch.tensor([[4, 12, 8, 3, 7]])
    with torch.no_grad():
        assert torch.equal(policy(ids)["logits"], ref(ids)["logits"])
