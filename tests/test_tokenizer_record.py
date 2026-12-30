"""The tokenizer as a per-model fact: presets.tokenizer_for / load_tokenizer, train's --tokenizer (vocab from the
tokenizer), and the weight file's model record (tokenizer + vocab size) rebuilding the model for a strict load."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

from kotodama import presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training.checkpoint import model_record, save_weights_only

pytest.importorskip("tokenizers")


@pytest.fixture(scope="module")
def tok_json(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator(["the cat sat on the mat. " * 50, "def f(x):\n    return x\n" * 50], trainer=trainer)
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    tk.save(str(path))
    return str(path)


def test_tokenizer_for_defaults_to_the_presets_tokenizer():
    assert presets.tokenizer_for(None) == presets.TOKENIZER_NAME
    assert presets.tokenizer_for(KotodamaModelConfig()) == presets.TOKENIZER_NAME
    assert presets.tokenizer_for(KotodamaModelConfig(tokenizer="x/y")) == "x/y"


def test_load_tokenizer_reads_a_trained_tokenizer_json(tok_json):
    tok = presets.load_tokenizer(tok_json)
    assert tok.eos_token_id == 0
    ids = tok("the cat sat")["input_ids"]
    assert tok.decode(ids) == "the cat sat"


def test_train_tokenizer_flag_sets_vocab_and_records(tok_json):
    from kotodama.training import train
    old = sys.argv
    try:
        sys.argv = ["train.py", "--model_size", "proxy", "--tokenizer", tok_json]
        cfg = train.build_model_config(train.parse_args())
    finally:
        sys.argv = old
    assert cfg.tokenizer == tok_json and cfg.vocab_size == len(presets.load_tokenizer(tok_json))


def test_weight_file_records_tokenizer_and_vocab_and_reloads(tok_json, tmp_path):
    kw = dict(hidden_size=64, num_layers=2, num_attention_heads=2, num_kv_heads=1, head_dim=32, intermediate_size=128,
              max_position_embeddings=64, attn_impl="sdpa", use_liger=False)
    vocab = len(presets.load_tokenizer(tok_json))
    torch.manual_seed(0)
    m = KotodamaModel(KotodamaModelConfig(**kw, vocab_size=vocab, tokenizer=tok_json))
    positions = {"max_position_embeddings": kw["max_position_embeddings"], "rope_theta": KotodamaModelConfig.rope_theta}
    assert model_record(KotodamaModelConfig(**kw)) == positions
    blob = torch.load(save_weights_only(tmp_path, 3, m, tokens_consumed=0), weights_only=False)
    assert blob["model_record"] == {
        **positions, "tokenizer": tok_json, "vocab_size": vocab,
        "tokenizer_sha256": hashlib.sha256(Path(tok_json).read_bytes()).hexdigest(),
    }
    again = KotodamaModel(KotodamaModelConfig(**{**kw, **blob["model_record"]}), init_weights=False)
    again.load_state_dict(blob["model"], strict=True)
    assert presets.tokenizer_for(again.config) == tok_json


def test_eval_loader_applies_the_weight_files_record(tok_json, tmp_path):
    """kotodama.eval.model_loader.load_model rebuilds the recorded vocab and tokenizer before its load, as the
    server does, so eval tools (uncheatable, probes) load a non-default-tokenizer checkpoint."""
    from kotodama.eval.model_loader import load_model

    vocab = len(presets.load_tokenizer(tok_json))
    torch.manual_seed(0)
    cfg = KotodamaModelConfig(**{**presets.shape("smoke"), "vocab_size": vocab}, tokenizer=tok_json,
                              attn_impl="sdpa", use_liger=False)
    m = KotodamaModel(cfg)
    path = save_weights_only(tmp_path, 5, m, tokens_consumed=0)
    loaded = load_model(path, config_section="smoke", attn_res_config={"attn_res": False}, device="cpu",
                        overrides={"attn_impl": "sdpa", "use_liger": False})
    assert loaded.config.vocab_size == vocab and presets.tokenizer_for(loaded.config) == tok_json
    assert torch.equal(loaded.embed_tokens.weight, m.embed_tokens.weight)


def _trained_with_tokenizer(path, monkeypatch):
    from kotodama.training import train

    monkeypatch.setattr(sys, "argv", ["train", "--model_size", "smoke", "--sequence_length", "64",
                                     "--no_attn_res", "--attn_impl", "sdpa", "--tokenizer", str(path)])
    cfg = train.build_model_config(train.parse_args())
    cfg.use_liger = False
    return KotodamaModel(cfg).bfloat16().eval()


def test_export_bundles_the_trained_vocabulary_after_strip(tok_json, tmp_path, monkeypatch):
    from kotodama import ckpt
    from kotodama.eval.model_loader import load_model

    local = tmp_path / "local.json"
    local.write_bytes(Path(tok_json).read_bytes())
    m = _trained_with_tokenizer(local, monkeypatch)
    path = save_weights_only(tmp_path / "run", 3, m, tokens_consumed=192)
    slim = ckpt.strip(path, tmp_path / "slim.pt")
    published = tmp_path / "published"
    ckpt.main(["export", str(slim), str(published), "--model_size", "smoke"])
    cfg = json.loads((published / "config.json").read_text())
    assert cfg["vocab_size"] == m.config.vocab_size
    assert cfg["tokenizer"] == "tokenizer.json"
    assert cfg["tokenizer_sha256"] == hashlib.sha256(local.read_bytes()).hexdigest()
    assert str(tmp_path) not in json.dumps(cfg)
    assert "tokenizer.json" in ckpt.HF_FILES
    local.rename(tmp_path / "original.json")
    moved = published.rename(tmp_path / "moved")
    loaded = load_model(moved, config_section="smoke", device="cpu",
                        overrides={"attn_impl": "sdpa", "use_liger": False}).bfloat16()
    assert Path(presets.tokenizer_for(loaded.config)) == moved / "tokenizer.json"
    tok = presets.load_tokenizer(presets.tokenizer_for(loaded.config))
    ids = torch.tensor([tok("the cat sat on the mat.")["input_ids"]])
    with torch.no_grad():
        assert torch.equal(m(ids)["logits"], loaded(ids)["logits"])
    config = ckpt.export_config(ckpt.load(moved), None)
    ckpt.save_hf_layout(loaded.state_dict(), tmp_path / "again", config)
    assert (tmp_path / "again" / "tokenizer.json").read_bytes() == Path(tok_json).read_bytes()
    (moved / "tokenizer.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="tokenizer.*digest"):
        ckpt.load(moved)


def test_changed_token_meanings_with_equal_size_are_rejected(tok_json, tmp_path, monkeypatch):
    from kotodama import ckpt
    from kotodama.training.checkpoint import CheckpointManager
    from kotodama.training.muon import HybridScheduler, MasterAdamW
    from kotodama.training.train import _NoOpOptimizer

    local = tmp_path / "local.json"
    local.write_bytes(Path(tok_json).read_bytes())
    m = _trained_with_tokenizer(local, monkeypatch)
    first = _NoOpOptimizer()
    second = MasterAdamW(m.parameters())
    scheduler = HybridScheduler(first, second, total_steps=8)
    manager = CheckpointManager(tmp_path / "resume")
    saved = manager.save(3, m, first, second, scheduler)
    changed = json.loads(local.read_text())
    vocab = changed["model"]["vocab"]
    vocab["a"], vocab["b"] = vocab["b"], vocab["a"]
    local.write_text(json.dumps(changed))
    other = _trained_with_tokenizer(local, monkeypatch)
    assert other.config.vocab_size == m.config.vocab_size
    with pytest.raises(ValueError, match="tokenizer.*digest"):
        presets.tokenizer_for(m.config)
    with pytest.raises(ValueError, match="tokenizer.*digest"):
        ckpt.main(["export", str(saved), str(tmp_path / "out"), "--model_size", "smoke"])
    assert not (tmp_path / "out" / "model.safetensors").exists()
    untouched = other.embed_tokens.weight.detach().clone()
    with pytest.raises(ValueError, match="tokenizer.*digest"):
        manager.load_latest(other, first, MasterAdamW(other.parameters()), torch.device("cpu"))
    assert torch.equal(other.embed_tokens.weight, untouched)


def test_export_refuses_a_vocabulary_size_without_its_tokenizer():
    from kotodama import ckpt

    sample = {"model": {"embed_tokens.weight": torch.zeros(51, 256)}}
    with pytest.raises(ValueError, match="vocab"):
        ckpt.export_config(sample, "smoke")

def test_weight_import_rejects_a_changed_or_unrecorded_mapping(tok_json, tmp_path, monkeypatch):
    from kotodama.training.checkpoint import check_weight_routing

    net = _trained_with_tokenizer(tok_json, monkeypatch)
    record = model_record(net.config)
    original = {"model_record": record}
    copy = tmp_path / "copy.json"
    copy.write_bytes(Path(tok_json).read_bytes())
    relocated = _trained_with_tokenizer(copy, monkeypatch)
    assert check_weight_routing(relocated, original) == record
    with pytest.raises(ValueError, match="tokenizer"):
        check_weight_routing(relocated, {})
    with pytest.raises(ValueError, match="tokenizer"):
        check_weight_routing(torch.nn.Linear(3, 4), original)
    changed = json.loads(copy.read_text())
    vocab = changed["model"]["vocab"]
    vocab["a"], vocab["b"] = vocab["b"], vocab["a"]
    copy.write_text(json.dumps(changed))
    swapped = _trained_with_tokenizer(copy, monkeypatch)
    assert len(presets.load_tokenizer(str(copy))) == net.config.vocab_size
    for target in (swapped, relocated):
        with pytest.raises(ValueError, match="tokenizer.*digest"):
            check_weight_routing(target, original)


def test_reserved_ids_and_chunk_start_survive_the_file_wrapper(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["[UNK]", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "blue"]
    backend = Tokenizer(models.WordLevel({s: i for i, s in enumerate(words)}, unk_token=words[0]))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens(words[1:4])
    path = tmp_path / "tokens.json"
    backend.save(str(path))
    tok = presets.load_tokenizer(str(path))
    assert len(tok) == len(words)
    assert tok.eos_token_id == tok.bos_token_id == 1
    assert presets.special_token_ids(tok) == {1, 2, 3}
    assert tok.encode("blue <|im_start|> blue", add_special_tokens=False) == [4, 2, 4]
    from transformers import PreTrainedTokenizerFast
    reference = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=words[1])
    assert tok.backend_tokenizer.to_str() == reference.backend_tokenizer.to_str()
    for text in ("blue blue", "<|im_end|> blue", "blue <|endoftext|>"):
        assert tok.encode(text) == backend.encode(text).ids


@pytest.mark.parametrize("extra", [{"tokenizer_sha256": "a" * 64}, {"tokenizer": "x", "tokenizer_sha256": "a" * 64},
                                    {"tokenizer": "x.json", "tokenizer_sha256": "short"}])
def test_malformed_file_metadata_is_refused(extra):
    from kotodama.ckpt import checked_model_record

    with pytest.raises(ValueError, match="tokenizer"):
        checked_model_record({"model_record": {**extra, "vocab_size": 4}})

def test_eval_accepts_relocation_and_rejects_a_different_tokenizer(tok_json, tmp_path, monkeypatch):
    from kotodama.eval.model_loader import load_model

    net = _trained_with_tokenizer(tok_json, monkeypatch)
    original = tmp_path / "local.json"
    original.write_bytes(Path(tok_json).read_bytes())
    configured = _trained_with_tokenizer(original, monkeypatch)
    path = save_weights_only(tmp_path / "run", 3, configured, tokens_consumed=192)
    moved = original.rename(tmp_path / "moved.json")
    loaded = load_model(path, config_section="smoke", device="cpu", overrides={"tokenizer": str(moved)})
    assert presets.tokenizer_for(loaded.config) == str(moved)
    assert net.config.vocab_size == loaded.config.vocab_size
    for kw in ({"tokenizer": str(moved), "tokenizer_sha256": "3" * 64}, {"tokenizer": "wrong/name"}):
        with pytest.raises(ValueError, match="tokenizer"):
            load_model(path, config_section="smoke", device="cpu", overrides=kw)


def test_yaml_relocation_survives_record_application(tok_json, tmp_path, monkeypatch):
    from kotodama.eval.model_loader import load_model

    original = tmp_path / "original.json"
    original.write_bytes(Path(tok_json).read_bytes())
    model = _trained_with_tokenizer(original, monkeypatch)
    weights = save_weights_only(tmp_path / "run", 4, model, tokens_consumed=256)
    moved = original.rename(tmp_path / "moved.json")
    config = tmp_path / "tiny.yaml"
    shape = {**presets.shape("smoke"), "vocab_size": model.config.vocab_size, "tokenizer": str(moved)}
    config.write_text(json.dumps({"tiny": shape}))
    reloaded = load_model(weights, config_path=config, config_section="tiny", device="cpu",
                          overrides={"attn_impl": "sdpa"})
    assert presets.tokenizer_for(reloaded.config) == str(moved)
    assert reloaded.config.tokenizer_sha256 == model.config.tokenizer_sha256
    with pytest.raises(ValueError, match="tokenizer"):
        load_model(weights, config_path=config, config_section="tiny", device="cpu",
                   overrides={"tokenizer": "wrong/name"})
    moved.write_bytes(b"{}")
    with pytest.raises(ValueError, match="tokenizer.*digest"):
        load_model(weights, config_path=config, config_section="tiny", device="cpu")


@pytest.mark.parametrize("source", ["yaml", "overrides", "attn_res_config"])
def test_implicit_default_refuses_a_different_encoder(tmp_path, source):
    from kotodama.eval.model_loader import load_model

    shape = presets.shape("smoke")
    weights = tmp_path / "plain.pt"
    torch.save({"model": KotodamaModel(KotodamaModelConfig(**shape)).state_dict()}, weights)
    changed = {"tokenizer": "other/encoder"}
    if source == "yaml":
        config = tmp_path / "model.yaml"
        config.write_text(json.dumps({"smoke": {**shape, **changed}}))
        kw = {"config_path": config}
    else:
        kw = {source: changed}
    with pytest.raises(ValueError, match="tokenizer"):
        load_model(weights, config_section="smoke", device="cpu", **kw)
