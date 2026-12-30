"""Full-weight post-training uses the encoder carried by the base checkpoint."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from kotodama import presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.posttrain import common, pref, sft, transcript
from kotodama.training.checkpoint import save_weights_only

pytest.importorskip("tokenizers")
pytest.importorskip("transformers")


def _vocab(path: Path, *, swap=False, eos=3):
    from tokenizers import Tokenizer, models, pre_tokenizers

    base = ["[UNK]", "cyan", "red", "<|endoftext|>", "a", "box", "has", "which", "color"]
    if swap:
        base[1], base[2] = base[2], base[1]
    base[eos], base[3] = base[3], base[eos]
    t = Tokenizer(models.WordLevel({s: i for i, s in enumerate(base)}, unk_token="[UNK]"))
    t.add_special_tokens(["<|endoftext|>"])
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    t.save(str(path))
    return path


def _base(tmp_path, monkeypatch, name: str, **options):
    path = _vocab(tmp_path / f"{name}.json", **options)
    dims = dict(hidden_size=32, num_layers=2, num_attention_heads=2, num_kv_heads=1, head_dim=16,
                intermediate_size=64, vocab_size=9, max_position_embeddings=128)
    monkeypatch.setitem(presets.SHAPES, "toy", dims)
    model = KotodamaModel(KotodamaModelConfig(**dims, attn_res=False, tokenizer=str(path), attn_impl="sdpa"))
    return save_weights_only(tmp_path / name, 1, model, 32), path


def _args(base, out):
    return ["--checkpoint", str(base), "--model_size", "toy", "--device", "cpu", "--no_attn_res",
            "--no-rope_fp32", "--attn_impl", "sdpa", "--out_dir", str(out), "--grad_accum", "1", "--max_steps", "1"]


def _sft_data(tmp_path):
    path = tmp_path / "turns.jsonl"
    row = {"turns": [{"speaker": "A", "text": "which color"}, {"speaker": "B", "text": "red cyan"}]}
    path.write_text((json.dumps(row) + "\n") * 4)
    return path


def _pairs(tmp_path):
    path = tmp_path / "pairs.jsonl"
    row = {"prompt": "a box has", "chosen": " cyan", "rejected": " red", "eos": True}
    path.write_text((json.dumps(row) + "\n") * 4)
    return ["--data", str(path), "--batch", "2", "--pad_multiple", "8", "--no-ref_cache"]


@pytest.mark.parametrize("engine", ["sft", "pref"])
def test_inherit_local_file_for_training(tmp_path, monkeypatch, engine):
    from transformers import AutoTokenizer

    def forbid(*a, **kw):
        raise AssertionError("Unexpected default encoder load")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", forbid)
    base, path = _base(tmp_path, monkeypatch, "a")
    args = _args(base, tmp_path / "out")
    if engine == "sft":
        data = _sft_data(tmp_path)
        assert sft.main(args + ["--train_jsonl", str(data), "--eval_jsonl", str(data), "--max_seq_len", "32",
                                "--micro_batch_size", "1"]) == 0
    else:
        assert pref.main(args + _pairs(tmp_path)) == 0
    saved = torch.load(tmp_path / "out/checkpoints/step_00000001.pt", map_location="cpu", weights_only=True)
    assert saved["model_record"]["tokenizer_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert saved["model_record"]["vocab_size"] == 9


def test_same_size_preference_reference_must_match(tmp_path, monkeypatch):
    base, _ = _base(tmp_path, monkeypatch, "a")
    other, wrong = _base(tmp_path, monkeypatch, "b", swap=True)
    with pytest.raises(ValueError, match="tokenizer"):
        pref.main(_args(base, tmp_path / "bad") + _pairs(tmp_path) + ["--ref_checkpoint", str(other)])
    args = sft.parse_args(_args(base, tmp_path / "mismatch") + ["--tokenizer", str(wrong),
                                                            "--train_jsonl", str(_sft_data(tmp_path))])
    with pytest.raises(ValueError, match="tokenizer"):
        common.load_policy(args)
    with pytest.raises(ValueError, match="ChatML"):
        sft.main(_args(base, tmp_path / "chat") + ["--format", "chatml", "--train_jsonl", str(_sft_data(tmp_path))])


def test_transcript_cache_tracks_encoder_even_when_its_path_stays(tmp_path):
    path = tmp_path / "same.json"
    data = _sft_data(tmp_path)
    rows = []
    for swap in (False, True):
        _vocab(path, swap=swap)
        tok = presets.load_tokenizer(str(path))
        assert pref.encode_side(tok, "a", " cyan", chat=False, eos=True)["ids"][-1] == 3
        rows.append(transcript.encode_file(data, tok, str(path), 32, tok.eos_token_id, None))
    assert rows[0] and rows[1] and rows[0] != rows[1]
    assert len(list(tmp_path.glob("turns.jsonl.tok-*.npz"))) == 2


def test_adapter_accepts_only_a_byte_identical_tokenizer_move(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from kotodama.eval.model_loader import load_model
    from kotodama.posttrain import lora
    from kotodama.training.checkpoint import model_record

    base, path = _base(tmp_path, monkeypatch, "a")
    model = load_model(base, config_section="toy", device="cpu")
    expected = model_record(model.config)
    adapter = tmp_path / "toy.adapter"
    adapter.mkdir()
    meta = {"rank": 1, "alpha": 1.0, "base_model_record": expected}
    (adapter / lora.META_FILE).write_text(json.dumps(meta))
    name = "layers.0.attn.q_proj"
    save_file({name + ".lora_A.default.weight": torch.ones(1, 32),
               name + ".lora_B.default.weight": torch.ones(32, 1)}, str(adapter / lora.WEIGHTS_FILE))
    moved = path.rename(tmp_path / "moved.json")
    target = load_model(base, config_section="toy", device="cpu", overrides={"tokenizer": str(moved)})
    assert lora.merge(target, adapter)["modules"] == 1
    other, _ = _base(tmp_path, monkeypatch, "other", swap=True)
    with pytest.raises(ValueError, match="tokenizer"):
        lora.merge(load_model(other, config_section="toy", device="cpu"), adapter)
