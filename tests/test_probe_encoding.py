"""Boundary profiles and routing reads use the vocabulary that produced the weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer

from kotodama import presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "eval"))
import fit_boundaries as fit  # noqa: E402
import routing_matrix as matrix  # noqa: E402


def _model(tmp_path: Path, swap: bool = False) -> tuple[Path, KotodamaModelConfig]:
    words = ["[UNK]", "<|endoftext|>", *(["west", "east"] if swap else ["east", "west"])]
    tok = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token=words[0]))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(words[:2])
    path = tmp_path / f"compass-{int(swap)}.json"
    tok.save(str(path))
    arch = presets.shape("smoke")
    arch.update(tokenizer=str(path), vocab_size=len(words), tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    cfg = KotodamaModelConfig(**arch, attn_impl="sdpa", use_liger=False)
    net = KotodamaModel(cfg)
    ck = tmp_path / f"step_{int(swap) + 1:08d}.pt"
    record = {name: arch[name] for name in ("tokenizer", "vocab_size", "tokenizer_sha256")}
    torch.save({"model": net.state_dict(), "step": int(swap) + 1, "model_record": record}, ck)
    return ck, cfg


def _run(tmp_path, monkeypatch, checkpoints, extra=()):
    data = tmp_path / "docs"
    data.mkdir(exist_ok=True)
    (data / "sky.json").write_text(json.dumps(["east west " * 64]))
    monkeypatch.setattr(sys, "argv", ["fit", "--run", "tiny", "--out-dir", str(tmp_path),
                       "--checkpoint", *map(str, checkpoints), "--config-section", "smoke",
                       "--data-dir", str(data), "--device", "cpu", "--threads", "1",
                       "--probe-seqs", "2", "--seq-len", "8", "--min-mid-block", "0", *extra])
    assert fit.main() == 0


def test_fitter_scores_the_recorded_vocabulary(tmp_path, monkeypatch):
    ck, cfg = _model(tmp_path)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained",
                        lambda *a, **kw: pytest.fail("tried a named tokenizer for a file-trained model"))
    original = fit.npf.extract_profile
    seen = []

    def inspect(model, probe, **kwargs):
        seen.append(probe.tolist())
        return original(model, probe, **kwargs)

    monkeypatch.setattr(fit.npf, "extract_profile", inspect)
    _run(tmp_path, monkeypatch, [ck])
    assert seen == [[[1, 2, 3, 2, 3, 2, 3, 2], [1, 3, 2, 3, 2, 3, 2, 3]]]
    result = json.loads((tmp_path / "tiny" / "step_00000001.json").read_text())
    assert result["tokenizer_sha256"] == cfg.tokenizer_sha256
    assert result["tokenizer"] == cfg.tokenizer
    assert result["probe_sha256"] == hashlib.sha256(np.array(seen[0], dtype="<i8").tobytes()).hexdigest()


def test_mixed_vocabularies_require_separate_profiles(tmp_path, monkeypatch):
    a, _ = _model(tmp_path)
    b, _ = _model(tmp_path, True)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: pytest.fail("wrong tokenizer"))
    with pytest.raises(ValueError, match="tokenizer"):
        _run(tmp_path, monkeypatch, [a, b])
    assert not (tmp_path / "tiny" / "step_00000002.json").exists()


def test_file_tokenizer_needs_a_matching_raw_stream(tmp_path, monkeypatch):
    ck, _ = _model(tmp_path)
    stream = tmp_path / "other.bin"
    (np.arange(16, dtype=np.uint16) % 4).tofile(stream)
    with pytest.raises(ValueError, match="pinned stream"):
        _run(tmp_path, monkeypatch, [ck], ["--probe-bin", str(stream)])


def test_same_shaped_tokenizer_edit_is_an_error(tmp_path):
    _, a = _model(tmp_path)
    _, b = _model(tmp_path, True)
    Path(a.tokenizer).write_bytes(Path(b.tokenizer).read_bytes())
    with pytest.raises(ValueError, match="digest"):
        matrix.probe_identity(a)

def test_capture_uses_the_checkpoint_for_domains_and_pinned_bins(tmp_path):
    _, cfg = _model(tmp_path)
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "sky.json").write_text(json.dumps(["west west east east west east"]))
    args = argparse.Namespace(data_dir=str(folder), token_bin=None, domains=None, seq_len=4,
                              token_bin_seqs=2, tokens_per_domain=6)
    assert matrix.capture_sequences(args, cfg) == {"sky": [[1, 3, 3, 2], [1, 2, 3, 2]]}
    stream = tmp_path / "paired.bin"
    values = np.array([2, 1, 0, 3, 1, 2, 3, 3], dtype=np.uint16)
    values.tofile(stream)
    args.token_bin = str(stream)
    side = tmp_path / "paired.bin.json"
    side.write_text(json.dumps({"tokenizer_file_sha256": cfg.tokenizer_sha256, "tokens": len(values),
                                "stream_sha256": hashlib.sha256(stream.read_bytes()).hexdigest(),
                                "vocab_size": 4, "eos_id": 1}))
    assert matrix.capture_sequences(args, cfg) == {"paired": values.reshape(2, 4).tolist()}
    _, other = _model(tmp_path, True)
    with pytest.raises(ValueError, match="digest"):
        matrix.capture_sequences(args, other)


def test_raw_default_bins_and_short_overlapping_probes_keep_their_windows(tmp_path, monkeypatch):
    stream = tmp_path / "ids.bin"
    values = np.arange(12, dtype=np.uint16) % 4
    values.tofile(stream)
    cfg = KotodamaModelConfig(**presets.shape("smoke"), attn_impl="sdpa", use_liger=False)
    ck = tmp_path / "step_00000006.pt"
    torch.save({"model": KotodamaModel(cfg).state_dict(), "step": 6}, ck)
    seen = []
    original = fit.npf.extract_profile

    def inspect(model, probe, **kwargs):
        seen.append(probe.tolist())
        return original(model, probe, **kwargs)

    monkeypatch.setattr(fit.npf, "extract_profile", inspect)
    _run(tmp_path, monkeypatch, [ck], ["--probe-bin", str(stream)])
    assert seen == [[values[:8].tolist(), values[4:].tolist()]]


def test_summary_refuses_to_pool_vocabulary_changes(tmp_path):
    for step, digest in enumerate(("a" * 64, "b" * 64)):
        (tmp_path / f"step_{step}.json").write_text(json.dumps({"step": step, "tokenizer_sha256": digest}))
    with pytest.raises(ValueError, match="different tokenizers"):
        fit.summarize(tmp_path, 2)

def test_summary_refuses_different_probe_tokens(tmp_path):
    for step, digest in enumerate(("a" * 64, "b" * 64)):
        (tmp_path / f"step_{step}.json").write_text(json.dumps({"step": step, "probe_sha256": digest}))
    with pytest.raises(ValueError, match="different probe tokens"):
        fit.summarize(tmp_path, 2)

def test_induction_excludes_all_reserved_backend_tokens(tmp_path, monkeypatch):
    from kotodama.eval.induction import resolve_special_ids
    ck, cfg = _model(tmp_path)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: pytest.fail("wrong tokenizer"))
    assert resolve_special_ids(cfg) == ([0, 1], 1)
    Path(cfg.tokenizer).write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        resolve_special_ids(cfg)


def test_base_server_uses_recorded_tokenizer_and_stop_id(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from kotodama.serve import server
    import types
    for name in server.load_model.__code__.co_names:
        value = getattr(server, name, None)
        if hasattr(server, name) and not callable(value) and not isinstance(value, types.ModuleType):
            monkeypatch.setattr(server, name, value)
    ck, cfg = _model(tmp_path)
    monkeypatch.setitem(server.MODEL_CONFIGS, "smoke", {**presets.shape("smoke"), "attn_impl": "sdpa"})
    monkeypatch.setattr(server, "_attn_res_override", "off")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: pytest.fail("wrong tokenizer"))
    model, tok = server.load_model(str(ck), model_size="smoke", engine="reference", device="cpu")
    assert model.config.tokenizer_sha256 == cfg.tokenizer_sha256
    assert server._stop_token_ids == {1}
    assert tok.encode("east west", add_special_tokens=False) == [2, 3]
    with pytest.raises(ValueError, match="ChatML"):
        server.load_model(str(ck), model_size="smoke", engine="reference", mode="chat", device="cpu")


def test_evenly_spaced_probes_keep_each_window_in_one_chunk(tmp_path):
    from kotodama.data.provenance import Provenance, provenance_path

    path = tmp_path / "data.bin"
    values = np.repeat(np.arange(1, 7, dtype=np.uint16), 8)
    values.tofile(path)
    args = argparse.Namespace(seq_len=4, probe_bin=str(path), probe_seqs=4)
    assert any(len(set(row)) > 1 for row in matrix.token_bin_sequences(str(path), 4, 4))
    Provenance(["source"], [6], 8, 42).save(provenance_path(path))
    chosen = matrix.token_bin_sequences(str(path), 4, 4)
    assert len(chosen) == 4 and all(len(set(row)) == 1 for row in chosen)
    assert chosen == fit.npf._probe(args, "cpu").tolist()
    assert chosen[0] == [1] * 4 and chosen[-1] == [6] * 4
    with pytest.raises(ValueError, match="shuffled"):
        matrix.token_bin_sequences(str(path), 16, 2)
    args.seq_len = 16
    with pytest.raises(ValueError, match="shuffled"):
        fit.npf._probe(args, "cpu")
