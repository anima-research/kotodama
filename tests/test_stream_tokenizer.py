"""The model, all supplied streams, substitution and the decoder agree on a tokenizer file."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from kotodama.data.curation import assemble, tokenize
from kotodama.data.curation.chunks import ChunkWriter
from kotodama.data.dataset import TokenizedDataset
from kotodama.data.provenance import provenance_path, stream_policy
from kotodama.data.stream import inspect_stream, remix
from kotodama.training import train


def _file(path: Path, swap=False):
    tokens = ["<|endoftext|>", "[UNK]", *(["sea", "sky"] if swap else ["sky", "sea"])]
    backend = Tokenizer(models.WordLevel(vocab={word: i for i, word in enumerate(tokens)}, unk_token="[UNK]"))
    backend.add_special_tokens(tokens[:2])
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.save(str(path))
    return str(path)


def _build(parent, name):
    documents = parent / "docs"
    bins = parent / "bins"
    with ChunkWriter(documents / "test.0000.jsonl") as w:
        for text in ("sky sea sky", "sea sea sky", "sky sky sea", "sea sky sea"):
            w.write(text, {})
    tokenize.tokenize_dir(documents, bins, name, workers=0)
    parts, tok, eos = assemble.plan_from_dir(bins, 4, 11)
    path = parent / "train.bin"
    assemble.build(parts, path, 4, 11, tok, eos)
    return bins / "test.bin", path


def _args(monkeypatch, file, data_path, *flags):
    args = ["train", "--model_size", "smoke", "--sequence_length", "4", "--data_path", str(data_path), *flags]
    if file:
        args.extend(["--tokenizer", str(file)])
    monkeypatch.setattr(sys, "argv", args)
    ns = train.parse_args()
    return ns, train.build_model_config(ns)


def test_file_identity_survives_the_full_pipeline_and_path_relocation(tmp_path, monkeypatch):
    file = _file(tmp_path / "sky.json")
    digest = hashlib.sha256(Path(file).read_bytes()).hexdigest()
    source, data = _build(tmp_path, file)
    new = tmp_path / "remixed.bin"
    remix(data, new, [], {}, {}, 171)
    moved = tmp_path / "moved.json"
    Path(file).rename(moved)
    for p in (source, data, new):
        assert stream_policy(p).file_sha256 == digest
        assert inspect_stream(p)["tokenizer_file_sha256"] == digest
        assert inspect_stream(p)["documents"] == 4
        ds = TokenizedDataset(p, 4, doc_masking=True, eos_id=None)
        assert ds.eos_id == 0
        train.validate_stream_tokenizers(*_args(monkeypatch, moved, p))
    assert np.fromfile(source, dtype=np.uint16)[:4].tolist() == [2, 3, 2, 0]


@pytest.mark.parametrize("which", ["data", "mix", "eval", "replacement"])
def test_a_different_tokenizer_of_the_same_size_is_rejected(tmp_path, monkeypatch, which):
    file = _file(tmp_path / "sky.json")
    swapped = _file(tmp_path / "sea.json", True)
    _, original = _build(tmp_path / "x", file)
    _, other = _build(tmp_path / "y", swapped)
    extra = {"data": [], "mix": ["--mix_data_path", str(other), "--mix_fraction", ".1"],
             "eval": ["--eval_data_path", str(other)], "replacement": ["--substitute_source", f"test={other}"]}
    args, cfg = _args(monkeypatch, file, other if which == "data" else original, *extra[which],
                      "--allow_unpinned_streams")
    assert cfg.vocab_size == 4 and np.fromfile(other, dtype=np.uint16).max() < cfg.vocab_size
    with pytest.raises(ValueError, match="tokenizer"):
        train.validate_stream_tokenizers(args, cfg)


def test_explicit_json_needs_a_pin_but_an_unlabelled_legacy_run_remains_possible(tmp_path, monkeypatch, caplog):
    file = _file(tmp_path / "v.json")
    x = tmp_path / "legacy.bin"
    np.array([2, 3, 2, 0], dtype=np.uint16).tofile(x)
    train.validate_stream_tokenizers(*_args(monkeypatch, None, x))
    with pytest.raises(ValueError, match="unpinned"):
        train.validate_stream_tokenizers(*_args(monkeypatch, file, x))
    train.validate_stream_tokenizers(*_args(monkeypatch, file, x, "--allow_unpinned_streams"))
    assert "unpinned" in caplog.text.lower()
    x.with_name(x.name + ".json").write_text(json.dumps({"tokens": 4, "tokenizer": "other-vocabulary", "eos_id": 0}))
    with pytest.raises(ValueError, match="tokenizer"):
        train.validate_stream_tokenizers(*_args(monkeypatch, file, x, "--allow_unpinned_streams"))


def test_changed_local_file_cannot_relabel_existing_tokens(tmp_path, monkeypatch):
    file = _file(tmp_path / "v.json")
    source, data = _build(tmp_path, file)
    args, cfg = _args(monkeypatch, file, data)
    _file(Path(file), True)
    with pytest.raises(ValueError, match="digest"):
        train.validate_stream_tokenizers(args, cfg)
    with pytest.raises(ValueError, match="tokenizer"):
        train.validate_stream_tokenizers(*_args(monkeypatch, file, source))
    with pytest.raises(ValueError, match="tokenizer"):
        train.validate_stream_tokenizers(*_args(monkeypatch, None, data))


def test_sidecar_change_fails_before_loading_and_data_change_fails_inspection(tmp_path):
    file = _file(tmp_path / "v.json")
    source, _ = _build(tmp_path, file)
    first = source.read_bytes()
    source.write_bytes(first[::-1])
    with pytest.raises(ValueError, match="digest"):
        inspect_stream(source)
    source.write_bytes(first)
    meta = source.with_name(source.name + ".json")
    bad = json.loads(meta.read_text())
    bad["tokenizer_file_sha256"] = "0" * 64
    meta.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="sidecar"):
        stream_policy(source)


def test_incomplete_provenance_cannot_authorize_a_tokenizer(tmp_path):
    file = _file(tmp_path / "v.json")
    _, data = _build(tmp_path, file)
    prov = provenance_path(data)
    info = json.loads(prov.read_text())
    info["sources"].append("other")
    info["chunks_per_source"].append(0)
    info["selection"]["other"] = {}
    prov.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="tokenizer"):
        stream_policy(data)


def test_the_loader_does_not_invent_an_eos_for_an_incompatible_file(tmp_path):
    from kotodama import presets

    v = Tokenizer(models.WordLevel(vocab={"sky": 0, "[UNK]": 1}, unk_token="[UNK]"))
    path = tmp_path / "missing.json"
    v.save(str(path))
    with pytest.raises(ValueError, match="endoftext"):
        presets.load_tokenizer(str(path))

def test_allowing_missing_metadata_does_not_waive_an_explicit_eos(tmp_path, monkeypatch):
    file = _file(tmp_path / "v.json")
    stream = tmp_path / "legacy.bin"
    np.array([2, 3, 2, 1], dtype=np.uint16).tofile(stream)
    (tmp_path / "legacy.bin.json").write_text(json.dumps({"tokens": 4, "eos_id": 1}))
    args, cfg = _args(monkeypatch, file, stream, "--allow_unpinned_streams")
    with pytest.raises(ValueError, match="EOS"):
        train.validate_stream_tokenizers(args, cfg)
