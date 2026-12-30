"""A resumed curation pipeline must match the same selection rebuilt from scratch."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from kotodama.data import stream as S
from kotodama.data.curation import assemble as A
from kotodama.data.curation import dedup as D
from kotodama.data.curation import ingest as I
from kotodama.data.curation import tokenize as T
from kotodama.data.curation.chunks import ChunkWriter, discover_chunks, iter_records
from kotodama.data.curation.sources import SourceSpec
from kotodama.data.dataset import MixedTokenDataset, TokenizedDataset
from kotodama.data.provenance import Provenance, ProvenanceError, load_labels


class Letters:
    name_or_path = "letters"
    eos_token_id = 0

    def __init__(self, offset: int = 0):
        self.offset = offset

    def __len__(self):
        return 256

    def __call__(self, texts, **options):
        assert options == {"add_special_tokens": False, "split_special_tokens": True}
        return {"input_ids": [[ord(x) + self.offset for x in text] for text in texts]}


def write(root: Path, name: str, docs: list[str], index: int = 0) -> Path:
    path = root / f"{name}.{index:04d}.jsonl"
    with ChunkWriter(path) as writer:
        for doc in docs:
            writer.write(doc, {})
    return path


def descriptions(root: Path) -> dict[str, list[str]]:
    return {s: [r.text for chunk in chunks for r in iter_records(chunk)]
            for s, chunks in discover_chunks(root).items()}


def assemble(directory: Path, out: Path, seed: int = 42, drop: str = "") -> bytes:
    parts, tok, eos = A.plan_from_dir(directory, 4, seed, {drop: A.Selection(weight=0)} if drop else None)
    A.build([p for p in parts if len(p.chunks)], out, 4, seed, tok, eos)
    return out.read_bytes()


def pipeline(raw: Path, root: Path, priority=None):
    D.dedup(raw, root / "dedup", mode="exact", priority=priority, workers=0)
    T.tokenize_dir(root / "dedup", root / "bin", Letters(), workers=0)
    data = assemble(root / "bin", root / "train.bin")
    return data, load_labels(root / "train.bin").counts()


def test_priority_change_matches_clean_build(tmp_path):
    raw = tmp_path / "raw"
    stage = tmp_path / "stage"
    write(raw, "web", ["ONE", "TWO"])
    pipeline(raw, stage)
    write(raw, "wiki", ["ONE"])
    actual = pipeline(raw, stage, {"wiki": 7})
    expected = pipeline(raw, tmp_path / "new", {"wiki": 7})
    assert descriptions(stage / "dedup") == {"web": ["TWO"], "wiki": ["ONE"]}
    assert expected[1] == {"web": 1, "wiki": 1}
    assert actual == expected


def test_removed_chunks_and_sources_stay_retired(tmp_path):
    raw = tmp_path / "raw"
    stage = tmp_path / "stage"
    write(raw, "web", ["ONE"])
    later = write(raw, "web", ["TWO"], 1)
    other = write(raw, "books", ["CAT"])
    pipeline(raw, stage)
    later.unlink()
    other.unlink()
    actual = pipeline(raw, stage)
    assert actual == pipeline(raw, tmp_path / "fresh")
    assert descriptions(stage / "dedup") == {"web": ["ONE"]}
    assert (stage / "dedup" / later.name).exists()
    assert (stage / "bin/books.bin").exists()


def test_same_size_same_time_and_reverted_shard(tmp_path):
    raw, dedup = tmp_path / "raw", tmp_path / "dedup"
    p = write(raw, "code", ["AAA", "AAA"])
    stamp = p.stat()
    assert D.dedup(raw, dedup, mode="exact", workers=0)["removed"] == 1
    p = write(raw, "code", ["AAA", "BBB"])
    assert p.stat().st_size == stamp.st_size
    os.utime(p, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert D.dedup(raw, dedup, mode="exact", workers=0)["removed"] == 0
    shard = next((dedup / "dedup_index").glob("*.shard"))
    shard.write_bytes(bytes(shard.stat().st_size))
    assert D.dedup(raw, dedup, mode="exact", workers=0)["removed"] == 0
    assert descriptions(dedup) == {"code": ["AAA", "BBB"]}


def test_empty_signed_batch(tmp_path):
    write(tmp_path / "raw", "empty", [])
    summary = D.dedup(tmp_path / "raw", tmp_path / "dedup", workers=0)
    assert summary["total_docs"] == summary["removed"] == 0
    assert descriptions(tmp_path / "dedup") == {"empty": []}


def test_dedup_interruption_does_not_feed_tokenizer(tmp_path, monkeypatch):
    raw, dedup = tmp_path / "raw", tmp_path / "dedup"
    write(raw, "web", ["ONE"])
    D.dedup(raw, dedup, mode="exact", workers=0)
    write(raw, "web", ["TWO"])
    with monkeypatch.context() as ctx:
        ctx.setattr(D, "write_chunk", lambda *args: (_ for _ in ()).throw(OSError("interrupted")))
        with pytest.raises(OSError):
            D.dedup(raw, dedup, mode="exact", workers=0)
    with pytest.raises(ValueError, match="incomplete"):
        T.tokenize_dir(dedup, tmp_path / "bin", Letters(), workers=0)
    D.dedup(raw, dedup, mode="exact", workers=0)
    assert descriptions(dedup) == {"web": ["TWO"]}


@pytest.mark.parametrize("damage", ["tokenizer", "eos", "missing", "short", "substituted", "broken_sidecar"])
def test_tokenization_cache_tracks_meaning_and_storage(tmp_path, damage):
    inp, out = tmp_path / "in", tmp_path / "out"
    write(inp, "web", ["ABC", "DEF"])
    T.tokenize_dir(inp, out, Letters(), workers=0)
    data = out / "web.bin"
    if damage == "missing":
        data.unlink()
    elif damage == "short":
        data.write_bytes(data.read_bytes()[:-2])
    elif damage == "substituted":
        data.write_bytes(bytes(data.stat().st_size))
    elif damage == "broken_sidecar":
        (out / "web.bin.json").write_text("{")
    tokenizer = Letters(int(damage == "tokenizer"))
    eos = 7 if damage == "eos" else 0
    T.tokenize_dir(inp, out, tokenizer, workers=0, eos_id=eos)
    T.tokenize_dir(inp, tmp_path / "new", tokenizer, workers=0, eos_id=eos)
    assert data.read_bytes() == (tmp_path / "new/web.bin").read_bytes()
    assert json.loads((out / "web.bin.json").read_text())["eos_id"] == eos


def test_interrupted_tokenization_requires_repair(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    write(inp, "web", ["ONE"])
    T.tokenize_dir(inp, out, Letters(), workers=0)
    write(inp, "web", ["TWO"])
    with (
        patch.object(T, "tokenize_chunk", side_effect=OSError("interruption")),
        pytest.raises(OSError),
    ):
        T.tokenize_dir(inp, out, Letters(), workers=0, force=True)
    with pytest.raises(ValueError, match="incomplete"):
        A.plan_from_dir(out, 4, 42)
    T.tokenize_dir(inp, out, Letters(), workers=0)
    assert np.fromfile(out / "web.bin", dtype=np.uint16).tolist() == [84, 87, 79, 0]


def test_aggregate_never_returns_as_source(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    write(inp, "web", ["ONE"])
    write(inp, "wiki", ["TWO"])
    T.tokenize_dir(inp, out, Letters(), workers=0)
    assemble(out, out / "train.bin")
    data = assemble(out, out / "train.bin", drop="web")
    assert np.frombuffer(data, dtype=np.uint16).tolist() == [84, 87, 79, 0]
    assert load_labels(out / "train.bin").counts() == {"wiki": 1}


def test_legacy_directory_omits_prior_aggregate(tmp_path):
    directory = tmp_path / "legacy"
    directory.mkdir()
    np.arange(12, dtype=np.uint16).tofile(directory / "input.bin")
    out = directory / "aggregate.bin"
    first = assemble(directory, out)
    assert assemble(directory, out) == first
    assert load_labels(out).counts() == {"input": 3}


def test_build_cannot_overwrite_input(tmp_path):
    path = tmp_path / "web.bin"
    np.arange(16, dtype=np.uint16).tofile(path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="input"):
        assemble(tmp_path, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("partial", [0, 1, 5])
def test_partial_writes(tmp_path, partial):
    src, out = tmp_path / "in", tmp_path / "train.bin"
    src.mkdir()
    np.arange(1, 17, dtype=np.uint16).tofile(src / "src.bin")
    reference = assemble(src, tmp_path / "ref.bin")
    real = os.pwrite
    with patch.object(A.os, "pwrite", lambda fd, buf, offset: real(fd, buf[:partial], offset)):
        if partial:
            assert assemble(src, out) == reference
        else:
            with pytest.raises(OSError):
                assemble(src, out)
            assert not out.exists()


def test_failed_sidecar_preserves_old_pair(tmp_path):
    src, out = tmp_path / "in", tmp_path / "train.bin"
    src.mkdir()
    np.arange(1, 81, dtype=np.uint16).tofile(src / "src.bin")
    first = assemble(src, out)
    assert first != assemble(src, tmp_path / "expected.bin", seed=0)
    with (
        patch.object(Provenance, "save", side_effect=OSError("no space")),
        pytest.raises(OSError),
    ):
        assemble(src, out, seed=0)
    assert out.read_bytes() == first and load_labels(out).provenance.seed == 42


def test_published_stream_preserves_document_boundaries(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    write(inp, "web", ["ABC", "DEF"])
    T.tokenize_dir(inp, out, Letters(), workers=0, eos_id=7)
    p = tmp_path / "train.bin"
    parts, tok, eos = A.plan_from_dir(out, 8, 42)
    A.build(parts, p, 8, 42, tok, eos)
    for stream in (p, out / "web.bin"):
        with pytest.raises(ValueError, match="EOS"):
            TokenizedDataset(stream, 8, doc_masking=True)
        ds = TokenizedDataset(stream, 8, doc_masking=True, eos_id=None)
        assert ds.eos_id == 7
        assert next(iter(ds)).cu_seqlens.tolist() == [0, 4, 8]
        with pytest.raises(ValueError, match="EOS"):
            TokenizedDataset(stream, 8, doc_masking=True, eos_id=0)
    plain = tmp_path / "plain.bin"
    np.arange(8, dtype=np.uint16).tofile(plain)
    assert TokenizedDataset(plain, 8).eos_id == TokenizedDataset(plain, 8, eos_id=None).eos_id == 0
    with pytest.raises(ValueError, match="EOS"):
        MixedTokenDataset(ds, TokenizedDataset(plain, 8, doc_masking=True), fraction=0.1)


def test_local_ingest_distinguishes_changed_content_and_recipe(tmp_path):
    raw = tmp_path / "docs.jsonl"
    sentence = "A little boat crossed the river to visit its friends in the next village. " * 3
    raw.write_text(json.dumps({"text": sentence + "a"}) + "\n")
    spec = SourceSpec("samples", adapter="local", dataset=str(raw))
    out = tmp_path / "out"
    I.ingest(spec, out, workers=0)
    raw.write_text(json.dumps({"text": sentence + "b"}) + "\n")
    with pytest.raises(ValueError, match="force"):
        I.ingest(spec, out, workers=0)
    I.ingest(spec, out, workers=0, force=True)
    assert descriptions(out)["samples"][0].endswith("b")
    with pytest.raises(ValueError, match="force"):
        I.ingest(spec.with_overrides(scrub_pii=True), out, workers=0)


def small_fast_tokenizer(swap: bool = False):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    words = ["two", "one"] if swap else ["one", "two"]
    vocab = {word: i for i, word in enumerate(["[END]", "[OTHER]", *words])}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[OTHER]"))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[END]", unk_token="[OTHER]")


def test_fast_backend_reuse_and_equal_size_id_changes(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    write(inp, "web", ["one two one"])
    write(inp, "wiki", ["two one two"])
    tok = small_fast_tokenizer()
    T.tokenize_dir(inp, out, tok, workers=0, sources=["web"])
    T.tokenize_dir(inp, out, tok, workers=0, sources=["wiki"])
    with patch.object(T, "tokenize_chunk", side_effect=AssertionError("cache miss")):
        T.tokenize_dir(inp, out, small_fast_tokenizer(), workers=0)
    old = assemble(out, tmp_path / "original.bin")
    changed = small_fast_tokenizer(swap=True)
    assert len(changed) == len(tok)
    with pytest.raises(ValueError, match="subset"):
        T.tokenize_dir(inp, out, changed, sources=["wiki"], workers=0)
    T.tokenize_dir(inp, out, changed, workers=0)
    new = assemble(out, tmp_path / "new.bin")
    assert old != new
    assert np.fromfile(out / "web.bin", dtype=np.uint16).tolist() == [3, 2, 3, 0]
    (out / "web.bin").write_bytes(bytes(8))
    with pytest.raises(ValueError, match="manifest"):
        A.plan_from_dir(out, 4, 42)
    T.tokenize_dir(inp, out, changed, workers=0)
    assert assemble(out, tmp_path / "rebuilt.bin") == new


def test_literal_eos_id_is_not_an_extra_boundary(tmp_path):
    write(tmp_path / "in", "a", ["ABC"])
    with pytest.raises(ValueError, match="EOS"):
        T.tokenize_dir(tmp_path / "in", tmp_path / "out", Letters(), workers=0, eos_id=ord("A"))


def test_failure_between_renames_blocks_old_labels_and_loader(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    np.arange(1, 17, dtype=np.uint16).tofile(source / "web.bin")
    out = tmp_path / "train.bin"
    assemble(source, out)
    real = Path.replace

    def stop_before_metadata(path, target):
        if target == out.with_suffix(".provenance.json"):
            raise OSError("publish interrupted")
        return real(path, target)

    with (
        patch.object(Path, "replace", stop_before_metadata),
        pytest.raises(OSError, match="interrupted"),
    ):
        assemble(source, out, seed=4)
    with pytest.raises(ValueError, match="incomplete"):
        load_labels(out)
    with pytest.raises(ValueError, match="incomplete"):
        TokenizedDataset(out, 4)
    assert assemble(source, out, seed=4) == assemble(source, tmp_path / "ref.bin", seed=4)


def test_integrity_scan_catches_equal_length_replacement(tmp_path):
    src, dst = tmp_path / "in", tmp_path / "train.bin"
    src.mkdir()
    np.arange(1, 17, dtype=np.uint16).tofile(src / "x.bin")
    old = assemble(src, dst)
    info = S.inspect_stream(dst)
    assert len(info["stream_sha256"]) == 64
    assert info["stream_sha256"] == load_labels(dst).provenance.stream_sha256
    dst.write_bytes(old[::-1])
    with pytest.raises(ProvenanceError, match="digest"):
        S.inspect_stream(dst)
    with pytest.raises(ProvenanceError, match="digest"):
        S.remix(dst, tmp_path / "copy.bin", [], {}, {}, 42)


def test_ingest_error_leaves_a_visible_hole(tmp_path):
    raw = tmp_path / "input.jsonl"
    raw.write_text(json.dumps({"text": "Visit the waterfall on the other side of the village. " * 4}) + "\n")
    spec = SourceSpec("water", adapter="local", dataset=str(raw))
    out = tmp_path / "clean"
    with (
        patch.object(I, "process_batch", side_effect=OSError("interruption")),
        pytest.raises(OSError),
    ):
        I.ingest(spec, out, workers=0)
    with pytest.raises(ValueError, match="incomplete"):
        discover_chunks(out)
    I.ingest(spec, out, workers=0)
    assert len(descriptions(out)["water"]) == 1


def test_legacy_malformed_size_and_swapped_token_counts(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    p = src / "x.bin"
    p.write_bytes(bytes(9))
    with pytest.raises(ValueError):
        A.plan_from_dir(src, 4, 42)
    with pytest.raises(ValueError):
        TokenizedDataset(p, 4)
    p.write_bytes(bytes(8))
    (src / "x.bin.json").write_text(json.dumps({"tokens": 6, "eos_id": 0}))
    with pytest.raises(ValueError):
        A.plan_from_dir(src, 4, 42)
    with pytest.raises(ValueError):
        TokenizedDataset(p, 4)


def test_missing_or_substituted_published_chunks_are_not_new_input(tmp_path):
    raw = tmp_path / "input.jsonl"
    raw.write_text(json.dumps({"text": "A star was visible through the window after sunset. " * 4}) + "\n")
    spec = SourceSpec("stars", adapter="local", dataset=str(raw))
    cleaned = tmp_path / "clean"
    filtered = tmp_path / "dedup"
    I.ingest(spec, cleaned, workers=0)
    D.dedup(cleaned, filtered, mode="exact", workers=0)
    name = "stars.0000.jsonl"
    original = (cleaned / name).read_bytes()
    assert b"star" in original
    (cleaned / name).write_bytes(original.replace(b"star", b"boat"))
    with pytest.raises(ValueError, match="published"):
        D.dedup(cleaned, filtered, mode="exact", workers=0)
    (cleaned / name).unlink()
    with pytest.raises(ValueError, match="published"):
        discover_chunks(cleaned)
    (filtered / name).write_bytes(original.replace(b"star", b"boat"))
    with pytest.raises(ValueError, match="published"):
        T.tokenize_dir(filtered, tmp_path / "tok", Letters(), workers=0)


def test_mixed_sources_require_a_compatible_backend_even_after_remix(tmp_path):
    write(tmp_path / "in", "web", ["one two one"])
    for i in range(2):
        bins = tmp_path / f"tok{i}"
        T.tokenize_dir(tmp_path / "in", bins, small_fast_tokenizer(bool(i)), workers=0)
        assemble(bins, tmp_path / f"data{i}.bin")
    first = tmp_path / "data0.bin"
    second = tmp_path / "data1.bin"
    remix = tmp_path / "remix.bin"
    S.remix(first, remix, [], {}, {}, 7)
    a = TokenizedDataset(first, 4)
    b = TokenizedDataset(second, 4)
    c = TokenizedDataset(remix, 4)
    MixedTokenDataset(a, c, fraction=.1)
    for lhs in (a, c, TokenizedDataset(tmp_path / "tok0/web.bin", 4)):
        with pytest.raises(ValueError, match="tokenizer"):
            MixedTokenDataset(lhs, b, fraction=.1)


def test_content_guard_skips_verified_fast_inputs_but_refreshes_changed_chunks(tmp_path):
    source = tmp_path / "in"
    out = tmp_path / "out"
    write(source, "web", ["one one two"])
    tok = small_fast_tokenizer()
    T.tokenize_dir(source, out, tok, workers=0)
    before = (out / "web.bin").read_bytes()
    write(source, "web", ["one two two"])
    T.tokenize_dir(source, out, tok, workers=0)
    assert (out / "web.bin").read_bytes() != before
    assert np.fromfile(out / "web.bin", dtype=np.uint16).tolist() == [2, 3, 3, 0]


def test_tokenization_cache_allows_absent_file_digest_for_named_tokenizer(tmp_path):
    from kotodama.data.curation import manifest

    inp, out = tmp_path / "in", tmp_path / "out"
    for source in ("books", "code"):
        write(inp, source, ["one two one"])
    T.tokenize_dir(inp, out, small_fast_tokenizer(), workers=0)
    path = out / manifest.TOKENIZED
    record = json.loads(path.read_text())
    for name, entry in record["sources"].items():
        policy = entry["inputs"]["policy"]
        assert policy.pop("tokenizer_file_sha256", None) is None
        side = out / f"{name}.bin.json"
        old = json.loads(side.read_text())
        old.pop("tokenizer_file_sha256", None)
        side.write_text(json.dumps(old))
        entry["sidecar_sha256"] = manifest.content(side)
    path.write_text(json.dumps(record))
    before = path.read_bytes()
    with patch.object(T, "tokenize_chunk", side_effect=AssertionError("cache miss")):
        assert set(T.tokenize_dir(inp, out, small_fast_tokenizer(), sources=["code"], workers=0)) == {"code"}
        assert set(T.tokenize_dir(inp, out, small_fast_tokenizer(), workers=0)) == {"books", "code"}
    assert path.read_bytes() == before
    A.plan_from_dir(out, 4, 42)
    record["sources"]["books"]["inputs"]["policy"]["tokenizer_file_sha256"] = "1" * 64
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="subset"):
        T.tokenize_dir(inp, out, small_fast_tokenizer(), sources=["code"], workers=0)
