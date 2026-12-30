"""Tokenize chunked JSONL into one uint16 token stream per source.

    python -m kotodama.data.curation.tokenize --in_dir <deduped> --out_dir <tokenized> [--workers N]

Every chunk is tokenized in a worker process (one tokenizer per process), each
document followed by the tokenizer's EOS id, which is how
``kotodama.data.dataset.TokenizedDataset`` finds document boundaries. A source's
chunk outputs are then concatenated in chunk order into ``<source>.bin``, so the
result does not depend on the number of workers. ``<source>.bin.json`` records
the token and document counts, the tokenizer and the EOS id; the assembler
refuses to mix sources whose tokenizers or EOS ids differ. The manifest binds
each stream to its input chunks, tokenizer backend and encoding policy. The
cache requires content matches, including output bytes and the sidecar. An
opaque tokenizer runs again. Equal output can reuse the original file.

The tokenizer defaults to ``kotodama.presets.TOKENIZER_NAME``. A tokenizer whose
vocabulary does not fit in uint16 is refused before any work starts.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from kotodama.data.curation.chunks import chunk_digests, discover_chunks, iter_records
from kotodama.data.curation.manifest import (
    TOKENIZED,
    content,
    fingerprint,
    pending_path,
    publish,
    token_sources,
)
from kotodama.data.provenance import provenance_path
from kotodama.presets import TOKENIZER_NAME, load_tokenizer, tokenizer_file

logger = logging.getLogger(__name__)

UINT16_LIMIT = 1 << 16


class BatchTokenizer(Protocol):
    """The slice of a Hugging Face tokenizer this stage uses."""

    eos_token_id: int | None

    def __call__(self, texts: list[str], add_special_tokens: bool = ..., split_special_tokens: bool = ...) -> Any: ...

    def __len__(self) -> int: ...


@dataclass
class SourceTokens:
    """The sidecar ``<source>.bin.json``."""

    source: str
    tokens: int
    docs: int
    chunks: int
    tokenizer: str
    eos_id: int
    vocab_size: int
    dtype: str = "uint16"
    tokenizer_file_sha256: str | None = None
    stream_sha256: str | None = None


_TOK: BatchTokenizer | None = None


def backend_fingerprint(tok: BatchTokenizer) -> str | None:
    """Pin vocabulary, merges, normalization and splitting rules for a serializable fast tokenizer."""
    backend = getattr(tok, "backend_tokenizer", None)
    if not callable(getattr(backend, "to_str", None)):
        return None
    return fingerprint([backend.to_str(), version("tokenizers"), version("transformers"),
                        type(tok).__module__, type(tok).__qualname__])


def _init_worker(tokenizer: str | BatchTokenizer, expected: str | None = None) -> None:
    global _TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"   # the process pool is the parallelism
    _TOK = load_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    if expected is not None and backend_fingerprint(_TOK) != expected:
        raise ValueError("The worker loaded a different tokenizer backend")


def encode_texts(tok: BatchTokenizer, texts: list[str], eos_id: int) -> np.ndarray:
    """Token ids of ``texts`` as one uint16 array, each document followed by ``eos_id``.

    Text that spells a special token (``<|endoftext|>`` in a code string, ``<filename>`` in a usage line) is encoded
    as ordinary text (``split_special_tokens``): only the EOS this function appends marks a document boundary.
    """
    ids = tok(texts, add_special_tokens=False, split_special_tokens=True)["input_ids"]
    if len(ids) != len(texts):
        raise ValueError("Tokenizer returned a different number of documents")
    if not 0 <= eos_id < UINT16_LIMIT:
        raise ValueError(f"EOS id out of uint16 range: {eos_id}")
    parts: list[np.ndarray] = []
    eos = np.array([eos_id], dtype=np.uint16)
    for doc in ids:
        if not doc:
            continue
        arr = np.asarray(doc, dtype=np.int64)
        if arr.min() < 0 or arr.max() >= UINT16_LIMIT:
            raise ValueError(f"token id out of uint16 range ({arr.min()}..{arr.max()})")
        if np.any(arr == eos_id):
            raise ValueError(f"Document content produced the reserved EOS id {eos_id}")
        parts.append(arr.astype(np.uint16))
        parts.append(eos)
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.uint16)


def tokenize_chunk(chunk: Path, out: Path, eos_id: int, batch_docs: int = 512) -> tuple[int, int]:
    """Tokenize one chunk into ``out`` (a raw uint16 file); returns (tokens, documents).

    Runs in a worker after ``_init_worker`` (or in-process after it is called directly).
    """
    if _TOK is None:
        raise RuntimeError("tokenizer not initialized in this process")
    tokens = docs = 0
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        batch: list[str] = []
        for rec in iter_records(chunk):
            batch.append(rec.text)
            if len(batch) >= batch_docs:
                arr = encode_texts(_TOK, batch, eos_id)
                f.write(arr.tobytes())
                tokens, docs, batch = tokens + len(arr), docs + int(np.count_nonzero(arr == eos_id)), []
        if batch:
            arr = encode_texts(_TOK, batch, eos_id)
            f.write(arr.tobytes())
            tokens, docs = tokens + len(arr), docs + int(np.count_nonzero(arr == eos_id))
    tmp.replace(out)
    return tokens, docs


def tokenize_dir(in_dir: Path, out_dir: Path, tokenizer: str | BatchTokenizer = TOKENIZER_NAME,
                 sources: list[str] | None = None, workers: int = 8, batch_docs: int = 512,
                 force: bool = False, eos_id: int | None = None) -> dict[str, SourceTokens]:
    """Tokenize every source (or ``sources``) of ``in_dir`` into ``out_dir``; returns each source's sidecar.

    ``tokenizer`` is a Hugging Face id, a local tokenizer JSON path or a tokenizer object.
    ``workers=0`` tokenizes in this process. ``eos_id``
    defaults to the tokenizer's. Raises ValueError for a tokenizer without an EOS
    id or with a vocabulary beyond uint16, and FileNotFoundError for a missing source.
    """
    file_hash = (tokenizer_file(tokenizer)[1]
                 if isinstance(tokenizer, str) and tokenizer.endswith(".json") else None)
    tok = load_tokenizer(tokenizer) if isinstance(tokenizer, str) else tokenizer
    if file_hash is not None:
        tokenizer_file(str(tokenizer), file_hash)
    tok_name = tokenizer if isinstance(tokenizer, str) else str(
        getattr(tokenizer, "name_or_path", None) or type(tokenizer).__name__)
    vocab = len(tok)
    if vocab > UINT16_LIMIT:
        raise ValueError(f"tokenizer vocabulary {vocab} does not fit the uint16 stream format")
    eos = eos_id if eos_id is not None else tok.eos_token_id
    if eos is None:
        raise ValueError("tokenizer has no EOS id; pass eos_id")
    if not 0 <= eos < vocab:
        raise ValueError(f"EOS id {eos} outside the tokenizer vocabulary")
    backend = backend_fingerprint(tok)
    policy = {"tokenizer": tok_name, "backend": backend, "vocab_size": vocab, "tokenizer_file_sha256": file_hash,
              "eos_id": int(eos), "add_special_tokens": False, "split_special_tokens": True}

    by_source = discover_chunks(in_dir)
    if sources:
        missing = set(sources) - set(by_source)
        if missing:
            raise FileNotFoundError(f"no chunks for {sorted(missing)} in {in_dir}")

    if not by_source:
        raise FileNotFoundError(f"no chunk files in {in_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    target = out_dir / TOKENIZED
    if pending_path(target).exists():
        if sources:
            raise ValueError("The tokenization stage is incomplete. Rerun all sources to restore the manifest.")
        prior = {}
    else:
        prior = token_sources(out_dir) or {}
    verified = chunk_digests(by_source)
    selected = set(sources or by_source)
    entries: dict[str, dict[str, Any]] = {}
    results: dict[str, SourceTokens] = {}
    todo: dict[str, list[Path]] = {}
    for s, chunks in by_source.items():
        if s not in selected and s not in prior:
            continue
        out, side = out_dir / f"{s}.bin", out_dir / f"{s}.bin.json"
        if provenance_path(out).exists():
            raise ValueError(f"{out} is an assembled stream. Choose a separate output directory.")
        inputs = {cp.name: verified[cp.name] for cp in chunks}
        expected = {"policy": policy, "chunks": inputs}
        old = prior.get(s, {})
        cached = old.get("inputs")
        if isinstance(cached, dict) and isinstance(cached.get("policy"), dict):
            # A named encoder has no file identity. Both an absent key and null express that.
            cached = {**cached, "policy": {"tokenizer_file_sha256": None, **cached["policy"]}}
        matches = (cached == expected and out.is_file() and side.is_file()
                   and old.get("sidecar_sha256") == content(side) and old.get("stream_sha256") == content(out))
        if s not in selected:
            if not matches or backend is None:
                raise ValueError(f"Source {s} cannot be verified. Rerun tokenization without a source subset.")
            entries[s] = old
        elif matches and backend is not None and not force:
            entries[s] = old
            results[s] = SourceTokens(**json.loads(side.read_text()))
            logger.info("%s: tokenized inputs and output verified", s)
        else:
            entries[s] = {"inputs": expected}
            todo[s] = chunks
    if sources and prior.keys() - by_source.keys():
        raise ValueError("The source list changed. Rerun tokenization without a source subset.")
    if backend is None:
        logger.info("Tokenizer has no serialized backend. Encoding instead of trusting a cache entry.")

    if not todo and entries == prior:
        return results
    pending_path(target).touch()
    t0 = time.time()
    if todo:
        with tempfile.TemporaryDirectory(dir=out_dir, prefix=".parts-") as name:
            results.update(_encode_sources(todo, Path(name), out_dir, tokenizer, tok, backend, int(eos),
                                           tok_name, vocab, batch_docs, workers, force, entries))
    publish(target, {"version": 1, "sources": entries})
    pending_path(target).unlink()
    logger.info("tokenized %d sources in %.0fs", len(todo), time.time() - t0)
    return results


def _encode_sources(todo: dict[str, list[Path]], parts_dir: Path, out_dir: Path,
                    tokenizer: str | BatchTokenizer, tok: BatchTokenizer, backend: str | None,
                    eos: int, tok_name: str, vocab: int, batch_docs: int, workers: int, force: bool,
                    entries: dict[str, dict[str, Any]]) -> dict[str, SourceTokens]:
    results: dict[str, SourceTokens] = {}
    tasks = [(s, cp, parts_dir / f"{cp.name}.u16") for s, chunks in todo.items() for cp in chunks]
    counts: dict[Path, tuple[int, int]] = {}
    if workers <= 0:
        _init_worker(tok, backend)
        for _, cp, part in tasks:
            counts[part] = tokenize_chunk(cp, part, eos, batch_docs)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(tokenizer, backend)) as pool:
            futures = {part: pool.submit(tokenize_chunk, cp, part, eos, batch_docs) for _, cp, part in tasks}
            for part, fut in futures.items():
                counts[part] = fut.result()

    for s, chunks in todo.items():
        out = out_dir / f"{s}.bin"
        tmp = parts_dir / out.name
        n_tok = n_docs = 0
        with open(tmp, "wb") as f:
            for cp in chunks:
                part = parts_dir / f"{cp.name}.u16"
                with open(part, "rb") as src:
                    shutil.copyfileobj(src, f, length=1 << 24)
                n_tok += counts[part][0]
                n_docs += counts[part][1]
                part.unlink()
        if tmp.stat().st_size != n_tok * np.dtype(np.uint16).itemsize:
            raise ValueError(f"Partial token stream for {s}")
        digest = content(tmp)
        if force or backend is not None or not out.exists() or content(out) != digest:
            tmp.replace(out)
        side = SourceTokens(source=s, tokens=n_tok, docs=n_docs, chunks=len(chunks), tokenizer=tok_name,
                            eos_id=int(eos), vocab_size=vocab, stream_sha256=digest,
                            tokenizer_file_sha256=entries[s]["inputs"]["policy"]["tokenizer_file_sha256"])
        sidecar = out_dir / f"{s}.bin.json"
        publish(sidecar, asdict(side))
        entries[s].update(stream_sha256=digest, sidecar_sha256=content(sidecar))
        results[s] = side
        logger.info("%s: %d docs, %.1fM tokens -> %s", s, n_docs, n_tok / 1e6, out)
    return results


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [tokenize] %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="chunked JSONL -> one uint16 token stream per source")
    ap.add_argument("--in_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--sources", nargs="*", help="only these sources (default: all in --in_dir)")
    ap.add_argument("--tokenizer", default=TOKENIZER_NAME)
    ap.add_argument("--eos_id", type=int, help="default: the tokenizer's EOS id")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch_docs", type=int, default=512)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    try:
        res = tokenize_dir(args.in_dir, args.out_dir, args.tokenizer, args.sources, args.workers,
                           args.batch_docs, args.force, args.eos_id)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps({s: asdict(r) for s, r in res.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
