"""Compare document body losses with and without the model's starting token.

Within a tokenizer, drop just the first prediction of each ordinary evaluation chunk.
Across tokenizers, fit both context windows and drop the shortest common, nonempty
prefix. Every retained body then covers precisely the same UTF-8 bytes. Use fp32
cross-entropy for both diagnostic passes, independently of the official BPB precision.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
import math
from typing import Any

import torch

from kotodama.eval.uncheatable import LogitsFn, Settings, document_record, forward_chunk, token_digest, token_losses

# Half-open ranges of zero-based target positions in each chunk. The first token has no bare predecessor.
BINS = (1, 32, 256, 1024)
SELF = "self"


def add_body_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--body-reference", metavar="TOKENIZER",
        help="Also score the document body with and without the start token. Pass 'self' for native chunks "
             "or a second tokenizer ID or JSON for common byte spans. Implies --document-scores. "
             "Costs two additional forwards per diagnostic chunk.",
    )


@dataclass(frozen=True)
class Span:
    start: int
    body: int
    end: int
    # UTF-8 byte boundaries in the original document when a peer encoder is supplied.
    offsets: tuple[int, int, int] | None = None


def _tokens(tok: Any, text: str) -> tuple[list[int], dict[int, int]]:
    if not getattr(tok, "is_fast", False):
        raise ValueError("Shared byte spans need a fast tokenizer with character offsets")
    seq = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, spans = seq["input_ids"], seq["offset_mapping"]
    if not ids or len(ids) != len(spans) or any(not 0 <= a <= b <= len(text) for a, b in spans):
        raise ValueError("Missing or invalid tokenizer offsets")
    cuts = {0: 0, len(text): len(ids)}
    for i in range(1, len(ids)):
        left, right = spans[i - 1][1], spans[i][0]
        # Adjacent pieces can overlap at a multi-byte character. Keep only unambiguous cuts.
        if left == right and 0 < right < len(text):
            cuts[right] = i
    return ids, cuts


def _decode(tok: Any, ids: list[int]) -> str:
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def shared_spans(text: str, tok: Any, peer: Any, chunk_size: int) -> tuple[list[int], list[int], list[Span]]:
    """Return both full encodings and the native token intervals for the common bytes.

    Tokenize each complete document once per encoder. A window may end only at an
    intact character understood by both encoders. Verify the decoded substrings
    independently so trimmed offsets or normalization cannot change the comparison.
    """
    a, left = _tokens(tok, text)
    b, right = _tokens(peer, text)
    positions = sorted(left.keys() & right.keys())
    first = [left[i] for i in positions]
    second = [right[i] for i in positions]
    if any(v <= u for ids in (first, second) for u, v in zip(ids, ids[1:])):
        raise ValueError("Nonmonotone shared token boundaries")
    spans = []
    i = byte = 0
    last = len(positions) - 1
    while i < last:
        end = min(bisect_right(ids, ids[i] + chunk_size) - 1 for ids in (first, second))
        if end <= i or (end == i + 1 and end != last):
            raise ValueError("The shared chunk cannot fit a prefix and a target")
        # Leave at least two intervals for the next chunk when a single one would be left over.
        if end == last - 1 and end >= i + 3:
            end -= 1
        cut = i + 1
        prefix = text[positions[i]:positions[cut]]
        body = text[positions[cut]:positions[end]]
        for codec, tokens, ids in ((tok, a, first), (peer, b, second)):
            if (_decode(codec, tokens[ids[i]:ids[cut]]) != prefix or
                    (body and _decode(codec, tokens[ids[cut]:ids[end]]) != body)):
                raise ValueError("A shared input or target span does not decode to the original text")
        mid = byte + len(prefix.encode("utf-8"))
        stop = mid + len(body.encode("utf-8"))
        spans.append(Span(first[i], first[cut], first[end], (byte, mid, stop)))
        byte, i = stop, end
    if byte != len(text.encode("utf-8")) or not any(s.end > s.body for s in spans):
        raise ValueError("No complete common body coverage for this document")
    return a, b, spans


def _losses(logits_fn: LogitsFn, ids: list[int], settings: Settings) -> torch.Tensor:
    x = torch.tensor(ids, dtype=torch.long, device=settings.device)
    pad = settings.chunk_size + 1 if settings.static_shapes else None
    logits = forward_chunk(logits_fn, x, settings.bos_id, pad)
    values = token_losses(logits, x, "fp32").double().cpu()
    if not torch.isfinite(values).all() or values.numel() != len(ids) - 1:
        raise ValueError("Missing or nonfinite document losses")
    return values


@torch.inference_mode()
def body_row(logits_fn: LogitsFn, tok: Any, peer: Any, settings: Settings, text: str, record: dict) -> dict:
    """Score the same targets twice, retaining the unscored prefix as context on both passes."""
    if sha256(text.encode("utf-8")).hexdigest() != record["sha256"]:
        raise ValueError("Document text changed between official and body scores")
    chunk = settings.chunk_size
    if peer is None:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        spans = [Span(i, i + 1, min(i + chunk, len(ids))) for i in range(0, len(ids), chunk)]
        other = None
    else:
        ids, other, spans = shared_spans(text, tok, peer, chunk)
    if token_digest(ids) != record["tokens_sha256"] or len(ids) != record["tokens"]:
        raise ValueError("Encoded document differs from the official evaluation")
    bins = [{"start": start + 1, "tokens": 0, "with_start": 0., "bare": 0.} for start in BINS]
    included = dropped = first = 0.
    targets = 0
    byte_ranges = []
    for s in spans:
        block = ids[s.start:s.end]
        leading = _losses(logits_fn, [settings.bos_id, *block], settings)
        first += leading[0].item()
        start = s.body - s.start
        dropped += leading[:start].sum().item()
        if s.offsets is not None:
            byte_ranges.append(list(s.offsets))
        if s.body == s.end:
            continue
        bare = _losses(logits_fn, block, settings)
        targets += s.end - s.body
        included += leading[start:].sum().item()
        for j, bucket in enumerate(bins):
            lo = max(BINS[j], start)
            hi = min(BINS[j + 1], len(block)) if j + 1 < len(BINS) else len(block)
            if hi > lo:
                bucket["tokens"] += hi - lo
                bucket["with_start"] += leading[lo:hi].sum().item()
                bucket["bare"] += bare[lo - 1:hi - 1].sum().item()
    if not targets or sum(b["tokens"] for b in bins) != targets:
        raise ValueError("No complete scoring of document body targets")
    if not math.isclose(sum(b["with_start"] for b in bins), included, abs_tol=1e-8):
        raise ValueError("Incomplete body bins")
    if peer is None and settings.loss_precision == "fp32" and not math.isclose(
            included + dropped, record["nll"], rel_tol=1e-6, abs_tol=1e-5):
        raise ValueError("Prefixed body loss does not reproduce the full precision score")
    entry = {"sha256": record["sha256"], "tokens_sha256": record["tokens_sha256"],
             "tokens": targets, "chunks": len(spans), "first_nll": first, "excluded_nll": dropped,
             "with_start": included, "bare": sum(b["bare"] for b in bins), "bins": bins}
    if other is not None:
        entry.update(peer_tokens_sha256=token_digest(other), byte_ranges=byte_ranges,
                     bytes=sum(end - start for _, start, end in byte_ranges))
    return entry


def add_body(result: dict, logits_fn: LogitsFn, tok: Any, domains: dict[str, list[str]],
             settings: Settings, reference: str) -> None:
    """Add one optional, independently verifiable diagnostic to an official result."""
    from kotodama import presets

    peer = None if reference == SELF else presets.load_tokenizer(reference)
    evidence = result["document_scores"]
    if (evidence != document_record(evidence["domains"]) or
            set(evidence["domains"]) != set(domains)):
        raise ValueError("Document evidence does not match the evaluated domains")
    records = {}
    for name, texts in domains.items():
        rows = evidence["domains"][name]
        if len(rows) != result["domains"][name]["n_docs"] or len(rows) > len(texts):
            raise ValueError(f"Invalid document count for {name}")
        records[name] = [body_row(logits_fn, tok, peer, settings, texts[i], row) for i, row in enumerate(rows)]
    result["body_scores"] = {
        "alignment": "tokens" if peer is None else "shared_utf8",
        "precision": "fp32", "start_id": settings.bos_id,
        **document_record(records),
    }
