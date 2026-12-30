"""Which source every chunk of an assembled token stream came from.

An assembled stream (``kotodama.data.curation.assemble``) is a flat uint16 file
cut into ``seq_len``-token chunks. Its sources' chunks are concatenated in
source order, and chunk ``i`` of that concatenation is written to output chunk
``perm[i]``, where ``perm = numpy.random.RandomState(seed).permutation(total_chunks)``.
The provenance file beside the stream, ``<stream>.provenance.json``, records the
source order, each source's chunk count and the seed, which is all it takes to
label every output chunk with its source (``chunk_labels``). The file is small
whatever the stream's size.

Two layouts load here:

- **chunk shuffle** (``<stem>.provenance.json`` with ``chunks_per_source``): the
  layout above. Its ``sources`` entries may be source names or the paths of the
  per-source ``.bin`` files they were read from; the name is the file stem.
- **block spans** (``<dir>/provenance.json`` + ``<dir>/manifest.json``, the stream's
  directory): a list of ``{source, global_start, global_end}`` token spans, each
  a whole number of chunks.

A stream with neither has no labels; tools that need them say so.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from kotodama.data.curation.manifest import content, require_complete, token_sources

logger = logging.getLogger(__name__)

FORMAT = "kotodama.chunk-shuffle/1"
BYTES_PER_TOKEN = 2   # the uint16 stream format of kotodama.data.dataset.TokenizedDataset


class ProvenanceError(ValueError):
    """A provenance file is missing, malformed, or disagrees with its stream."""


def provenance_path(stream: Path) -> Path:
    """``<dir>/<stem>.provenance.json`` for ``<dir>/<stem>.bin``."""
    return stream.with_suffix(".provenance.json")


@dataclass(frozen=True)
class StreamPolicy:
    """Encoding metadata. The serialized backend and the raw tokenizer file have separate digests."""

    eos_id: int
    backend: str | None = None
    file_sha256: str | None = None
    tokenizer: str | None = None
    vocab_size: int | None = None
    stream_sha256: str | None = None
    recorded_eos: bool = False
    shuffled_width: int | None = None

    def check_window(self, seq_len: int, *, allow_spliced_rows: bool = False) -> None:
        """A training row may subdivide a shuffled chunk, without crossing into an unrelated chunk."""
        if seq_len <= 0:
            raise ProvenanceError("seq_len must be positive")
        if self.shuffled_width is None or self.shuffled_width % seq_len == 0:
            return
        problem = (f"seq_len={seq_len} crosses shuffled chunks of {self.shuffled_width} tokens. "
                   "Document masking cannot identify these joins. Reassemble from contiguous source streams "
                   "at the requested length or an integer multiple of it.")
        if not allow_spliced_rows:
            raise ProvenanceError(problem + " Only a throughput benchmark should use --allow_spliced_rows.")
        logger.warning("Benchmark with spliced rows. %s", problem)

    def require_compatible(self, other: "StreamPolicy") -> None:
        """Reject contradictions between two streams independent of the model that consumes them."""
        if ((self.backend and other.backend and self.backend != other.backend)
                or (self.file_sha256 and other.file_sha256 and self.file_sha256 != other.file_sha256)
                or (self.vocab_size and other.vocab_size and self.vocab_size != other.vocab_size)):
            raise ProvenanceError("Streams have different tokenizer identities")

    def check_tokenizer(self, name: str, digest: str | None, *, allow_unpinned: bool = False) -> None:
        """Refuse a known mismatch, even when an unpinned legacy stream is explicitly allowed."""
        if self.file_sha256 is not None:
            if self.file_sha256 != digest:
                raise ProvenanceError("The tokenizer file digest differs from the stream's recorded tokenizer")
            return
        if self.tokenizer and self.tokenizer != name:
            raise ProvenanceError("The stream records a different tokenizer")
        if digest is not None:
            if not allow_unpinned:
                raise ProvenanceError("A local tokenizer needs a pinned stream. Only use --allow_unpinned_streams "
                                      "for an independently verified legacy input.")
            logger.warning("Using an unpinned stream with a local tokenizer")


def stream_policy(stream: Path, requested: int | None = None) -> StreamPolicy:
    """Read encoding metadata and check sizes and sidecars without loading a chunk map or hashing the corpus."""
    require_complete(stream)
    prov = provenance_path(stream)
    side = stream.with_name(stream.name + ".json")
    backend = file_hash = vocab_size = None
    data: dict[str, Any] = {}
    width = None
    if prov.exists():
        data = json.loads(prov.read_text())
        if "chunks_per_source" in data or data.get("format") == FORMAT:
            width = data.get("seq_len")
            if type(width) is not int or width <= 0:
                raise ProvenanceError(f"{stream} needs a positive shuffled chunk seq_len")
            counts = data.get("chunks_per_source")
            if (not isinstance(counts, list) or any(type(n) is not int or n < 0 for n in counts)
                    or sum(counts) * width * BYTES_PER_TOKEN != stream.stat().st_size):
                raise ProvenanceError(f"{stream} size differs from its shuffled chunk counts and seq_len")
        parts = data.get("selection") or {}
        if not isinstance(parts, dict) or not all(isinstance(item, dict) for item in parts.values()):
            raise ProvenanceError(f"{stream} has malformed source metadata")

        def common(key: str) -> Any:
            values = {item.get(key) for item in parts.values()}
            if len(values) > 1:
                raise ProvenanceError(f"{stream} has conflicting tokenizer metadata ({key})")
            return next(iter(values), None)

        backend = common("tokenizer_sha256")
        file_hash = common("tokenizer_file_sha256")
        vocab_size = common("vocab_size")
        if file_hash and set(parts) != set(data.get("sources", [])):
            raise ProvenanceError(f"{stream} has incomplete tokenizer coverage")
        if data.get("total_tokens") and data["total_tokens"] * BYTES_PER_TOKEN != stream.stat().st_size:
            raise ProvenanceError(f"{stream} has a different size from its provenance")
    else:
        sources = token_sources(stream.parent)
        if sources is not None and stream.stem not in sources:
            raise ProvenanceError(f"{stream} is outside the published token source list")
        if side.exists():
            data = json.loads(side.read_text())
            file_hash = data.get("tokenizer_file_sha256")
            vocab_size = data.get("vocab_size")
            if "tokens" in data and data["tokens"] * BYTES_PER_TOKEN != stream.stat().st_size:
                raise ProvenanceError(f"{stream} has a different size from its tokenization sidecar")
        if sources is not None:
            source = sources[stream.stem]
            policy = source["inputs"]["policy"]
            backend = policy["backend"]
            if (not side.is_file() or source["sidecar_sha256"] != content(side)
                    or policy.get("tokenizer_file_sha256") != file_hash or policy["eos_id"] != data.get("eos_id")):
                raise ProvenanceError(f"{stream} sidecar differs from its tokenization manifest")
    recorded = data.get("eos_id")
    if requested is not None and recorded is not None and requested != recorded:
        raise ProvenanceError(f"Requested EOS {requested} disagrees with EOS {recorded} for {stream}")
    eos = requested if requested is not None else recorded if recorded is not None else 0
    if isinstance(eos, bool) or not isinstance(eos, (int, np.integer)) or not 0 <= eos < 1 << (8 * BYTES_PER_TOKEN):
        raise ProvenanceError(f"Invalid EOS id {eos!r} for {stream}")
    if file_hash is not None:
        if (not re.fullmatch("[0-9a-f]{64}", str(file_hash))
                or not re.fullmatch("[0-9a-f]{64}", str(data.get("stream_sha256")))
                or recorded is None or type(vocab_size) is not int or not 0 <= eos < vocab_size <= 65536
                or not (data.get("total_tokens") or "tokens" in data)):
            raise ProvenanceError(f"{stream} has incomplete tokenizer or stream metadata")
    return StreamPolicy(int(eos), backend, file_hash, data.get("tokenizer"), vocab_size,
                        data.get("stream_sha256"), recorded is not None, width)


def probe_windows(path: Path, seq_len: int, count: int, *, overlap: bool = False) -> np.ndarray:
    """Evenly spaced probe rows. Shuffle provenance restricts the set of legal start positions."""
    if min(seq_len, count) <= 0:
        raise ValueError("Probe row length and count must be positive")
    policy = stream_policy(path)
    policy.check_window(seq_len)
    data = np.memmap(path, dtype=np.uint16, mode="r")
    if len(data) < seq_len or (not overlap and len(data) < seq_len * count):
        raise ValueError(f"Too few tokens in {path} for {count} probes of length {seq_len}")
    if policy.shuffled_width is None:
        stride = (len(data) - seq_len) // max(count - 1, 1)
        starts = [i * stride for i in range(count)]
    else:
        width = policy.shuffled_width
        step = 1 if overlap and count * seq_len > len(data) else seq_len
        per_chunk = 1 + (width - seq_len) // step
        available = (len(data) // width) * per_chunk
        if available < count:
            raise ValueError(f"Only {available} distinct probe starts fit inside the shuffled chunks of {path}")
        offsets = [i * (available - 1) // max(count - 1, 1) for i in range(count)]
        starts = [(k // per_chunk) * width + (k % per_chunk) * step for k in offsets]
    return np.stack([data[i:i + seq_len] for i in starts]).astype(np.int64)


def source_name(entry: str) -> str:
    """A ``sources`` entry as a source name: a path's file stem, a bare name unchanged."""
    return Path(entry).name.removesuffix(".bin")


@dataclass
class Provenance:
    """The provenance of one chunk-shuffled stream."""

    sources: list[str]
    chunks_per_source: list[int]
    seq_len: int
    seed: int
    total_tokens: int = 0
    tokenizer: str | None = None
    eos_id: int | None = None
    selection: dict[str, dict[str, Any]] = field(default_factory=dict)
    parent: dict[str, Any] | None = None
    output: str | None = None
    format: str = FORMAT
    stream_sha256: str | None = None

    def __post_init__(self) -> None:
        self.sources = [source_name(s) for s in self.sources]
        if len(self.sources) != len(self.chunks_per_source):
            raise ProvenanceError("sources and chunks_per_source differ in length")
        if len(set(self.sources)) != len(self.sources):
            raise ProvenanceError(f"duplicate source names in provenance: {self.sources}")
        if self.seq_len <= 0 or any(c < 0 for c in self.chunks_per_source):
            raise ProvenanceError("seq_len must be positive and chunk counts non-negative")

    def verify_digest(self, actual: str) -> None:
        """Reject a changed or substituted stream when a byte digest is available."""
        if self.stream_sha256 is not None and self.stream_sha256 != actual:
            raise ProvenanceError("The stream digest differs from its provenance")

    @property
    def total_chunks(self) -> int:
        return int(sum(self.chunks_per_source))

    def chunk_labels(self) -> np.ndarray:
        """Source index of every output chunk, shape (total_chunks,), int32."""
        perm = np.random.RandomState(self.seed).permutation(self.total_chunks)
        labels = np.empty(self.total_chunks, dtype=np.int32)
        labels[perm] = np.repeat(np.arange(len(self.sources), dtype=np.int32), self.chunks_per_source)
        return labels

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_chunks"] = self.total_chunks
        return d

    def save(self, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_json(), indent=1))
        tmp.replace(path)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Provenance":
        try:
            prov = cls(
                sources=list(d["sources"]), chunks_per_source=[int(c) for c in d["chunks_per_source"]],
                seq_len=int(d["seq_len"]), seed=int(d["seed"]), total_tokens=int(d.get("total_tokens", 0)),
                tokenizer=d.get("tokenizer"), eos_id=d.get("eos_id"), selection=d.get("selection") or {},
                parent=d.get("parent"), output=d.get("output"), format=d.get("format", FORMAT),
                stream_sha256=d.get("stream_sha256"),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ProvenanceError(f"malformed chunk-shuffle provenance: {e!r}") from e
        if "total_chunks" in d and int(d["total_chunks"]) != prov.total_chunks:
            raise ProvenanceError(f"total_chunks {d['total_chunks']} != sum(chunks_per_source) {prov.total_chunks}")
        return prov


@dataclass
class StreamLabels:
    """A stream's chunk labels however they were recorded: names, per-chunk source index, chunk size."""

    sources: list[str]
    labels: np.ndarray
    seq_len: int
    provenance: Provenance | None = None

    def counts(self) -> dict[str, int]:
        c = np.bincount(self.labels[self.labels >= 0], minlength=len(self.sources))
        return {s: int(n) for s, n in zip(self.sources, c)}


def _span_labels(directory: Path) -> StreamLabels:
    manifest = json.loads((directory / "manifest.json").read_text())
    spans = json.loads((directory / "provenance.json").read_text())
    seq_len = int(manifest["seq_len"])
    names = sorted({s["source"] for s in spans})
    index = {n: i for i, n in enumerate(names)}
    total = max((int(s["global_end"]) for s in spans), default=0) // seq_len
    labels = np.full(total, -1, dtype=np.int32)
    for s in spans:
        a, b = int(s["global_start"]), int(s["global_end"])
        if a % seq_len or b % seq_len:
            raise ProvenanceError(f"span {a}..{b} is not aligned to seq_len {seq_len}")
        labels[a // seq_len:b // seq_len] = index[s["source"]]
    return StreamLabels(sources=names, labels=labels, seq_len=seq_len)


def load_labels(stream: Path, seq_len: int | None = None) -> StreamLabels | None:
    """The chunk labels of ``stream``, or None when no provenance sits beside it.

    Checks the labels against the stream's size and raises ProvenanceError when
    they disagree (a provenance file of another stream, or a truncated stream).
    """
    require_complete(stream)
    size = stream.stat().st_size
    if size % BYTES_PER_TOKEN:
        raise ProvenanceError(f"{stream} ends in a partial token")
    n_tokens = size // BYTES_PER_TOKEN
    p = provenance_path(stream)
    if p.exists():
        d = json.loads(p.read_text())
        if "chunks_per_source" not in d:
            raise ProvenanceError(f"{p} has no chunks_per_source (not a chunk-shuffle provenance)")
        prov = Provenance.from_json(d)
        out = StreamLabels(sources=prov.sources, labels=prov.chunk_labels(), seq_len=prov.seq_len, provenance=prov)
    elif (stream.parent / "provenance.json").exists() and (stream.parent / "manifest.json").exists():
        out = _span_labels(stream.parent)
    else:
        return None
    if seq_len is not None and seq_len != out.seq_len:
        raise ProvenanceError(f"provenance seq_len {out.seq_len} != requested {seq_len}")
    if len(out.labels) * out.seq_len != n_tokens:
        raise ProvenanceError(f"provenance describes {len(out.labels) * out.seq_len} tokens, "
                              f"{stream} holds {n_tokens}")
    return out
