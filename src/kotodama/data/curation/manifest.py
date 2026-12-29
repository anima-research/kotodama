"""Content checks and publication markers for curation stages.

A marker protects readers from in-place updates of a set of files. A failed
write leaves it in place until a successful rerun. Inputs must stay immutable
for the duration of a stage. Hashes cover file contents, including compressed
bytes, so recompression alone can invalidate a cache entry.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

DEDUP = "dedup.summary.json"
TOKENIZED = "tokenization.manifest.json"


def content(path: Path) -> str:
    """SHA-256 of one stable file, with bounded memory use."""
    before = path.stat()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f"{path} changed while hashing")
    return digest


def fingerprint(values: Any) -> str:
    """Stable identity of a JSON representation, independent of dictionary order."""
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def publish(path: Path, obj: Any) -> None:
    """Replace one complete JSON document atomically."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def pending_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.incomplete")


def require_complete(path: Path) -> None:
    if pending_path(path).exists():
        raise ValueError(f"{path} has an incomplete build. Rerun the producing stage before reading it.")


def token_sources(directory: Path) -> dict[str, dict[str, Any]] | None:
    """Committed input set for assembly. No manifest means a legacy directory."""
    path = directory / TOKENIZED
    require_complete(path)
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get("version") != 1 or not isinstance(record.get("sources"), dict):
        raise ValueError(f"Invalid tokenization manifest in {directory}")
    return record["sources"]
