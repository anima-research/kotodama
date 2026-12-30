"""Text scoring for clients that need the serving replica's encoder."""

from __future__ import annotations

import threading
from typing import Any


class ScoringMismatch(ValueError):
    """An incompatible endpoint, encoder or result order makes a comparison invalid."""


class ScoreEncoders:
    """Require one encoder per requested model across calls, including calls from parallel workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: dict[str, dict[str, str | None]] = {}

    def check(self, response: dict[str, Any], pairs: list[dict[str, Any]], model: str = "") -> None:
        if not isinstance(response, dict) or not isinstance(response.get("results"), list):
            raise ScoringMismatch("Missing text scoring results")
        name = response.get("tokenizer")
        sha = response.get("tokenizer_sha256")
        if not isinstance(name, str) or not name or "tokenizer_sha256" not in response:
            raise ScoringMismatch("Text scoring needs an endpoint that returns its tokenizer identity")
        if sha is not None and (not isinstance(sha, str) or len(sha) != 64 or
                                any(c not in "0123456789abcdef" for c in sha)):
            raise ScoringMismatch("Invalid tokenizer digest in text scores")
        if name.endswith(".json") and not sha:
            raise ScoringMismatch("Missing tokenizer file digest in text scores")
        if (any(not isinstance(r, dict) for r in response["results"]) or
                [r.get("id") for r in response["results"]] != [p["id"] for p in pairs]):
            raise ScoringMismatch("Text scoring must return the requested items in order")
        with self._lock:
            first = self._seen.setdefault(model, {"tokenizer": name, "tokenizer_sha256": sha})
            if first["tokenizer_sha256"] != sha or (sha is None and first["tokenizer"] != name):
                raise ScoringMismatch("Refusing to combine scores from different tokenizers")

    def identity(self, model: str = "") -> dict[str, str | None]:
        with self._lock:
            return dict(self._seen.get(model, {}))
