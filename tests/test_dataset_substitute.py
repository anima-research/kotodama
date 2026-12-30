"""TokenizedDataset(substitute=...): chunks of one source come from a replacement stream, in the same batch order."""
from __future__ import annotations

import numpy as np
import pytest

from kotodama.data.dataset import TokenizedDataset
from kotodama.data.provenance import Provenance, provenance_path

SEQ = 8


def _stream(tmp_path, chunks_per_source=(5, 3, 4)):
    prov = Provenance(sources=["web", "code", "books"], chunks_per_source=list(chunks_per_source), seq_len=SEQ, seed=3)
    labels = prov.chunk_labels()
    data = np.empty(len(labels) * SEQ, dtype=np.uint16)
    for c, lab in enumerate(labels):       # chunk c holds (source index + 1) * 1000 + c, so its origin is readable
        data[c * SEQ:(c + 1) * SEQ] = (lab + 1) * 1000 + c
    path = tmp_path / "train.bin"
    data.tofile(path)
    prov.total_tokens = len(data)
    prov.save(provenance_path(path))
    rep = np.full(6 * SEQ, 7, dtype=np.uint16)
    for k in range(6):
        rep[k * SEQ:(k + 1) * SEQ] = 9000 + k
    rep_path = tmp_path / "code-repaired.bin"
    rep.tofile(rep_path)
    return path, rep_path, labels


def _take(ds, n):
    it = iter(ds)
    return [next(it).numpy() for _ in range(n)]


def test_only_the_named_source_is_replaced_and_the_order_is_kept(tmp_path):
    path, rep_path, labels = _stream(tmp_path)
    base = _take(TokenizedDataset(path, SEQ, seed=1), len(labels))
    sub = _take(TokenizedDataset(path, SEQ, seed=1, substitute=("code", rep_path)), len(labels))
    for b, s in zip(base, sub):
        c = int(b[0]) % 1000
        if labels[c] == 1:                           # a code chunk: read from the replacement, by the fixed hash
            k = (c * 2654435761 + 12345) % 6
            assert (s == 9000 + k).all()
        else:
            assert (s == b).all()


def test_substitute_refusals(tmp_path):
    path, rep_path, _ = _stream(tmp_path)
    with pytest.raises(ValueError, match="not in"):
        TokenizedDataset(path, SEQ, substitute=("math", rep_path))
    with pytest.raises(FileNotFoundError):
        TokenizedDataset(path, SEQ, substitute=("code", tmp_path / "missing.bin"))
    with pytest.raises(Exception, match="seq_len"):
        TokenizedDataset(path, SEQ * 2, substitute=("code", rep_path))
    bare = tmp_path / "bare.bin"
    np.zeros(4 * SEQ, dtype=np.uint16).tofile(bare)
    with pytest.raises(ValueError, match="no provenance"):
        TokenizedDataset(bare, SEQ, substitute=("code", rep_path))
