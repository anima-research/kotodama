"""An assembled chunk is the largest contiguous span a training row can assume."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from kotodama.data.dataset import TokenizedDataset
from kotodama.data.provenance import Provenance, provenance_path
from kotodama.training import train


def _file(tmp_path, name, width):
    path = tmp_path / f"{name}.bin"
    np.arange(1, 49, dtype=np.uint16).tofile(path)
    if width:
        Provenance(["news", "code"], [24 // width, 24 // width], width, 13, total_tokens=48).save(provenance_path(path))
    return path


def _args(monkeypatch, path, *flags):
    monkeypatch.setattr(sys, "argv", ["train", "--model_size", "smoke", "--sequence_length", "8",
                                      "--data_path", str(path), *flags])
    args = train.parse_args()
    return args, train.build_model_config(args)


@pytest.mark.parametrize("width,length", [(4, 8), (4, 3), (8, 6)])
def test_training_rows_cannot_cross_the_shuffle_grid(tmp_path, width, length):
    path = _file(tmp_path, "data", width)
    with pytest.raises(ValueError, match="shuffled"):
        TokenizedDataset(path, length, doc_masking=True)


def test_subdivision_and_legacy_raw_remain_available(tmp_path):
    for width in (None, 8):
        path = _file(tmp_path, str(width), width)
        for seq in (2, 4, 8):
            assert len(TokenizedDataset(path, seq, doc_masking=True)) == 48 // seq


def test_benchmark_override_exposes_the_false_context(tmp_path, caplog):
    path = _file(tmp_path, "data", 4)
    ds = TokenizedDataset(path, 8, doc_masking=True, allow_spliced_rows=True)
    # There is no separator in the data at the join. Masking sees only one document.
    sample = next(iter(ds))
    assert sample.cu_seqlens.tolist() == [0, 8]
    assert sample.position_ids[4].item() == 4
    assert "spliced" in caplog.text.lower()
    # An actual separator changes the result.
    ids = np.memmap(path, dtype=np.uint16, mode="r+")
    ids[3::4] = 0
    ids.flush()
    assert next(iter(ds)).position_ids[4].item() == 0


@pytest.mark.parametrize("field", ["primary", "secondary", "evaluation", "replacement"])
def test_check_all_active_inputs_before_training(tmp_path, monkeypatch, field):
    short = _file(tmp_path, "short", 4)
    long = _file(tmp_path, "long", 8)
    flags = {"primary": [], "secondary": ["--mix_data_path", str(short), "--mix_fraction", ".1"],
             "evaluation": ["--eval_data_path", str(short)], "replacement": ["--substitute_source", f"news={short}"]}
    data = short if field == "primary" else long
    with pytest.raises(ValueError, match="shuffled"):
        train.validate_stream_tokenizers(*_args(monkeypatch, data, *flags[field]))
    train.validate_stream_tokenizers(*_args(monkeypatch, data, *flags[field], "--allow_spliced_rows"))
    if field == "replacement":
        with pytest.raises(ValueError, match="shuffled"):
            TokenizedDataset(long, 8, substitute=("news", short))


def test_an_invalid_shuffle_width_is_not_a_raw_file(tmp_path):
    path = _file(tmp_path, "data", 4)
    side = provenance_path(path)
    rec = json.loads(side.read_text())
    rec["seq_len"] = 0
    side.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="seq_len"):
        TokenizedDataset(path, 8, allow_spliced_rows=True)


def test_benchmark_escape_needs_explicit_cli(tmp_path, monkeypatch):
    file = tmp_path / "unsafe.yaml"
    file.write_text("allow_spliced_rows: true\n")
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(file)])
    with pytest.raises(SystemExit):
        train.parse_args()
