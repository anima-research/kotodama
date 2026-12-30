"""Training resumes use a shared cursor only for an equivalent partition and input order."""

from __future__ import annotations

from itertools import islice
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from rank_spawn import spawn_ranks

from kotodama.data import resume
from kotodama.data.dataset import MixedTokenDataset, RandomTokenDataset, TokenizedDataset
from kotodama.data.provenance import provenance_path
from kotodama.training.train import parse_args


def _file(tmp_path: Path, name: str, base: int = 1, n: int = 64) -> Path:
    path = tmp_path / (name + ".bin")
    np.arange(base, base + n * 8, dtype=np.uint16).tofile(path)
    return path


def _stream(path: Path, **kwargs) -> TokenizedDataset:
    return TokenizedDataset(path, **{"seq_len": 8, "seed": 42, **kwargs})


def _mix(paths, fraction=.25, window=None, **kwargs):
    return MixedTokenDataset(*[_stream(p, **kwargs) for p in paths], fraction, window=window)


def _save(ds, n):
    list(islice(iter(ds), n))
    state = resume.training_state(ds.state_dict(), resume.order_record(ds))
    return json.loads(json.dumps(state))


def _load(ds, state, policy="require_same"):
    resume.restore_position(ds, state, resume.order_record(ds), policy)


def _rows(ds, n):
    return torch.stack(list(islice(iter(ds), n)))


@pytest.fixture
def paths(tmp_path):
    return _file(tmp_path, "a"), _file(tmp_path, "b", 1000)


def test_resume_relocates_and_shares_a_cursor_across_ranks(paths, tmp_path):
    parent = _stream(paths[0], world_size=2)
    state = _save(parent, 38)
    assert str(tmp_path) not in json.dumps(state)
    portable = tmp_path / "moved.bin"
    shutil.copy(paths[0], portable)
    for rank in range(2):
        fresh = _stream(portable, rank=rank, world_size=2)
        expected = _rows(fresh, 55)[38:]
        loaded = _stream(portable, rank=rank, world_size=2)
        _load(loaded, state)
        assert torch.equal(_rows(loaded, 17), expected)


@pytest.mark.parametrize("change", [{"seq_len": 4}, {"world_size": 2}, {"seed": 7}, {"eos_id": 1},
                                     {"doc_masking": True}])
def test_changed_data_order_is_refused_before_restoring_anything(paths, change):
    state = _save(_stream(paths[0]), 4)
    ds = _stream(paths[0], **change)
    with pytest.raises(ValueError, match="resume.*primary"):
        _load(ds, state, "restart")
    assert ds.state_dict()["position"] == 0


def test_full_resume_names_the_required_data_parallel_size(paths):
    state = _save(_stream(paths[0], world_size=2), 4)
    for mode in ("require_same", "restart"):
        with pytest.raises(ValueError, match="dp_size=2.*dp_size=1"):
            _load(_stream(paths[0]), state, mode)


def test_same_length_replacement_and_changed_digest_are_refused(paths):
    a, b = paths
    state = _save(_stream(a), 10)
    with pytest.raises(ValueError, match="resume.*primary"):
        _load(_stream(b), state)
    meta = a.with_name(a.name + ".json")
    meta.write_text(json.dumps({"tokens": 512, "stream_sha256": "0" * 64}))
    saved = _save(_stream(a), 4)
    meta.write_text(json.dumps({"tokens": 512, "stream_sha256": "1" * 64}))
    with pytest.raises(ValueError, match="resume.*primary"):
        _load(_stream(a), saved)


def test_substitution_keeps_the_selected_positions_and_replacement(paths, tmp_path):
    a, b = paths
    other = _file(tmp_path, "c", 2000)
    def labels(seed):
        provenance_path(a).write_text(json.dumps(dict(seed=seed, seq_len=8, sources=["one", "two"],
            chunks_per_source=[32, 32], total_chunks=64, total_tokens=512)))
    labels(42)
    state = _save(_stream(a, substitute=("one", b)), 4)
    _load(_stream(a, substitute=("one", b)), state)
    for replacement in (None, ("two", b), ("one", other)):
        with pytest.raises(ValueError, match="resume.*primary"):
            _load(_stream(a, substitute=replacement), state)
    labels(17)
    with pytest.raises(ValueError, match="resume.*primary"):
        _load(_stream(a, substitute=("one", b)), state)


def test_changed_stream_is_never_a_change_in_fraction(paths, tmp_path):
    state = _save(_mix(paths), 18)
    ds = _mix((paths[0], _file(tmp_path, "other", 2000)), .5)
    with pytest.raises(ValueError, match="resume.*secondary"):
        _load(ds, state, "restart")
    assert ds.primary.state_dict()["position"] == 0
    with pytest.raises(ValueError, match="resume.*secondary"):
        _load(_stream(paths[0]), state)


@pytest.mark.parametrize("window", [None, (7, 29)])
def test_branch_restarts_only_the_policy_then_resumes_exactly(paths, window):
    parent = _mix(paths)
    state = _save(parent, 68)
    ds = _mix(paths, .5, window)
    with pytest.raises(ValueError, match="--resume_mix_policy restart"):
        _load(ds, state)
    _load(ds, state, "restart")
    assert ds.state_dict()["primary"] == state["primary"]
    assert ds.state_dict()["secondary"] == state["secondary"]
    assert ds.state_dict()["n_total"] == ds.state_dict()["n_window"] == ds.state_dict()["n_secondary"] == 0
    first = _rows(ds, 13)
    after = _save(ds, 0)
    assert after["n_total"] == 13
    second = _rows(ds, 24)
    assert int((torch.cat((first, second))[:, 0] >= 1000).sum()) == (19 if window is None else 11)
    for policy in ("require_same", "restart"):
        loaded = _mix(paths, .5, window)
        _load(loaded, after, policy)
        assert loaded.state_dict()["n_total"] == 13
        assert torch.equal(_rows(loaded, 24), second)


def test_window_change_by_itself_requires_explicit_restart(paths):
    state = _save(_mix(paths, window=(12, 21)), 14)
    with pytest.raises(ValueError, match="--resume_mix_policy restart"):
        _load(_mix(paths, window=(12, 20)), state)


def test_legacy_cursor_with_unknown_dose_and_plain_to_mixed_fork(paths, caplog):
    old = _mix(paths)
    list(islice(iter(old), 14))
    state = old.state_dict()
    new = _mix(paths)
    _load(new, state)
    assert "unverified" in caplog.text
    assert torch.equal(_rows(old, 12), _rows(new, 12))
    _load(new, state, "restart")
    assert new.state_dict()["n_total"] == 0
    assert new.state_dict()["secondary"] == state["secondary"]
    plain = _save(_stream(paths[0]), 23)
    branch = _mix(paths)
    _rows(branch, 17)
    _load(branch, plain)
    assert branch.state_dict()["primary"]["position"] == 23
    assert branch.state_dict()["secondary"]["position"] == 0


def test_random_data_cannot_take_a_saved_file_position(paths):
    with pytest.raises(ValueError, match="resume"):
        _load(RandomTokenDataset(1024, 8), _save(_stream(paths[0]), 5))


def test_record_uses_the_consumed_cursor_not_prefetched_state(paths):
    ds = _mix(paths)
    consumed = ds.state_dict()
    _rows(ds, 24)
    saved = resume.training_state(consumed, resume.order_record(ds))
    assert saved["n_total"] == 0 and "stream_record" not in consumed
    target = _mix(paths)
    _load(target, saved)
    assert torch.equal(_rows(target, 24), _rows(_mix(paths), 24))


@pytest.mark.parametrize("mutation", ["version", "position", "counter", "record", "policy"])
def test_invalid_record_refuses_to_advance_either_cursor(paths, mutation):
    state = _save(_mix(paths), 11)
    if mutation == "version":
        state["stream_record"]["version"] = 99
    if mutation == "position":
        state["secondary"]["position"] = -2
    if mutation == "counter":
        state["n_secondary"] = 12
    if mutation == "record":
        state["stream_record"] = None
    if mutation == "policy":
        del state["stream_record"]["mix"]
    ds = _mix(paths)
    before = ds.state_dict()
    with pytest.raises(ValueError, match="resume"):
        _load(ds, state, "restart")
    assert ds.state_dict() == before


def test_no_file_save_without_consumed_position(paths):
    with pytest.raises(ValueError, match="consumed cursor"):
        resume.training_state(None, resume.order_record(_stream(paths[0])))


def _rank_check(rank: int, path: Path, store: Path):
    import datetime
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=store.as_uri(), world_size=2, rank=rank,
                            timeout=datetime.timedelta(seconds=30))
    try:
        ds = _stream(path, rank=rank, world_size=2)
        resume.check_shared(resume.order_record(ds))
        bad = _stream(path, rank=rank, world_size=2, seed=rank)
        with pytest.raises(RuntimeError, match="ranks did not agree"):
            resume.check_shared(resume.order_record(bad))
    finally:
        dist.destroy_process_group()


def test_peers_agree_on_the_data_before_using_one_cursor(paths, tmp_path):
    spawn_ranks(_rank_check, args=(paths[0], tmp_path / "store"), nprocs=2, join=True)


def test_cli_default_and_explicit_setting(monkeypatch):
    import sys
    monkeypatch.setattr(sys, "argv", ["train"])
    assert parse_args().resume_mix_policy == "require_same"
    monkeypatch.setattr(sys, "argv", ["train", "--resume_mix_policy", "restart"])
    assert parse_args().resume_mix_policy == "restart"
