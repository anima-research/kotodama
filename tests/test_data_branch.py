"""A full-state data fork resets cursors once and guards every subsequent restart."""
from __future__ import annotations

import copy
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from kotodama.data import resume
from kotodama.data.dataset import MixedTokenDataset, TokenizedDataset
from kotodama.training.train import parse_args


def stream(root: Path, tag: str, start: int, *, seed: int = 42, replicas: int = 1, seq: int = 8):
    path = root / f"{tag}.bin"
    if not path.exists():
        np.arange(start, start + 256, dtype=np.uint16).tofile(path)
        (root / f"{tag}.bin.json").write_text(json.dumps({
            "eos_id": 0, "tokens": 256, "stream_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }))
    return TokenizedDataset(path, seq, seed=seed, world_size=replicas)


def checkpoint(ds, step: int, lineage=()):
    return {"step": step, "tokens_consumed": (step + 1) * 8,
            "data": resume.training_state(ds.state_dict(), resume.order_record(ds), lineage)}


def restore(ds, parent, step: int | None, policy="require_same"):
    return resume.restore_training_data(ds, parent, resume.order_record(ds), policy, step)


def take(ds, n):
    return torch.stack(list(islice(iter(ds), n)))


def test_explicit_fork_restarts_only_the_data_and_persists_across_restarts(tmp_path):
    a = stream(tmp_path, "seen", 11)
    b = stream(tmp_path, "new", 501)
    take(a, 13)
    parent = checkpoint(a, 12)
    old = copy.deepcopy(parent)
    with pytest.raises(ValueError, match="different primary"):
        restore(b, parent, None)
    lineage = restore(b, parent, 12)
    assert parent == old
    assert len(lineage) == 1 and lineage[0]["step"] == 12
    assert lineage[0]["tokens_consumed"] == 104
    assert lineage[0]["parent_data"] == parent["data"]
    assert b.state_dict() == {"epoch": 0, "position": 0}
    assert torch.equal(take(b, 6), take(stream(tmp_path, "new", 501), 6))
    child = checkpoint(b, 18, lineage)
    reference = take(b, 29)
    for flag in (None, 12):
        again = stream(tmp_path, "new", 501)
        assert restore(again, child, flag) == lineage
        assert torch.equal(take(again, 29), reference)
    # Keeping the first flag on the launcher can never authorize another stream.
    with pytest.raises(ValueError, match="different primary"):
        restore(a, child, 12)
    with pytest.raises(ValueError, match="step"):
        restore(b, child, 9)


def test_same_data_replay_and_a_second_fork_keep_distinct_history(tmp_path):
    a = stream(tmp_path, "old", 43)
    parent_rows = take(a, 32)
    p = checkpoint(a, 31)
    r = stream(tmp_path, "old", 43)
    first = restore(r, p, 31)
    assert torch.equal(parent_rows[:10], take(r, 10))
    mid = checkpoint(r, 41, first)
    next_ds = stream(tmp_path, "fresh", 910)
    second = restore(next_ds, mid, 41)
    assert [entry["step"] for entry in second] == [31, 41]
    assert "forks" not in second[1]["parent_data"]
    assert second[0] == first[0]
    assert torch.equal(take(next_ds, 8), take(stream(tmp_path, "fresh", 910), 8))


def test_mixed_parent_to_clean_child_has_no_stream_debt(tmp_path):
    a, b = stream(tmp_path, "a", 5), stream(tmp_path, "b", 250)
    mix = MixedTokenDataset(a, b, .25, window=(3, 16))
    take(mix, 15)
    original = checkpoint(mix, 14)
    plain = stream(tmp_path, "c", 700)
    lineage = restore(plain, original, 14)
    assert "primary" in lineage[0]["parent_data"]
    assert torch.equal(take(plain, 12), take(stream(tmp_path, "c", 700), 12))
    # A new mixture starts at sequence zero on both streams even if the dataset was inspected.
    restore(mix, checkpoint(plain, 26, lineage), 26)
    assert mix.state_dict()["n_total"] == mix.state_dict()["n_secondary"] == mix.state_dict()["n_window"] == 0
    assert mix.primary.state_dict()["position"] == mix.secondary.state_dict()["position"] == 0


@pytest.mark.parametrize("damage", ["missing", "cursor", "legacy", "malformed", "later", "size", "mixed", "corrupt"])
def test_fork_needs_the_requested_full_position(tmp_path, damage):
    a = stream(tmp_path, "first", 1)
    take(a, 22)
    parent = checkpoint(a, 21)
    b = stream(tmp_path, "second", 880, replicas=2 if damage == "size" else 1)
    if damage == "missing":
        parent = None
    elif damage == "cursor":
        parent["data"]["position"] = -1
    elif damage == "legacy":
        del parent["data"]["stream_record"]
    elif damage == "malformed":
        del parent["data"]["stream_record"]["primary"]
    elif damage == "later":
        parent["step"] += 1
    elif damage == "corrupt":
        parent["data"]["forks"] = [{"step": 12}]
    take(b, 3)
    before = b.state_dict()
    with pytest.raises(ValueError):
        restore(b, parent, 21, "restart" if damage == "mixed" else "require_same")
    assert b.state_dict() == before


@pytest.mark.parametrize("extra", [["--resume_warm", "source.pt"], ["--resume_weights", "source.pt"],
                                   ["--resume_nca", "source.pt"], ["--resume_mix_policy", "restart"],
                                   ["--random_data"], ["--reset_rng_on_resume"]])
def test_fork_cannot_be_combined_with_an_incompatible_restart(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["train", "--fork_data_at_step", "12", *extra])
    with pytest.raises(SystemExit):
        parse_args()


def test_fork_step_is_the_saved_step_not_the_number_of_updates(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train", "--fork_data_at_step", "0"])
    assert parse_args().fork_data_at_step == 0

def test_same_fork_does_not_implicitly_enable_a_supplement(tmp_path):
    first = stream(tmp_path, "parent", 31)
    take(first, 13)
    child = stream(tmp_path, "child", 11)
    event = restore(child, checkpoint(first, 12), 12)
    take(child, 6)
    saved = checkpoint(child, 18, event)
    changed = MixedTokenDataset(child, stream(tmp_path, "extra", 819), .5)
    for flag in (12, None):
        with pytest.raises(ValueError, match="order|secondary"):
            restore(changed, saved, flag)


@pytest.mark.parametrize("field", ["missing clock", "wrong parent", "wrong child", "empty digest", "past clock"])
def test_branch_accounting_agrees_with_the_consumed_tokens(tmp_path, field):
    src = stream(tmp_path, "source", 10)
    take(src, 33)
    parent = checkpoint(src, 32)
    child = stream(tmp_path, "fresh", 11)
    events = restore(child, parent, 32)
    take(child, 7)
    saved = checkpoint(child, 39, events)
    if field == "missing clock":
        del parent["tokens_consumed"]
    elif field == "wrong parent":
        parent["data"]["position"] -= 1
    elif field == "wrong child":
        saved["data"]["position"] = 0
    elif field == "empty digest":
        saved["data"]["forks"][0]["initial_order"] = ""
    else:
        saved["data"]["forks"][0]["tokens_consumed"] = saved["tokens_consumed"]
    before = child.state_dict()
    with pytest.raises(ValueError):
        restore(child, parent if field in ("missing clock", "wrong parent") else saved, 32)
    assert child.state_dict() == before


@pytest.mark.parametrize("field", ["n_window", "n_secondary", "n_total"])
def test_mix_dose_cannot_move_without_the_data(tmp_path, field):
    a = stream(tmp_path, "first", 1)
    take(a, 4)
    parent = checkpoint(a, 3)
    m = MixedTokenDataset(stream(tmp_path, "a", 50), stream(tmp_path, "b", 33), .25, window=(2, 15))
    events = restore(m, parent, 3)
    take(m, 12)
    state = checkpoint(m, 15, events)
    assert restore(m, state, 3) == events
    state["data"][field] -= 1
    with pytest.raises(ValueError):
        restore(m, state, 3)
