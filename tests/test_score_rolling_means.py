"""Milestone planning for rolling-mean binding reads."""
from __future__ import annotations

import pytest

from scripts.eval.score_rolling_means import Snapshot, label, parse_tokens, plan


def _snaps(tokens: list[int], phase: str = "plateau") -> list[Snapshot]:
    return [Snapshot(f"step_{i}.pt", i, t, phase) for i, t in enumerate(tokens)]


def test_parse_tokens_scales_and_refuses_nonpositive():
    assert parse_tokens("10B") == 10**10
    assert parse_tokens("250m") == 250 * 10**6
    assert parse_tokens("1234") == 1234
    with pytest.raises(ValueError):
        parse_tokens("0")


def test_plan_takes_the_k_latest_snapshots_at_or_before_each_milestone():
    snaps = _snaps([1, 2, 3, 4, 5, 6, 7, 8])
    out = plan(snaps, every=4, k=3)
    assert [m for m, _, _ in out] == [4, 8]
    assert [s.tokens for s in out[0][1]] == [2, 3, 4]
    assert [s.tokens for s in out[1][1]] == [6, 7, 8]


def test_plan_reports_short_windows_and_phase_crossings():
    snaps = _snaps([1, 2, 3, 4]) + [Snapshot("step_d.pt", 9, 5, "decay"), Snapshot("step_e.pt", 10, 6, "decay")]
    out = plan(snaps, every=2, k=3)
    assert out[0][1] is None and "only 2" in out[0][2]
    assert out[1][1] is not None
    assert out[2][1] is None and "crosses phases" in out[2][2]


def test_plan_needs_two_or_more_snapshots_per_mean():
    with pytest.raises(ValueError):
        plan(_snaps([1, 2]), every=1, k=1)


def test_label_reads_in_billions():
    assert label(10**10) == "10B"
    assert label(2_500_000_000) == "2.5B"
