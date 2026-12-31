"""Training throughput excludes evals, probes and saves timed by SideTimer."""
from __future__ import annotations

import time

import pytest

from kotodama.training.train import SideTimer


def test_rates_divide_by_training_time_and_wall_time():
    timer = SideTimer()
    timer.seconds = 3.0
    r = timer.rates(tokens=21_000_000, steps=10, elapsed=75.0)
    assert r["tokens_per_sec"] == pytest.approx(21_000_000 / 72.0)
    assert r["tokens_per_sec_wall"] == pytest.approx(21_000_000 / 75.0)
    assert r["iters_per_sec"] == pytest.approx(10 / 72.0)
    assert r["step_time_s"] == pytest.approx(7.2)
    assert r["side_s"] == pytest.approx(3.0)
    assert timer.seconds == 0.0


def test_a_window_without_side_work_reads_the_same_both_ways():
    r = SideTimer().rates(tokens=1000, steps=4, elapsed=2.0)
    assert r["tokens_per_sec"] == pytest.approx(r["tokens_per_sec_wall"]) == pytest.approx(500.0)
    assert r["side_s"] == 0.0


def test_side_time_is_clamped_to_the_window():
    timer = SideTimer()
    timer.seconds = 9.0
    r = timer.rates(tokens=100, steps=1, elapsed=5.0)
    assert r["side_s"] == 5.0
    assert r["tokens_per_sec_wall"] == pytest.approx(20.0)


def test_blocks_accumulate_and_synchronize_on_both_sides():
    calls = []
    timer = SideTimer(sync=lambda: calls.append("sync"))
    with timer():
        calls.append("work")
        time.sleep(0.01)
    with timer():
        pass
    assert calls == ["sync", "work", "sync", "sync", "sync"]
    assert timer.seconds >= 0.01


def test_a_failing_block_still_counts_its_time():
    timer = SideTimer()
    with pytest.raises(RuntimeError):
        with timer():
            time.sleep(0.005)
            raise RuntimeError("eval failed")
    assert timer.seconds >= 0.005
