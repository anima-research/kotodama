"""HybridScheduler (kotodama.training.muon): the WSD multiplier is never negative, holds its end value past
total_steps, keeps every in-range step bitwise as the WSD formula gives it, and warns when the warmup runs past the
decay start."""
from __future__ import annotations

import logging

import pytest
import torch

from kotodama.training.muon import HybridScheduler, decay_start_step


def _sched(**kw) -> HybridScheduler:
    p = torch.nn.Parameter(torch.zeros(2, 2))
    return HybridScheduler(torch.optim.SGD([p], lr=0.02), torch.optim.SGD([p], lr=6e-4), **kw)


def _wsd(step: int, warmup: int, total: int, pct: float, kind: str) -> float:
    """The in-range WSD formula, written out independently of the class."""
    if step < warmup:
        return step / warmup
    start = decay_start_step(total, pct)
    if step < start:
        return 1.0
    progress = (step - start) / max(total - start, 1)
    if kind == "sqrt":
        return 1.0 - progress ** 0.5
    if kind == "linear":
        return 1.0 - progress
    return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())


@pytest.mark.parametrize("warmup,total,pct,kind", [
    (2000, 100000, 0.90, "sqrt"),   # the constructor defaults
    (500, 47683, 1.0, "cosine"),    # configs/tsumugi-1b.yaml
    (500, 14305, 0.80, "cosine"),   # configs/ladder-a0.yaml
    (200, 5000, 0.5, "linear"),
    (0, 2861, 0.0, "cosine"),       # configs/3b-chinchilla-decay.yaml
])
def test_in_range_multipliers_are_bitwise_the_wsd_formula(warmup, total, pct, kind):
    s = _sched(warmup_steps=warmup, total_steps=total, decay_start_pct=pct, decay_type=kind)
    for step in range(total + 1):
        assert s.get_lr_multiplier(step) == _wsd(step, warmup, total, pct, kind), step
    if warmup:
        assert s.get_lr_multiplier(0) == 0.0  # step 0 runs at lr 0 by design


@pytest.mark.parametrize("kind", ["sqrt", "linear", "cosine"])
def test_past_total_steps_the_multiplier_holds_its_end_value(kind):
    s = _sched(warmup_steps=10, total_steps=1000, decay_start_pct=0.9, decay_type=kind)
    end = s.get_lr_multiplier(1000)
    assert 0.0 <= end < 1e-6
    for step in (1001, 1100, 1500, 10_000):
        assert s.get_lr_multiplier(step) == end
    s.step(1500)
    assert all(g["lr"] >= 0 for g in s.muon_opt.param_groups + s.adamw_opt.param_groups)


def test_warmup_past_decay_start_warns_and_keeps_its_shape(caplog):
    with caplog.at_level(logging.WARNING, logger="kotodama.training.muon"):
        s = _sched(warmup_steps=500, total_steps=1000, decay_start_pct=0.3, decay_type="linear")
    assert any("runs past the decay start" in r.getMessage() for r in caplog.records)
    assert s.get_lr_multiplier(499) == 499 / 500
    assert s.get_lr_multiplier(500) == 1.0 - (500 - 300) / 700
    with caplog.at_level(logging.WARNING, logger="kotodama.training.muon"):
        caplog.clear()
        _sched(warmup_steps=500, total_steps=47683, decay_start_pct=1.0, decay_type="cosine")
    assert not caplog.records
