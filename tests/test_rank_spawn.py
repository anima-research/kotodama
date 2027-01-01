"""spawn_ranks ends successful ranks at os._exit and still reports a rank that raises."""
from __future__ import annotations

import weakref
from pathlib import Path
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

import rank_spawn
from rank_spawn import spawn_ranks


def _write(rank: int, out: str) -> None:
    Path(out, f"rank{rank}.txt").write_text(f"done {rank}")


def _fail_on_one(rank: int, out: str) -> None:
    if rank == 1:
        raise ValueError("rank one fails")
    Path(out, f"rank{rank}.txt").write_text(f"done {rank}")


def test_successful_ranks_finish_their_work(tmp_path) -> None:
    spawn_ranks(_write, args=(str(tmp_path),), nprocs=2)
    assert sorted(p.read_text() for p in tmp_path.glob("rank*.txt")) == ["done 0", "done 1"]


def test_a_failing_rank_still_fails_the_spawn(tmp_path) -> None:
    with pytest.raises(mp.ProcessRaisedException, match="rank one fails"):
        spawn_ranks(_fail_on_one, args=(str(tmp_path),), nprocs=2)


def test_group_outlives_rank_locals_and_closes_before_exit(monkeypatch) -> None:
    events = []

    class Local:
        pass

    def worker() -> None:
        nonlocal ref
        obj = Local()
        ref = weakref.ref(obj)
        events.append("worker")

    def close() -> None:
        assert ref is not None and ref() is None
        events.append("group")

    ref = None
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "destroy_process_group", close)
    monkeypatch.setattr(rank_spawn, "os", SimpleNamespace(_exit=lambda code: events.append(code)))
    rank_spawn.run_then_exit(worker)
    assert events == ["worker", "group", 0]


def test_a_rank_error_still_closes_the_group_and_propagates(monkeypatch) -> None:
    close, exit_rank = Mock(), Mock()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "destroy_process_group", close)
    monkeypatch.setattr(rank_spawn, "os", SimpleNamespace(_exit=exit_rank))
    with pytest.raises(ValueError, match="rank one fails"):
        rank_spawn.run_then_exit(_fail_on_one, 1, "")
    close.assert_called_once_with()
    exit_rank.assert_not_called()


def test_cleanup_errors_cannot_mark_a_rank_successful(monkeypatch) -> None:
    exit_rank = Mock()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "destroy_process_group", Mock(side_effect=RuntimeError("cleanup failed")))
    monkeypatch.setattr(rank_spawn, "os", SimpleNamespace(_exit=exit_rank))
    with pytest.raises(RuntimeError, match="cleanup failed"):
        rank_spawn.run_then_exit(lambda: None)
    exit_rank.assert_not_called()


def test_later_spawns_share_the_remaining_time(monkeypatch) -> None:
    clock = 12.0
    waits = []

    def join(timeout: float) -> bool:
        nonlocal clock
        waits.append(timeout)
        clock += 50
        return len(waits) >= 2

    monkeypatch.setattr(rank_spawn, "monotonic", lambda: clock)
    monkeypatch.setattr(mp, "spawn", lambda *a, **kw: SimpleNamespace(join=join))
    with rank_spawn.rank_deadline("resume"):
        spawn_ranks(_write)
        spawn_ranks(_write)
    assert waits == [300, 250, 200]


def test_an_expired_test_cannot_launch_another_group(monkeypatch) -> None:
    clock = 0.0
    start = Mock()
    monkeypatch.setattr(rank_spawn, "monotonic", lambda: clock)
    monkeypatch.setattr(mp, "spawn", start)
    with rank_spawn.rank_deadline("expired"):
        clock += 301
        with pytest.raises(TimeoutError, match="expired"):
            spawn_ranks(_write)
    start.assert_not_called()


def _stall_one(rank: int) -> None:
    if rank == 1:
        sleep(90)


def test_rank_timeout_identifies_and_reaps_a_late_worker(monkeypatch, request) -> None:
    original = mp.spawn
    children = []

    def start(*args, **kwargs):
        ctx = original(*args, **kwargs)
        children.extend(ctx.processes)
        # One rank has really exited. Expire the test clock while its peer is outstanding.
        children[0].join(60)
        assert children[0].exitcode == 0
        monkeypatch.setattr(rank_spawn, "monotonic", lambda: float("inf"))
        return ctx

    monkeypatch.setattr(mp, "spawn", start)
    with pytest.raises(TimeoutError) as caught:
        spawn_ranks(_stall_one, nprocs=2)
    detail = str(caught.value)
    assert request.node.nodeid in detail and "_stall_one" in detail
    assert f"rank 1 (pid {children[1].pid})" in detail and "rank 0" not in detail
    assert children[1].exitcode is not None and children[1].exitcode != 0
    assert not any(p.is_alive() for p in children)


def test_an_asynchronous_caller_owns_the_join(monkeypatch) -> None:
    start = Mock()
    monkeypatch.setattr(mp, "spawn", start)
    ctx = spawn_ranks(_write, args=("out",), nprocs=2, join=False)
    start.assert_called_once_with(rank_spawn._rank, args=(_write, ("out",)), nprocs=2, join=False)
    assert ctx is start.return_value
    ctx.join.assert_not_called()


def test_parent_interrupt_also_reaps_every_rank(monkeypatch) -> None:
    live, done = Mock(), Mock()
    live.is_alive.side_effect = [True, False]
    done.is_alive.return_value = False
    ctx = SimpleNamespace(processes=[live, done], join=Mock(side_effect=KeyboardInterrupt))
    monkeypatch.setattr(mp, "spawn", lambda *args, **kw: ctx)
    with pytest.raises(KeyboardInterrupt):
        spawn_ranks(_write, nprocs=2)
    live.kill.assert_called_once_with()
    done.kill.assert_not_called()
    for proc in ctx.processes:
        proc.join.assert_called_once_with(timeout=5)
