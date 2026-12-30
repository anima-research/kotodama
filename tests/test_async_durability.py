"""An async save may rotate a disk checkpoint only after publishing another disk checkpoint."""

from __future__ import annotations

import errno
import gc
import json
import sys
import weakref
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kotodama.training.checkpoint import AsyncCheckpointManager, CheckpointManager
from kotodama.training.muon import HybridScheduler
from rank_spawn import spawn_ranks  # noqa: E402


def _manager(root: Path, keep: int = 1, rank: int = 0) -> AsyncCheckpointManager:
    return AsyncCheckpointManager(root / "disk", rank=rank, keep_last_n=keep,
                                  shm_dir=str(root / "scratch"), compress=False)


def _parts():
    model = torch.nn.Linear(4, 4)
    first = torch.optim.SGD([model.weight], lr=0.1)
    second = torch.optim.AdamW([model.bias], lr=0.01)
    return model, first, second, HybridScheduler(first, second, warmup_steps=1, total_steps=10)


def _latest(manager: CheckpointManager) -> int:
    model, first, second, _ = _parts()
    state = manager.load_latest(model, first, second, torch.device("cpu"))
    assert state is not None
    return state["step"]


@pytest.mark.parametrize("keep", [1, 2])
def test_copy_failure_preserves_committed_steps(tmp_path, keep):
    mgr = _manager(tmp_path, keep)
    parts = _parts()
    for step in range(keep):
        mgr.save(step, *parts)
    mgr.shutdown()
    good = {p.name: p.read_bytes() for p in mgr.checkpoint_dir.iterdir()}
    assert len(good) == keep

    mgr = _manager(tmp_path, keep)
    with patch("shutil.copy2", side_effect=OSError(errno.ENOSPC, "disk full")):
        mgr.save(keep, *parts)
        with pytest.raises(RuntimeError, match="disk full"):
            mgr.shutdown()
    assert {p.name: p.read_bytes() for p in mgr.checkpoint_dir.iterdir()} == good
    assert _latest(mgr) == keep - 1


def test_failed_serialize_is_reported(tmp_path):
    mgr = _manager(tmp_path)
    with patch("torch.save", side_effect=RuntimeError("serialize failed")):
        mgr.save(4, *_parts())
        with pytest.raises(RuntimeError, match="serialize failed"):
            mgr.shutdown()
    assert not list(mgr.checkpoint_dir.iterdir())


@pytest.mark.parametrize("reopen", [True, False])
def test_repeat_step_counts_once(tmp_path, reopen):
    mgr = _manager(tmp_path)
    parts = _parts()
    mgr.save(3, *parts)
    if reopen:
        mgr.shutdown()
        mgr = _manager(tmp_path)
    mgr.save(3, *parts)
    mgr.shutdown()
    assert _latest(mgr) == 3
    assert len(list(mgr.checkpoint_dir.iterdir())) == 1


def test_scratch_only_step_cannot_evict_a_disk_save(tmp_path):
    mgr = _manager(tmp_path)
    mgr.shutdown()
    (mgr.shm_dir / "step_00000009.pt").write_bytes(b"incomplete")
    mgr = _manager(tmp_path)
    mgr.save(3, *_parts())
    mgr.shutdown()
    assert _latest(mgr) == 3


def test_a_newer_scratch_file_cannot_evict_a_blocking_stop_save(tmp_path):
    mgr = _manager(tmp_path)
    mgr.shutdown()
    (mgr.shm_dir / "step_00000004.pt").write_bytes(b"scratch")
    mgr = _manager(tmp_path)
    mgr.save_blocking(3, *_parts())
    mgr.shutdown()
    assert _latest(mgr) == 3


def test_distinct_steps_count_for_retention(tmp_path):
    mgr = _manager(tmp_path, keep=2)
    parts = _parts()
    for step in (1, 2, 2):
        mgr.save(step, *parts)
    mgr.shutdown()
    assert sorted(p.name for p in mgr.checkpoint_dir.iterdir()) == ["step_00000001.pt", "step_00000002.pt"]


def test_uncommitted_copy_survives_a_later_dated_scratch_file(tmp_path):
    mgr = _manager(tmp_path)
    (mgr.shm_dir / "step_00000009.pt").write_bytes(b"scratch")
    with patch("shutil.copy2", side_effect=OSError(errno.ENOSPC, "disk full")):
        mgr.save(3, *_parts())
        with pytest.raises(RuntimeError, match="disk full"):
            mgr.shutdown()
    assert (mgr.shm_dir / "step_00000003.pt").is_file()


def test_reduced_retention_applies_only_on_success(tmp_path):
    mgr = _manager(tmp_path, keep=2)
    parts = _parts()
    mgr.save(1, *parts)
    mgr.save(2, *parts)
    mgr.shutdown()
    mgr = _manager(tmp_path, keep=1)
    with patch("shutil.copy2", side_effect=OSError(errno.ENOSPC, "disk full")):
        mgr.save(3, *parts)
        with pytest.raises(RuntimeError, match="disk full"):
            mgr.shutdown()
    assert sorted(p.name for p in mgr.checkpoint_dir.iterdir()) == ["step_00000001.pt", "step_00000002.pt"]


def test_sync_retains_by_step_and_ignores_unrelated_files(tmp_path):
    mgr = CheckpointManager(tmp_path, keep_last_n=1)
    old = tmp_path / "step_9.pt"
    old.write_bytes(b"old")
    backup = tmp_path / "step_owner.pt"
    backup.write_bytes(b"owned")
    path = mgr.save(10, *_parts())
    assert path.is_file() and _latest(mgr) == 10
    assert not old.exists()
    assert backup.read_bytes() == b"owned"


def test_rotation_counts_existing_compressed_steps_and_keeps_anchors(tmp_path):
    mgr = _manager(tmp_path, keep=2)
    mgr.shutdown()
    old = mgr.checkpoint_dir / "step_00000001.pt.zst"
    old.write_bytes(b"compressed")
    anchor = mgr.checkpoint_dir / "anchors" / old.name
    anchor.parent.mkdir()
    anchor.write_bytes(b"anchor")
    mgr = _manager(tmp_path, keep=2)
    mgr.save(2, *_parts())
    mgr.save(3, *_parts())
    mgr.shutdown()
    assert not old.exists()
    assert anchor.read_bytes() == b"anchor"
    assert sorted(p.name for p in mgr.checkpoint_dir.glob("*.pt")) == ["step_00000002.pt", "step_00000003.pt"]
    assert _latest(mgr) == 3


def _disk_failure_worker(rank: int, root: Path) -> None:
    dist.init_process_group("gloo", init_method=f"file://{root / 'rdv'}", rank=rank, world_size=2)
    try:
        mgr = _manager(root, rank=rank)
        with patch("shutil.copy2", side_effect=OSError(errno.ENOSPC, "disk full")):
            mgr.save(1, *_parts())
            with pytest.raises(RuntimeError, match="disk full"):
                mgr.shutdown()
    finally:
        dist.destroy_process_group()


def test_both_ranks_learn_of_background_failure(tmp_path):
    spawn_ranks(_disk_failure_worker, args=(tmp_path,), nprocs=2)


@pytest.fixture()
def cpu_args(tmp_path, monkeypatch):
    """Run real steps and prefetch on CPU, replacing GPU setup, counters and the remote metrics sink."""
    from kotodama.training import train as tr

    monkeypatch.setattr(tr, "setup_distributed", lambda: (0, 1, 0))
    monkeypatch.setattr(tr, "setup_logging", lambda rank: None)
    monkeypatch.setattr(tr, "hm_config", lambda *args, **kw: None)
    monkeypatch.setattr(tr, "hm_log", lambda *args, **kw: None)
    monkeypatch.setattr(tr, "torch", Mock(wraps=torch))
    tr.torch.device.return_value = torch.device("cpu")
    tr.torch.autocast.side_effect = lambda *args, **kw: nullcontext()
    tr.torch.cuda.max_memory_allocated.return_value = 0
    tr.torch.cuda.memory_reserved.return_value = 0
    tr.torch.bfloat16, tr.torch.float32, tr.torch.Tensor = torch.bfloat16, torch.float32, torch.Tensor
    tr.torch.float64, tr.torch.long, tr.torch.int64 = torch.float64, torch.long, torch.int64
    monkeypatch.setitem(tr.MODEL_CONFIGS, "smoke", dict(
        hidden_size=32, num_layers=2, num_attention_heads=2, num_kv_heads=1, head_dim=16,
        intermediate_size=64, vocab_size=64, max_position_embeddings=32))
    data = tmp_path / "data.bin"
    np.random.default_rng(17).integers(1, 64, size=1024, dtype=np.uint16).tofile(data)
    monkeypatch.setattr(sys, "argv", [
        "train", "--model_size", "smoke", "--data_path", str(data), "--sequence_length", "8",
        "--micro_batch_size", "2", "--global_batch_tokens", "32", "--total_steps", "5", "--warmup_steps", "2",
        "--checkpoint_dir", str(tmp_path / "run"), "--checkpoint_shm_dir", str(tmp_path / "shm"),
        "--keep_checkpoints", "1", "--save_every", "2", "--async_checkpoint", "--muon_fp32_master",
        "--attn_impl", "sdpa", "--no_compile", "--no_attn_res", "--manual_gc_interval", "0",
        "--rank_data_guard_steps", "0", "--stop_file", str(tmp_path / "STOP")])
    args = tr.parse_args()
    args.checkpoint_compress = False
    callbacks = gc.callbacks.copy()
    try:
        yield args
    finally:
        gc.callbacks[:] = callbacks


def test_trainer_saves_one_final_step_and_acknowledges_a_stop_after_shutdown(cpu_args, tmp_path, monkeypatch):
    from kotodama.training import train as tr

    args = cpu_args
    calls = []
    save = AsyncCheckpointManager.save
    shutdown = AsyncCheckpointManager.shutdown

    def record_save(self, *values, **kw):
        calls.append(kw["step"])
        return save(self, *values, **kw)

    def record_shutdown(self):
        shutdown(self)
        calls.append("drained")

    monkeypatch.setattr(AsyncCheckpointManager, "save", record_save)
    monkeypatch.setattr(AsyncCheckpointManager, "shutdown", record_shutdown)
    monkeypatch.setattr(tr, "mark_stop_saved", lambda *args: calls.append("ack"))
    tr.train(args)
    assert calls == [2, 4, "drained"]
    final = tmp_path / "run" / "step_00000004.pt"
    assert torch.load(final, weights_only=False)["data"]["position"] == 20
    args.stop_at_step = 2
    calls.clear()
    tr.train(args)
    assert calls == ["drained"]
    assert list(final.parent.iterdir()) == [final]
    args.checkpoint_dir = str(tmp_path / "stopped")
    args.stop_at_step = None
    calls.clear()
    monkeypatch.setattr(tr, "any_rank_stopping", Mock(side_effect=[False, False, True]))
    tr.train(args)
    assert calls == [2, "drained", "ack"]
    assert (tmp_path / "stopped" / "step_00000002.pt").exists()


@pytest.mark.parametrize("handoff", ["resume_weights", "resume_warm", "resume_nca", "full"])
def test_loaded_weights_are_released_before_training(cpu_args, tmp_path, monkeypatch, handoff):
    from kotodama.training import train as tr

    args = cpu_args
    args.async_checkpoint = False
    args.stop_at_step = 2
    tr.train(args)
    source = tmp_path / "run" / "step_00000001.pt"
    if handoff != "full":
        args.checkpoint_dir = str(tmp_path / "other")
        if handoff == "resume_nca":
            Path(args.checkpoint_dir).mkdir()
            (Path(args.checkpoint_dir) / "step_owner.pt").write_bytes(b"unmanaged")
        setattr(args, handoff, str(source))
    args.stop_at_step = 3
    released = []
    original_load = torch.load
    original_forward = tr.KotodamaModel.forward

    def track(path, *a, **kw):
        obj = original_load(path, *a, **kw)
        if Path(path) == source:
            released.extend(weakref.ref(t.untyped_storage()) for t in obj["model"].values())
            if handoff != "full":
                for opt in ("muon_optimizer", "adamw_optimizer"):
                    for row in obj[opt]["state"].values():
                        released.extend(weakref.ref(x.untyped_storage()) for x in row.values()
                                        if isinstance(x, torch.Tensor))
        return obj

    def observe(self, *a, **kw):
        if released:
            assert all(ref() is None for ref in released)
            released.clear()
            calls.append(True)
        return original_forward(self, *a, **kw)

    calls = []
    monkeypatch.setattr(torch, "load", track)
    monkeypatch.setattr(tr.KotodamaModel, "forward", observe)
    tr.train(args)
    assert calls == [True]


def test_trainer_uses_recorded_eos_for_both_training_sources_and_eval(cpu_args, tmp_path, monkeypatch):
    from kotodama.training import train as tr

    for name, first in (("data", 10), ("extra", 20), ("valid", 30)):
        ids = np.tile(np.array([first, 2, 3, 7, 4, 5, 6, 7], dtype=np.uint16), 128)
        ids.tofile(tmp_path / f"{name}.bin")
        (tmp_path / f"{name}.bin.json").write_text(json.dumps({"eos_id": 7, "tokens": len(ids)}))
    args = cpu_args
    args.doc_masking = True
    args.mix_data_path = str(tmp_path / "extra.bin")
    args.mix_fraction = .25
    args.eval_data_path = str(tmp_path / "valid.bin")
    args.eval_every = 2
    args.eval_batches = 1
    seen = set()
    forward = tr.KotodamaModel.forward

    def verify(model, ids, *values, **kw):
        seen.update(ids[:, 0].tolist())
        expected = [0, 1, 2, 3] * 2
        assert kw["position_ids"].tolist() == [expected] * ids.shape[0]
        assert kw["cu_seqlens"].tolist() == list(range(0, ids.numel() + 1, 4))
        return forward(model, ids, *values, **kw)

    monkeypatch.setattr(tr.KotodamaModel, "forward", verify)
    tr.train(args)
    assert seen == {10, 20, 30}


def test_exact_completion_honors_requested_upload_without_rewriting(cpu_args, tmp_path, monkeypatch):
    from kotodama.training import train as tr

    stub = Mock()
    monkeypatch.setattr(tr, "_upload_checkpoint_to_hf", stub)
    args = cpu_args
    args.hf_upload_repo = "test-only"
    tr.train(args)
    path = tmp_path / "run" / "step_00000004.pt"
    saved = path.stat().st_mtime_ns
    assert stub.call_count == 1
    tr.train(args)
    assert path.stat().st_mtime_ns == saved
    assert stub.call_count == 2
    assert stub.call_args.kwargs["step"] == 4
    args.stop_at_step = 2
    tr.train(args)
    assert stub.call_count == 2

def test_ramped_progress_uses_consumed_tokens_and_reports_the_stop(cpu_args, monkeypatch, caplog):
    """The log at step four spans four batches of different sizes. The stop leaves a single-step last log."""
    from kotodama.training import train as tr

    args = cpu_args
    args.total_steps = 8
    args.stop_at_step = 6
    args.global_batch_tokens = 64
    args.batch_ramp_initial = 0.25
    args.batch_ramp_pct = 0.5
    args.save_every = 0
    args.log_every = 4
    args.wandb = True
    sink = Mock()
    panels = {}
    config = {}
    logger = Mock(return_value=sink)
    monkeypatch.setattr(tr, "WandbLogger", logger)
    monkeypatch.setattr(tr, "hm_config", config.update)
    monkeypatch.setattr(tr, "hm_log", lambda step, **kw: panels.setdefault(step, {}).update(kw))
    with caplog.at_level("INFO", logger=tr.logger.name):
        tr.train(args)
    assert [panels[s]["tokens_seen"] for s in (0, 4, 5)] == [16, 176, 240]
    for record in (config, logger.call_args.kwargs["config"]):
        assert record["scheduled_tokens"] == 368
        assert record["tokens_at_start"] == 0
        assert record["planned_run_tokens"] == 240
        assert record["planned_end_tokens"] == panels[5]["tokens_seen"]
    assert config["total_tokens"] == args.total_tokens
    assert logger.call_args.kwargs["config"]["total_tokens"] == 8 * 64
    wb_logs = {c.args[0]: c.args[1] for c in sink.log_custom.call_args_list if "perf/mfu" in c.args[1]}
    for s, steps, tokens in [(4, 4, 160), (0, 1, 16), (5, 1, 64)]:
        v = panels[s]
        assert v["perf/tokens_per_sec"] * v["perf/step_time_s"] * steps == pytest.approx(tokens)
        assert v["train/log_window_steps"] == wb_logs[s]["train/log_window_steps"] == steps
        assert v["train/log_window_tokens"] == wb_logs[s]["train/log_window_tokens"] == tokens
    assert any("Training complete: 6 steps" in line and "schedule 8" in line and "no checkpoint" in line
               for line in caplog.messages)


def test_first_log_after_resume_counts_only_new_batches(cpu_args, monkeypatch):
    from kotodama.training import train as tr

    args = cpu_args
    args.log_every = 4
    args.stop_at_step = 3
    tr.train(args)
    args.stop_at_step = 5
    panels = {}
    config = {}
    monkeypatch.setattr(tr, "hm_config", config.update)
    monkeypatch.setattr(tr, "hm_log", lambda step, **kw: panels.setdefault(step, {}).update(kw))
    tr.train(args)
    assert panels[4]["tokens_seen"] == 160
    assert config["scheduled_tokens"] == config["planned_end_tokens"] == 160
    assert config["tokens_at_start"] == 96 and config["planned_run_tokens"] == 64
    assert panels[4]["train/log_window_steps"] == 2
    assert panels[4]["train/log_window_tokens"] == 64


def test_shutdown_error_prevents_completion_message(cpu_args, monkeypatch, caplog):
    from kotodama.training import train as tr

    shutdown = AsyncCheckpointManager.shutdown

    def fail_after_drain(manager):
        shutdown(manager)
        raise OSError(errno.EIO, "cannot finish publication")

    monkeypatch.setattr(AsyncCheckpointManager, "shutdown", fail_after_drain)
    with caplog.at_level("INFO", logger=tr.logger.name):
        with pytest.raises(OSError, match="cannot finish publication"):
            tr.train(cpu_args)
    assert not any(line.startswith("Training complete:") for line in caplog.messages)


@pytest.mark.parametrize("start, end", [(0, 0), (0, 1), (3, 7), (3, 18), (10, 29), (20, 32), (32, 32)])
@pytest.mark.parametrize("accum, initial, ramp", [(1, .25, .5), (8, .25, .5), (4, 1., .1), (3, .5, 0.)])
def test_token_plan_counts_only_remaining_updates_from_the_saved_counter(start, end, accum, initial, ramp):
    from kotodama.training import train as tr

    calls = [16 * tr._compute_grad_accum_for_step(i, 32, accum, initial, ramp) for i in range(32)]
    # A checkpoint can have consumed a different prefix from the schedule it branches into.
    previous = 12345 if start else 0
    remaining = sum(calls[start:end])
    counts = tr._token_plan(total_steps=32, loop_end=end, start_step=start, tokens_at_start=previous,
                            full_accum=accum, global_micro_tokens=16, initial_fraction=initial, ramp_pct=ramp)
    assert counts == {"scheduled_tokens": sum(calls), "tokens_at_start": previous,
                      "planned_run_tokens": remaining, "planned_end_tokens": previous + remaining}


@pytest.mark.parametrize("prefetch", [0, 2])
def test_full_resume_reproduces_the_next_optimizer_draw_with_a_periodic_eval(cpu_args, tmp_path, monkeypatch, prefetch):
    from kotodama.training import muon, train as tr

    args = cpu_args
    args.prefetch_batches = prefetch
    args.eval_data_path = args.data_path
    args.eval_every, args.eval_batches = 2, 1
    args.total_steps = 6
    trace = []
    step = muon.MasterAdamW.step
    evaluate = tr.held_out_loss

    def stochastic(*a, **kw):
        trace.append(torch.randint(0, 1000000, (7,)))
        return step(*a, **kw)

    def measured(*a, **kw):
        # Periodic evaluation follows the save. A diagnostic draw must not shift the next training step.
        torch.rand(5)
        return evaluate(*a, **kw)

    monkeypatch.setattr(muon.MasterAdamW, "step", stochastic)
    monkeypatch.setattr(tr, "held_out_loss", measured)
    args.checkpoint_dir = str(tmp_path / "single")
    tr.train(args)
    expected = torch.stack(trace)
    assert len(trace) == 6

    args.checkpoint_dir = str(tmp_path / "split")
    trace.clear()
    args.stop_at_step = 3
    tr.train(args)
    assert len(trace) == 3
    torch.rand(1)
    args.stop_at_step = None
    # Setup during resume can consume randomness after the model and optimizers have been read.
    monkeypatch.setattr(tr, "hm_config", lambda *a, **kw: torch.rand(11))
    tr.train(args)
    assert torch.equal(torch.stack(trace), expected)
    checkpoint = torch.load(tmp_path / "split" / "step_00000005.pt", weights_only=True)
    assert checkpoint["rank_rng"]["version"] == 1
    assert len(checkpoint["rank_rng"]["ranks"]) == 1


def test_scheduled_averages_across_restart_and_refuse_warm_import(cpu_args, tmp_path):
    from kotodama import ckpt
    from kotodama.training import train as tr

    args = cpu_args
    args.save_schedule = "32:end"
    args.total_steps = 6
    args.warmup_steps = 1
    args.decay_start_pct = .7
    args.stop_at_step = 3
    tr.train(args)
    args.stop_at_step = None
    tr.train(args)
    snapshots = sorted((tmp_path / "run/weights").glob("*.pt"))
    assert len(snapshots) == 6
    reads = [ckpt.load(p) for p in snapshots]
    assert [r["snapshot"]["phase"] for r in reads] == ["warmup", "plateau", "plateau", "plateau", "decay", "decay"]
    assert [len(r["training_lineage"]) for r in reads] == [1, 1, 1, 2, 2, 2]
    assert reads[3]["training_lineage"][1][1:] == (3, 96)
    out = ckpt.load(ckpt.average(snapshots[1:4], tmp_path / "p.pt"))
    assert out["average"]["steps"] == [1, 2, 3]
    decayed = ckpt.load(ckpt.average(snapshots[4:], tmp_path / "d.pt"))
    assert decayed["average"]["phase"] == "decay"
    with pytest.raises(ValueError, match="phase"):
        ckpt.average(snapshots[3:], tmp_path / "mixed.pt")
    args.checkpoint_dir = str(tmp_path / "warm")
    args.resume_warm = str(snapshots[1])
    args.stop_at_step = 4
    tr.train(args)
    changed = sorted((tmp_path / "warm/weights").glob("*.pt"))[-1]
    with pytest.raises(ValueError, match="lineage"):
        ckpt.average([snapshots[1], changed], tmp_path / "bad.pt")


@pytest.mark.parametrize("change", ["lr", "skip_decay", "rng", "batch"])
def test_a_changed_training_regime_resets_the_averaging_window(cpu_args, tmp_path, change):
    from kotodama import ckpt
    from kotodama.training import train as tr

    args = cpu_args
    args.save_schedule = "32:end"
    args.total_steps = 8
    args.warmup_steps = 1
    args.decay_start_pct = 1.
    args.stop_at_step = 3
    tr.train(args)
    first = sorted((tmp_path / "run/weights").glob("*.pt"))[-1]
    if change == "lr":
        args.adamw_lr *= 2
    elif change == "skip_decay":
        args.decay_start_pct = .25
        args.stop_at_step = 5
        tr.train(args)
        args.decay_start_pct = 1.
    elif change == "rng":
        args.reset_rng_on_resume = True
    else:
        args.global_batch_tokens *= 2
    args.stop_at_step = None
    tr.train(args)
    *_, left, end = sorted((tmp_path / "run/weights").glob("*.pt"))
    assert ckpt.load(first)["snapshot"]["phase"] == ckpt.load(end)["snapshot"]["phase"] == "plateau"
    with pytest.raises(ValueError, match="lineage"):
        ckpt.average([first, end], tmp_path / "mixed.pt")
    ckpt.average([left, end], tmp_path / "valid.pt")
