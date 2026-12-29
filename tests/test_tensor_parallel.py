"""Tensor parallelism against the unsharded model, on CPU (gloo).

Checked:

- under TP x DP, the step's grads (the replicated QK-norm grads included) equal the unsharded model's grads averaged
  over the data-parallel batches, and every TP peer measures the same clip norm;
- a looped model shards each loop-shared module once: its logits and grads (a shared weight's grad is the sum over
  its passes, the shared QK norms included) equal the unsharded model's;
- TP peers read the same data partition (pure TP and TP x DP), DP replicas read distinct ones, and the rank-data
  guard runs over the DP replicas only: it passes on TP peers' identical batches and raises when two replicas share
  one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training import tensor_parallel as tpm

VOCAB, SEQ, BATCH = 256, 32, 2


def _cfg(**kw) -> KotodamaModelConfig:
    base = dict(hidden_size=64, num_layers=2, num_attention_heads=4, num_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=VOCAB, max_position_embeddings=64, attn_impl="sdpa",
                use_liger=False)
    base.update(kw)
    return KotodamaModelConfig(**base)


def _build(cfg: KotodamaModelConfig, seed: int = 0) -> KotodamaModel:
    torch.manual_seed(seed)
    return KotodamaModel(cfg).float()


def _batch(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, VOCAB, (BATCH, SEQ), generator=g)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def _init(rank: int, world: int, init_file: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)


def _spawn(fn, world: int, tmp_path: Path, *args) -> None:
    mp.spawn(fn, args=(world, str(tmp_path / "pg-init"), *args), nprocs=world, join=True)


def _shard_slice(full: torch.Tensor, p: torch.nn.Parameter) -> torch.Tensor:
    """This rank's slice of an unsharded tensor, for a TP-sharded param ``p``."""
    n = p.shape[p._tp_shard_dim]
    return full.narrow(p._tp_shard_dim, p._tp_rank * n, n)


# ── TP x DP: the step's grads ───────────────────────────────────────────────


def _hybrid_grads_worker(rank: int, world: int, init_file: str) -> None:
    from kotodama.training.train import finish_step_grads

    _init(rank, world, init_file)
    try:
        tp_group, dp_group = tpm.create_process_groups(world, 2)
        cfg = _cfg()
        ref = _build(cfg)
        for b in (0, 1):  # the unsharded model, grads averaged over the two DP replicas' batches
            x = _batch(100 + b)
            (ref(x, labels=x)["loss"] / 2).backward()
        ref_params = dict(ref.named_parameters())

        model = _build(cfg)
        tpm.apply_tensor_parallelism(model, tp_group)
        ddp = DDP(model, process_group=dp_group)
        x = _batch(100 + dist.get_rank(dp_group))
        ddp(x, labels=x)["loss"].backward()
        norm = finish_step_grads(ddp, model, tp_group, gradient_clip=1e9, use_fsdp2=False)

        for name, p in model.named_parameters():
            want = ref_params[name].grad
            if hasattr(p, "_tp_shard_dim"):
                want = _shard_slice(want, p)
            assert _rel(p.grad, want) < 1e-4, (rank, name, _rel(p.grad, want))
        ref_norm = torch.sqrt(sum(p.grad.float().norm() ** 2 for p in ref.parameters()))
        assert abs(float(norm) - float(ref_norm)) / float(ref_norm) < 1e-5, (float(norm), float(ref_norm))
        peers = [torch.zeros(1) for _ in range(2)]
        dist.all_gather(peers, torch.tensor([float(norm)]), group=tp_group)
        assert peers[0].item() == peers[1].item(), [t.item() for t in peers]
    finally:
        dist.destroy_process_group()


def test_tp_dp_grads_equal_unsharded_dp_average(tmp_path):
    _spawn(_hybrid_grads_worker, 4, tmp_path)


# ── looped layers ───────────────────────────────────────────────────────────


def _looped_worker(rank: int, world: int, init_file: str) -> None:
    from kotodama.training.train import finish_step_grads

    _init(rank, world, init_file)
    try:
        tp_group, _ = tpm.create_process_groups(world, world)
        cfg = _cfg(num_layers=4, loop_start=1, loop_len=1, loop_times=3)
        ref = _build(cfg)
        x = _batch(3)
        ref_out = ref(x, labels=x)
        ref_out["loss"].backward()
        ref_params = dict(ref.named_parameters())

        model = _build(cfg)
        assert model.layers[1].attn is model.layers[2].attn is model.layers[3].attn
        tpm.apply_tensor_parallelism(model, tp_group)
        q = model.layers[1].attn.q_proj.weight
        assert tuple(q.shape) == (cfg.num_attention_heads * cfg.head_dim // world, cfg.hidden_size), q.shape
        out = model(x, labels=x)
        assert _rel(out["logits"], ref_out["logits"]) < 1e-5, _rel(out["logits"], ref_out["logits"])
        out["loss"].backward()
        finish_step_grads(model, model, tp_group, gradient_clip=0.0, use_fsdp2=False)
        for name, p in model.named_parameters():
            want = ref_params[name].grad
            if hasattr(p, "_tp_shard_dim"):
                want = _shard_slice(want, p)
            assert _rel(p.grad, want) < 1e-4, (rank, name, _rel(p.grad, want))
    finally:
        dist.destroy_process_group()


def test_looped_model_shards_shared_modules_once(tmp_path):
    _spawn(_looped_worker, 2, tmp_path)


# ── data partition and the rank-data guard ──────────────────────────────────


def _data_worker(rank: int, world: int, init_file: str, tp_size: int, data_path: str) -> None:
    from kotodama.data.dataset import TokenizedDataset
    from kotodama.training.train import check_rank_batches_distinct, data_parallel_rank

    _init(rank, world, init_file)
    try:
        tp_group, dp_group = tpm.create_process_groups(world, tp_size)
        dp_size = world // tp_size
        dp_rank = data_parallel_rank(rank, dp_group)
        assert dp_rank == rank // tp_size, (rank, dp_rank)

        ds = TokenizedDataset(path=data_path, seq_len=16, rank=dp_rank, world_size=dp_size, seed=42)
        first = torch.as_tensor(np.asarray(next(iter(ds)))).reshape(1, -1).to(torch.int64)
        assert first.numel() == 16, first.shape
        mine = check_rank_batches_distinct(first, dp_group, torch.device("cpu"), step=0, micro=0)
        assert len(mine) == dp_size
        peers = [torch.empty_like(first) for _ in range(tp_size)]
        dist.all_gather(peers, first, group=tp_group)
        assert all(torch.equal(t, first) for t in peers), "TP peers must read the same batch"

        if dp_size > 1:  # two DP replicas holding one batch: the guard raises on every rank
            with pytest.raises(RuntimeError, match="hold the same micro-batch"):
                check_rank_batches_distinct(_batch(0), dp_group, torch.device("cpu"), step=0, micro=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world,tp_size", [(2, 2), (4, 2)])
def test_tp_peers_share_data_and_the_guard_spans_dp_only(tmp_path, world, tp_size):
    path = tmp_path / "toy.bin"
    np.arange(64 * 16, dtype=np.uint16).tofile(path)
    _spawn(_data_worker, world, tmp_path, tp_size, str(path))
