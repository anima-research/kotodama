"""train.held_out_loss (the --eval_every loss): every rank returns the mean over every rank's batches, not its own
shard's, and the forward gets the FlexAttention block mask the training forward gets. Two gloo processes on CPU."""
from __future__ import annotations

import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training import train

WORLD = 2
N_BATCHES = 3


def _model() -> KotodamaModel:
    torch.manual_seed(0)
    return KotodamaModel(KotodamaModelConfig(
        hidden_size=64, num_layers=2, num_attention_heads=4, num_kv_heads=2, head_dim=16, intermediate_size=128,
        vocab_size=256, attn_impl="sdpa", use_liger=False,
    )).eval()


def _batches(rank: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(100 + rank)
    # rank 1's shard is skewed (a narrow token range), so its loss differs from rank 0's
    hi = 256 if rank == 0 else 8
    return [torch.randint(0, hi, (2, 16), generator=g) for _ in range(N_BATCHES)]


def _free_port() -> int:
    """A port the OS reports free: parallel test workers each get their own rendezvous port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, port: int, out_dir: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        res = train.held_out_loss(_model(), iter(_batches(rank)), N_BATCHES, torch.device("cpu"))
        torch.save(res, Path(out_dir) / f"eval{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_every_rank_reports_the_global_eval_loss(tmp_path):
    port = _free_port()
    mp.spawn(_worker, args=(port, str(tmp_path)), nprocs=WORLD, join=True)
    model = _model()
    with torch.no_grad():
        per_rank = [[float(model(b, labels=b)["loss"]) for b in _batches(r)] for r in range(WORLD)]
    want = sum(sum(x) for x in per_rank) / (WORLD * N_BATCHES)
    assert abs(sum(per_rank[0]) / N_BATCHES - want) > 1e-3  # rank 0's own shard alone is not the answer
    for r in range(WORLD):
        loss, count = torch.load(tmp_path / f"eval{r}.pt")
        assert count == WORLD * N_BATCHES
        assert abs(loss - want) < 1e-5


class _RecordingModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[object] = []

    def forward(self, input_ids, labels=None, block_mask=None, **kw):  # noqa: ANN001,ANN201
        self.seen.append(block_mask)
        return {"loss": torch.tensor(1.0)}


class _Builder:
    def __init__(self) -> None:
        self.calls: list[torch.Tensor] = []

    def build(self, position_ids: torch.Tensor) -> str:
        self.calls.append(position_ids)
        return f"mask{len(self.calls)}"


def test_forward_gets_the_block_mask_built_from_position_ids():
    pos = torch.arange(8).repeat(1, 2)
    batches = iter([{"input_ids": torch.zeros(1, 16, dtype=torch.long), "position_ids": pos,
                     "cu_seqlens": torch.tensor([0, 8, 16], dtype=torch.int32), "max_seqlen": 8}] * 2)
    model, builder = _RecordingModel(), _Builder()
    assert train.held_out_loss(model, batches, 5, torch.device("cpu"), builder) == (1.0, 2)
    assert model.seen == ["mask1", "mask2"]
    assert all(torch.equal(p, pos) for p in builder.calls)
    assert train.held_out_loss(_RecordingModel(), iter([]), 5, torch.device("cpu")) is None
