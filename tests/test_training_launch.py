"""Training ranks must agree before they split into groups or touch the model and optimizers."""
from __future__ import annotations

from datetime import timedelta
import sys
from unittest.mock import patch

import pytest
import torch.distributed as dist

from kotodama.training import train
from rank_spawn import spawn_ranks


class ModelReached(Exception):
    """Stop at the first model operation. This test never allocates a model."""


def _launch(rank: int, method: str) -> None:
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=method, timeout=timedelta(seconds=45))
    try:
        with (patch.object(sys, "argv", ["train", "--total_steps", "8", "--stop_at_step", "4"]),
              patch.object(train, "setup_distributed", return_value=(rank, 2, rank)),
              patch.object(train, "setup_logging"),
              patch.object(train, "build_model_config", side_effect=ModelReached)):
            args = train.parse_args()
            for field, value in (
                ("stop_at_step", 5), ("total_steps", 9), ("save_every", 71),
                ("fork_data_at_step", 3), ("reset_rng_on_resume", True), ("resume_mix_policy", "restart"),
                ("geo_monitor", not args.geo_monitor), ("clip_norm_fp32", not args.clip_norm_fp32),
                ("eval_data_path", "local-test.bin"), ("stop_file", "requested"),
                ("tp_size", 2), ("new_training_switch", True),
            ):
                changed = {field: value} if rank else {}
                with patch.dict(vars(args), changed), pytest.raises(RuntimeError, match=field) as caught:
                    train.train(args)
                assert "local-test.bin" not in str(caught.value)
            with patch.dict(vars(args), {"unserializable": object()} if rank else {}):
                with pytest.raises(RuntimeError, match="non-serializable"):
                    train.train(args)
            # Per-host staging paths may differ. Stream contents have a separate agreement check.
            args.config = f"local-{rank}.yaml"
            args.data_path = f"local-{rank}.bin"
            args.checkpoint_shm_dir = f"cache-{rank}"
            args.substitute_source = f"code=local-{rank}.bin"
            with pytest.raises(ModelReached):
                train.train(args)
            for replacement in ("books=local-1.bin", "code"):
                if rank:
                    args.substitute_source = replacement
                with pytest.raises(RuntimeError, match="substitute_source"):
                    train.train(args)
    finally:
        dist.destroy_process_group()


def test_mixed_launch_refused_before_model_construction(gloo_init_method):
    spawn_ranks(_launch, (gloo_init_method,), nprocs=2)
