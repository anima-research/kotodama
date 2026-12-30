"""MX region compilation must not detach AttnRes from downstream layers."""

from __future__ import annotations

from argparse import Namespace
import logging
from unittest.mock import patch

import pytest
import torch
from torch._dynamo import config as dynamo_config

from kotodama.training import train


def _options(**overrides):
    defaults = dict(compile=True, attn_res=True, fp8=True, fp8_recipe="mxfp8", fsdp2=False, tp_size=1)
    return Namespace(**(defaults | overrides))


@pytest.mark.parametrize("regional", [True, False])
@pytest.mark.parametrize("energy", [0, 2])
def test_partition_policy_survives_the_lazy_call_and_restores(regional, energy, caplog):
    args = _options(compile_regional=regional, attn_res_energy_steps=energy)
    caplog.set_level(logging.INFO, logger=train.__name__)

    class EndProbe(Exception):
        pass

    def before_model(_args):
        assert dynamo_config.optimize_ddp is False
        raise EndProbe()

    with (dynamo_config.patch(optimize_ddp=True), patch.object(train, "validate_fsdp2_args"),
          patch.object(train, "setup_distributed", return_value=(0, 2, 0)),
          patch.object(train, "_check_training_launch"), patch.object(train, "setup_logging"),
          patch.object(train, "build_model_config", side_effect=before_model)):
        args.model_size = "smoke"
        with pytest.raises(EndProbe):
            train.train(args)
        assert dynamo_config.optimize_ddp is True
        assert "MXFP8" in caplog.text and "routing" in caplog.text
        with train.ddp_compile_context(args, 2):
            assert dynamo_config.optimize_ddp is False
        assert dynamo_config.optimize_ddp is True


@pytest.mark.parametrize(("world", "overrides"), [
    (1, {}), (2, {"tp_size": 2}), (4, {"fsdp2": True}),
    (2, {"fp8": False}), (2, {"fp8_recipe": "tensorwise"}),
    (2, {"compile": False}), (2, {"attn_res": False}),
])
def test_other_paths_retain_the_callers_compile_policy(world, overrides):
    for value in (True, False):
        with dynamo_config.patch(optimize_ddp=value):
            with train.ddp_compile_context(_options(**overrides), world):
                assert dynamo_config.optimize_ddp is value


def test_mixed_tensor_and_data_parallelism_protects_the_data_parallel_groups():
    with dynamo_config.patch(optimize_ddp=True):
        with train.ddp_compile_context(_options(tp_size=2), 4):
            assert dynamo_config.optimize_ddp is False
        assert dynamo_config.optimize_ddp is True


@pytest.mark.parametrize("damage", ["absent", "zero", "inf"])
def test_router_guard_looks_beyond_the_final_query(damage):
    from scripts.utils.mxfp8_smoke import check_router_gradients

    model = torch.nn.Module()
    model.mlp_res_query = torch.nn.Parameter(torch.ones(8))
    model.final_res_query = torch.nn.Parameter(torch.ones(8))
    names = [k for k, _ in model.named_parameters()]
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    check_router_gradients(model, names)
    model.mlp_res_query.grad = (None if damage == "absent" else
                                torch.full_like(model.mlp_res_query, 0.0 if damage == "zero" else float("inf")))
    with pytest.raises(RuntimeError, match="mlp_res_query"):
        check_router_gradients(model, names)
    with pytest.raises(ValueError, match="Expected trainable"):
        check_router_gradients(model, [])
