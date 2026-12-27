"""The fused lm_head + CE loss stays out of torch.compile's tracing.

Liger's kernel reads its count of non-ignored targets with ``Tensor.item()``. Dynamo cannot trace that call, so the
loss runs eagerly in any case; ``EagerFusedLinearCrossEntropyLoss`` makes the exclusion explicit, which keeps the
``Graph break from Tensor.item()`` warning out of every rank's compile log.
"""

from __future__ import annotations

import pytest
import torch

from kotodama.model import llama

pytestmark = pytest.mark.skipif(llama.EagerFusedLinearCrossEntropyLoss is None, reason="liger_kernel not installed")


def test_forward_is_excluded_from_dynamo() -> None:
    assert getattr(llama.EagerFusedLinearCrossEntropyLoss.forward, "_torchdynamo_disable", False) is True


def test_model_builds_the_eager_loss_when_liger_is_on() -> None:
    cfg = llama.KotodamaModelConfig(hidden_size=64, num_layers=2, num_attention_heads=4, num_kv_heads=2, head_dim=16,
                                    intermediate_size=128, vocab_size=128, use_liger=True)
    model = llama.KotodamaModel(cfg)
    if not getattr(model, "_use_liger", False):
        pytest.skip("this build does not enable Liger on CPU")
    assert isinstance(model.fused_linear_ce_loss, llama.EagerFusedLinearCrossEntropyLoss)


def test_compiled_caller_does_not_trace_into_the_item_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in a CPU forward with the kernel's ``.item()``; dynamo must not reach it."""

    def cpu_forward(self, lin_weight, _input, target, bias=None):
        n = (target != self.ignore_index).sum().item()
        logits = _input @ lin_weight.t()
        return torch.nn.functional.cross_entropy(logits, target, reduction="sum") / max(n, 1)

    monkeypatch.setattr(llama.LigerFusedLinearCrossEntropyLoss, "forward", cpu_forward)
    loss_fn = llama.EagerFusedLinearCrossEntropyLoss(ignore_index=-100)

    def step(w: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return loss_fn(w, torch.tanh(x), t)

    w, x = torch.randn(16, 8), torch.randn(5, 8)
    t = torch.tensor([1, 2, -100, 3, 4])
    torch._dynamo.reset()
    explained = torch._dynamo.explain(step)(w, x, t)
    reasons = " ".join(str(b.reason) for b in explained.break_reasons)
    assert explained.graph_break_count == 0, reasons
    assert "item" not in reasons.lower()
    assert torch.allclose(torch.compile(step)(w, x, t), step(w, x, t))
