"""--clip_norm_fp32: the step's gradient norm is taken in fp32; without it the default clip path is unchanged."""

from __future__ import annotations

import torch

from kotodama.training.train import step_grad_norm


def _bf16_grads(seed: int = 0) -> torch.nn.Module:
    g = torch.Generator().manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.Linear(256, 256)).to(torch.bfloat16)
    for p in m.parameters():
        p.grad = (torch.randn(p.shape, generator=g) * 0.05).to(torch.bfloat16)
    return m


def test_fp32_norm_is_the_fp32_norm_of_the_grads():
    m = _bf16_grads()
    exact = torch.stack([p.grad.float().norm() for p in m.parameters()]).square().sum().sqrt()
    got = step_grad_norm(m, 0.0, norm_fp32=True)
    assert got.dtype == torch.float32 and torch.allclose(got, exact, rtol=1e-6)


def test_fp32_clip_scales_to_the_bound():
    m = _bf16_grads()
    step_grad_norm(m, 1.0, norm_fp32=True)
    after = torch.stack([p.grad.float().norm() for p in m.parameters()]).square().sum().sqrt()
    assert abs(float(after) - 1.0) < 1e-2  # bf16 grads after scaling


def test_the_default_clip_is_unchanged():
    a, b = _bf16_grads(), _bf16_grads()
    na = step_grad_norm(a, 1.0)
    nb = torch.nn.utils.clip_grad_norm_(b.parameters(), 1.0)
    assert torch.equal(na, nb) and all(torch.equal(x.grad, y.grad) for x, y in zip(a.parameters(), b.parameters()))
