"""KotodamaModel.block_hooks: a transform of the AttnRes stack at a block start. An identity hook leaves the forward
bit-identical; a map at a looped model's core boundaries changes the output, takes gradients, and keeps the ends'
own blocks for the layers after the core when the hook restores them; misplaced hooks are refused; an energy-routed
model takes hooks at eval (identity hook = the plain forward) and refuses them in training."""

from __future__ import annotations

import pytest
import torch

from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

T = 16
TINY_LOOP = dict(hidden_size=64, num_layers=10, num_attention_heads=2, num_kv_heads=1, head_dim=32,
                 intermediate_size=128, vocab_size=97, max_position_embeddings=64, attn_impl="sdpa",
                 use_liger=False, attn_res=True, attn_res_boundaries=[0, 2, 5, 8],
                 loop_start=2, loop_len=3, loop_times=2)


def _model(seed: int = 0) -> KotodamaModel:
    torch.manual_seed(seed)
    return KotodamaModel(KotodamaModelConfig(**TINY_LOOP)).eval()


def _ids(seed: int = 1) -> torch.Tensor:
    return torch.randint(0, TINY_LOOP["vocab_size"], (2, T), generator=torch.Generator().manual_seed(seed))


def test_identity_hook_is_the_plain_forward() -> None:
    m = _model()
    ids = _ids()
    with torch.no_grad():
        ref = m(ids)["logits"]
        m.block_hooks = {2: lambda c, p: (c, p), 8: lambda c, p: (c, p)}
        torch.testing.assert_close(m(ids)["logits"], ref, rtol=0, atol=0)


def test_boundary_maps_change_the_output_and_take_gradients() -> None:
    m = _model()
    for p_ in m.parameters():
        p_.requires_grad_(False)
    d = TINY_LOOP["hidden_size"]
    m_in = torch.nn.Parameter(torch.eye(d) + 0.05 * torch.randn(d, d))
    m_out = torch.nn.Parameter(torch.eye(d) + 0.05 * torch.randn(d, d))
    n_before: dict[str, int] = {}

    def enter(committed: list[torch.Tensor], partial: torch.Tensor):
        n_before["n"] = len(committed)
        n_before["orig"] = committed
        return [c @ m_in.T for c in committed], partial @ m_in.T

    def leave(committed: list[torch.Tensor], partial: torch.Tensor):
        n = n_before["n"]
        return list(n_before["orig"]) + [c @ m_out.T for c in committed[n:]], partial @ m_out.T

    ids = _ids()
    with torch.no_grad():
        ref = m(ids)["logits"]
    m.block_hooks = {2: enter, 8: leave}
    out = m(ids)["logits"]
    assert not torch.allclose(out, ref)
    out.float().pow(2).mean().backward()
    assert m_in.grad is not None and m_in.grad.abs().sum() > 0
    assert m_out.grad is not None and m_out.grad.abs().sum() > 0


def test_hooks_off_a_block_start_or_with_a_cache_are_refused() -> None:
    m = _model()
    ids = _ids()
    m.block_hooks = {3: lambda c, p: (c, p)}
    with pytest.raises(ValueError, match="block starts"):
        m(ids)
    m.block_hooks = {2: lambda c, p: (c, p)}
    with pytest.raises(NotImplementedError, match="uncached"):
        m(ids, use_cache=True)


def test_energy_routed_model_takes_hooks_at_eval_only() -> None:
    torch.manual_seed(0)
    m = KotodamaModel(KotodamaModelConfig(**TINY_LOOP, attn_res_energy_steps=2, attn_res_energy_rank=8)).eval()
    with torch.no_grad():
        for name, p_ in m.named_parameters():
            if name.endswith("res_energy_sigma") and p_.requires_grad:
                p_.fill_(0.5)                     # energy on: sigma starts at 0, which is the default routing
            elif name.endswith("res_query"):
                p_.normal_()
    ids = _ids()
    with torch.no_grad():
        ref = m(ids)["logits"]
        m.block_hooks = {2: lambda c, p: (c, p), 8: lambda c, p: (c, p)}
        torch.testing.assert_close(m(ids)["logits"], ref, rtol=0, atol=0)
    m.train()
    with pytest.raises(NotImplementedError, match="training"):
        m(ids)
