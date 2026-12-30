"""Generation limits and decoding use token positions and the actual vocabulary."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from kotodama.eval.generate import generate, generate_text
from kotodama.serve.chatml import evaluation_stop_ids


class _Fixed(torch.nn.Module):
    def __init__(self, cached=False):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.seen = []
        self.cached = cached

    def forward(self, input_ids, use_cache, past_kv=None):
        assert use_cache is True
        self.seen.append(input_ids.tolist()[0])
        logits = torch.full((*input_ids.shape, 7), -torch.inf)
        logits[:, -1, (1, 2, 3)[len(self.seen) - 1]] = 0
        return {"logits": logits, "past_kv": object() if self.cached else None}


class _Tokens:
    eos_token_id = 3
    added_tokens_decoder = {4: SimpleNamespace(content="<|im_start|>", special=True),
                            5: SimpleNamespace(content="<|im_end|>", special=False),
                            6: SimpleNamespace(content="<filename>", special=True)}

    def encode(self, text, return_tensors):
        assert return_tensors == "pt"
        return torch.tensor([[4, 0]])

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens is True
        return "".join({0: "p", 1: "x", 2: "y"}.get(k, "") for k in tokens.tolist())


@pytest.mark.parametrize("cached", [False, True])
def test_generated_text_survives_normalization_and_uses_cache_when_available(cached):
    model = _Fixed(cached)
    assert evaluation_stop_ids(_Tokens()) == [3, 4]
    result = generate_text(model, _Tokens(), "<|im_start|>p")
    assert result == {"prompt": "<|im_start|>p", "continuation": "xy", "n_tokens": 3, "stopped_by": "eos"}
    assert model.seen == ([[4, 0], [1], [2]] if cached else [[4, 0], [4, 0, 1], [4, 0, 1, 2]])


def test_zero_token_budget_skips_the_model():
    model = _Fixed()
    prompt = torch.tensor([[1, 4]])
    assert torch.equal(generate(model, prompt, max_new_tokens=0), prompt)
    assert torch.equal(generate(model, prompt, max_seq_len=2), prompt)
    assert model.seen == []

@pytest.mark.parametrize("cache", [True, False])
def test_pure_law_survives_prefill_and_decode(cache):
    from kotodama.serve.laws import law

    args = law("pure")
    obs = generate_text(_Fixed(cache), _Tokens(), "p", top_p=args["top_p"], temperature=args["temperature"])
    ref = generate_text(_Fixed(cache), _Tokens(), "p", top_p=None, temperature=args["temperature"])
    assert obs == ref and obs["continuation"] == "xy" and obs["stopped_by"] == "eos"


@pytest.mark.parametrize("opts", [{"temperature": float("nan")}, {"temperature": float("inf")},
                                   {"top_p": float("nan")}, {"top_p": -0.01}, {"top_p": 1.01}])
def test_invalid_sampling_rejected_before_the_first_token(opts):
    model = _Fixed()
    with pytest.raises(ValueError, match=next(iter(opts))):
        generate_text(model, _Tokens(), "p", **opts)
    assert not model.seen


def test_nucleus_keeps_the_crossing_token_and_can_be_disabled():
    from kotodama.eval.generate import _apply_top_p

    logits = torch.tensor([[0.2, 0.7, 0.1]]).log()
    assert torch.equal(_apply_top_p(logits, 0.0), logits)
    assert torch.equal(_apply_top_p(logits, 1.0), logits)
    assert torch.isfinite(_apply_top_p(logits, 0.8)).tolist() == [[True, True, False]]
    assert torch.isfinite(_apply_top_p(logits, 0.1)).tolist() == [[False, True, False]]
