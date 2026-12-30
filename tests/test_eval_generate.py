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
