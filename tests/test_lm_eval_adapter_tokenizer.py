"""KotodamaEvalLM scores each checkpoint with the tokenizer it was trained with."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("lm_eval", reason="the lm-eval adapter needs lm-evaluation-harness")

from kotodama import presets  # noqa: E402
from kotodama.eval import lm_eval_adapter  # noqa: E402


class _Model(torch.nn.Module):
    def __init__(self, tokenizer: str | None) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(tokenizer=tokenizer, tokenizer_sha256=None)


class _Tokenizer:
    pad_token = None
    eos_token = "<|endoftext|>"
    eos_token_id = 0


@pytest.mark.parametrize("recorded, expected", [("example/tokenizer.json", "example/tokenizer.json"),
                                                (None, presets.TOKENIZER_NAME)])
def test_adapter_loads_the_recorded_tokenizer(monkeypatch, recorded, expected) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(lm_eval_adapter, "load_model", lambda **_: _Model(recorded))
    monkeypatch.setattr(presets, "load_tokenizer", lambda name=None: loaded.append(name) or _Tokenizer())
    lm = lm_eval_adapter.KotodamaEvalLM("ckpt.pt", device="cpu")
    assert loaded == [expected]
    assert lm.tokenizer.pad_token == "<|endoftext|>"
