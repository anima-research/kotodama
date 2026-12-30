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


@pytest.mark.parametrize("with_chat", [False, True])
def test_generation_stops_only_on_the_loaded_tokenizers_controls(monkeypatch, with_chat):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokens = ["prompt", "one", "two", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    backend = Tokenizer(models.WordLevel({s: i for i, s in enumerate(tokens)}))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    controls = tokens[4:] if with_chat else []
    backend.add_special_tokens([tokens[3], *controls])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=tokens[3],
                                        additional_special_tokens=controls)

    class Fixed(_Model):
        def forward(self, ids, **kwargs):
            logits = torch.full((*ids.shape, len(tokens)), -torch.inf)
            next_id = (1, 2, 5 if with_chat else 3, 1)[ids.shape[-1] - 1]
            logits[:, -1, next_id] = 0
            return {"logits": logits}

    monkeypatch.setattr(lm_eval_adapter, "load_model", lambda **_: Fixed("example/words"))
    monkeypatch.setattr(presets, "load_tokenizer", lambda _: tokenizer)
    lm = lm_eval_adapter.KotodamaEvalLM("ckpt.pt", device="cpu")
    query = SimpleNamespace(args=("prompt", {"do_sample": False, "max_gen_toks": 4}))
    assert lm.generate_until([query]) == ["one two"]
