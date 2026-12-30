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


class UniformModel(_Model):
    def forward(self, ids):
        return {"logits": torch.zeros(*ids.shape, 32)}


class ShiftModel(_Model):
    def forward(self, ids):
        values = torch.zeros(*ids.shape, 32)
        values.scatter_(2, ((ids + 1) % 32).unsqueeze(-1), 7.0)
        return {"logits": values}


def _adapter(monkeypatch, net, length):
    tok = _Tokenizer()
    tok.pad_token_id = 0
    monkeypatch.setattr(lm_eval_adapter, "load_model", lambda **_: net)
    monkeypatch.setattr(presets, "load_tokenizer", lambda _: tok)
    return lm_eval_adapter.KotodamaEvalLM("fixture.pt", device="cpu", max_length=length)


@pytest.mark.parametrize("size", [65, 67, 150])
def test_continuation_cannot_silently_drop_targets(monkeypatch, size):
    lm = _adapter(monkeypatch, UniformModel(None), 64)
    with pytest.raises(ValueError, match="continuation"):
        lm._loglikelihood_tokens([(("a", "x"), [2], [1] * size)])


def test_checkpoint_context_limits_the_requested_window(monkeypatch):
    net = UniformModel(None)
    net.config.max_position_embeddings = 11
    assert _adapter(monkeypatch, net, 64).max_length == 11
    assert _adapter(monkeypatch, net, 9).max_length == 9
    with pytest.raises(ValueError, match="two positions"):
        _adapter(monkeypatch, net, 1)


def test_likelihood_counts_every_token_at_full_context(monkeypatch):
    import math

    lm = _adapter(monkeypatch, UniformModel(None), 64)
    reqs = [(("a", "x"), [1, 2, 3], [4] * n) for n in (1, 62, 63, 64)]
    result = lm._loglikelihood_tokens(reqs)
    assert [v for v, _ in result] == pytest.approx([-len(x) * math.log(32) for _, _, x in reqs], abs=.0001)


def test_padded_batch_respects_an_irregular_context_and_keeps_the_last_target(monkeypatch):
    lm = _adapter(monkeypatch, ShiftModel(None), 11)
    reqs = [(("a", "b"), [0, 1], list(range(2, 13))), (("a", "c"), [0, 1], [*range(2, 12), 18])]
    assert all(t.shape[1] <= 11 for _, t in lm._iter_padded_batches([(0, [0, 1]), (1, [0] * 11)]))
    result = lm._loglikelihood_tokens(reqs)
    assert result[0][1] and not result[1][1]
    assert result[0][0] - result[1][0] == pytest.approx(7, abs=1e-5)


@pytest.mark.parametrize("ctx,cont", [([1], []), ([], [1])])
def test_missing_prediction_boundary_refused(monkeypatch, ctx, cont):
    lm = _adapter(monkeypatch, UniformModel(None), 64)
    with pytest.raises(ValueError, match="context|continuation"):
        lm._loglikelihood_tokens([(("a", "b"), ctx, cont)])
