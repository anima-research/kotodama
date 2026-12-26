"""kotodama.serve.chatml.encode_prompt: a prompt's trailing whitespace is encoded as it is mid-text."""
from __future__ import annotations

import pytest

from kotodama.serve.chatml import encode_prompt

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tok():
    return transformers.AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")


@pytest.mark.parametrize("text", ["Dear Sam,\n\n", "def f():\n    ", "a \n\n", "\n\n", "x\n", "items:\n- a\n"])
def test_trailing_whitespace_is_encoded_as_before_a_word(tok, text):
    mid = tok.encode(text + "word", add_special_tokens=False)
    word = tok.encode("word", add_special_tokens=False)
    healed = encode_prompt(tok, text)
    if text.endswith(" ") and not text.endswith("\n"):   # a final space goes to the model's next token
        assert healed == mid[:-1]
    else:
        assert healed + mid[len(healed):] == mid and (mid[len(healed):] == word or text.endswith(" "))


def test_blank_line_ends_as_two_newlines_not_the_double_newline_token(tok):
    assert tok.encode("Dear Sam,\n\n", add_special_tokens=False)[-1] == 1116
    assert encode_prompt(tok, "Dear Sam,\n\n")[-2:] == [198, 198]


def test_text_without_trailing_whitespace_is_unchanged(tok):
    for text in ("plain text", "Dear Sam,\n\nHi", "x"):
        assert encode_prompt(tok, text) == tok.encode(text, add_special_tokens=False)
    assert encode_prompt(tok, "") == []


def test_whitespace_token_ids_are_the_whitespace_only_tokens(tok):
    from kotodama.serve.laws import whitespace_token_ids
    ids = set(whitespace_token_ids(tok))
    assert {198, 1116, 216, 197} <= ids                 # "\n", "\n\n", " ", "\t"
    assert tok.encode("word", add_special_tokens=False)[0] not in ids and 0 not in ids
    assert len(ids) == 160                              # SmolLM2's whitespace-only tokens
