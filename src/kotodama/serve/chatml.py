"""ChatML: the conversation format the post-trained models were trained on.

``CHATML_TEMPLATE`` is FROZEN (it is what SFT rendered); ``render_chatml`` is its
dependency-free string twin, byte-identical with a generation prompt appended
(guarded by tests/test_serve_kit.py against the tokenizer render).
"""

from __future__ import annotations

from typing import Any

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n"
    "{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|im_start|>assistant\n"
    "{% endif %}"
)

# Token ids in the SmolLM2 vocab: 0 = <|endoftext|>, 1 = <|im_start|>, 2 = <|im_end|>.
EOS_TOKEN_ID = 0
IM_START_TOKEN_ID = 1
IM_END_TOKEN_ID = 2
BASE_STOP_TOKEN_IDS = frozenset({EOS_TOKEN_ID})
CHAT_STOP_TOKEN_IDS = frozenset({EOS_TOKEN_ID, IM_END_TOKEN_ID})

# The system prompt the self-distilled conversation models were trained under.
SELF_DISTILL_SYSTEM = "transcript; a language model, speaking for itself."


def evaluation_stop_ids(tokenizer: Any) -> list[int]:
    """Stop on the model's document terminator and its registered ChatML delimiters."""
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Generation needs a tokenizer with an EOS id")
    ids = {eos}
    for key, token in getattr(tokenizer, "added_tokens_decoder", {}).items():
        if getattr(token, "special", False) and token.content in ("<|im_start|>", "<|im_end|>"):
            ids.add(int(key))
    return sorted(ids)


def require_chat_ids(tokenizer) -> None:
    """Check the chat format's control IDs before applying its stop conditions."""
    if tokenizer.eos_token_id != EOS_TOKEN_ID:
        raise ValueError("ChatML needs the expected EOS id")
    for text, expected in (("<|im_start|>", IM_START_TOKEN_ID), ("<|im_end|>", IM_END_TOKEN_ID)):
        if tokenizer.encode(text, add_special_tokens=False) != [expected]:
            raise ValueError(f"ChatML needs {text} as token {expected}")


def render_chatml(messages: list[dict[str, str]]) -> str:
    """``CHATML_TEMPLATE`` with a generation prompt appended, as a plain string."""
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    return "".join(parts) + "<|im_start|>assistant\n"


def render_chatml_prefix(messages: list[dict[str, str]], upto: int,
                         system: str = SELF_DISTILL_SYSTEM) -> str:
    """System + ``messages[:upto]``, ending in the open assistant tag."""
    return render_chatml([{"role": "system", "content": system}, *messages[:upto]])


def encode_prompt(tokenizer, text: str) -> list[int]:
    """Token ids of a prompt, with any trailing whitespace encoded as it is mid-text (before a word).

    A byte-level BPE splits a whitespace run differently at the end of a string: ``"a\\n\\n"`` encodes its blank line
    as one ``"\\n\\n"`` token, which in running text only ever precedes an indented line, while ``"a\\n\\nb"`` gives two
    ``"\\n"`` tokens. A prompt ending in a blank line then cues a space-led continuation (measured on the 1B: the next
    token starts with a space with p 0.92-0.99 against 0.0003). Here the trailing run is encoded with a sentinel word
    after it and the sentinel dropped, so the prompt ends the way the model saw it in training. A run ending in spaces
    loses that last space into the sentinel: the model then writes the space itself, as part of its next token.
    """
    core = text.rstrip(" \t\n\r")
    tail = text[len(core):]
    ids = list(tokenizer.encode(core, add_special_tokens=False)) if core else []
    if tail:
        healed = list(tokenizer.encode(tail + "x", add_special_tokens=False))
        sentinel = list(tokenizer.encode("x", add_special_tokens=False))
        if healed[-len(sentinel):] == sentinel:
            ids += healed[:-len(sentinel)]
        else:                            # the sentinel merged with the last space (" x"): drop that merged token
            ids += healed[:-1]
    return ids
