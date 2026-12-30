"""Unified text generation for evaluation.

One generation loop shared by the eval scripts.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn.functional as F

from kotodama.model.llama import KotodamaModel
from kotodama.serve.chatml import EOS_TOKEN_ID, IM_END_TOKEN_ID, IM_START_TOKEN_ID, evaluation_stop_ids

logger = logging.getLogger(__name__)

# Default EOS tokens for SmolLM2 tokenizer
DEFAULT_EOS_TOKENS = [EOS_TOKEN_ID, IM_START_TOKEN_ID, IM_END_TOKEN_ID]


@torch.inference_mode()
def generate(
    model: KotodamaModel,
    input_ids: torch.Tensor,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    top_p: float | None = None,
    eos_tokens: list[int] | None = None,
    max_seq_len: int = 4096,
) -> torch.Tensor:
    """Autoregressive generation with KV cache and temperature sampling.

    Uses KV cache for O(n) generation instead of O(n²) full recomputation.
    Falls back to full recomputation if the model doesn't return cache.

    Args:
        model: The model in eval mode.
        input_ids: Prompt token IDs, shape (1, prompt_len).
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature. Must be > 0.
        top_p: Nucleus sampling threshold. None, 0 and 1 keep the full distribution.
        eos_tokens: Token IDs that signal end of generation.
            Defaults to [0, 1, 2] (SmolLM2 EOS tokens).
        max_seq_len: Maximum sequence length.

    Returns:
        Full sequence tensor (prompt + generated), shape (1, total_len).

    Raises:
        ValueError: On invalid temperature or top_p, or an empty prompt or batch size other than one.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be finite and positive, got {temperature}")
    if top_p is not None and not 0.0 <= top_p <= 1.0:
        raise ValueError(f"top_p must be between 0 and 1, got {top_p}")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise ValueError(f"generate() expects a nonempty prompt of batch size 1, got {tuple(input_ids.shape)}")
    if max_new_tokens <= 0 or input_ids.shape[1] >= max_seq_len:
        return input_ids

    if eos_tokens is None:
        eos_tokens = DEFAULT_EOS_TOKENS
    eos_set = set(eos_tokens)

    device = input_ids.device
    generated_ids: list[int] = input_ids[0].tolist()
    past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    # Prefill: process entire prompt
    output = model(input_ids, use_cache=True)
    logits = output["logits"] if isinstance(output, dict) else output
    past_kv = output.get("past_kv") if isinstance(output, dict) else None

    next_logits = logits[:, -1, :] / temperature
    if top_p is not None:
        next_logits = _apply_top_p(next_logits, top_p)
    probs = F.softmax(next_logits, dim=-1)
    next_token = torch.multinomial(probs, 1)
    generated_ids.append(next_token.item())

    if next_token.item() in eos_set:
        return torch.tensor([generated_ids], device=device)

    # Decode: one token at a time with KV cache
    for _ in range(max_new_tokens - 1):
        if len(generated_ids) >= max_seq_len:
            break

        if past_kv is None:
            output = model(torch.tensor([generated_ids], device=device), use_cache=True)
        else:
            output = model(next_token, use_cache=True, past_kv=past_kv)
        logits = output["logits"] if isinstance(output, dict) else output
        past_kv = output.get("past_kv") if isinstance(output, dict) else None

        next_logits = logits[:, -1, :] / temperature
        if top_p is not None:
            next_logits = _apply_top_p(next_logits, top_p)
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, 1)
        generated_ids.append(next_token.item())

        if next_token.item() in eos_set:
            break

    return torch.tensor([generated_ids], device=device)


def generate_text(
    model: KotodamaModel,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    top_p: float | None = None,
    eos_tokens: list[int] | None = None,
    max_seq_len: int = 2048,
) -> dict[str, Any]:
    """Generate text from a prompt string.

    Convenience wrapper around generate() that handles tokenization and
    decoding.

    Args:
        model: The model in eval mode.
        tokenizer: HuggingFace tokenizer instance.
        prompt: The text prompt.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
        top_p: Optional nucleus sampling threshold.
        eos_tokens: EOS token IDs.
        max_seq_len: Context window size.

    Returns:
        Dict with keys:
            - prompt: The input prompt text.
            - continuation: Generated text (excluding prompt).
            - n_tokens: Number of generated tokens.
            - stopped_by: "eos" or "max_tokens".
    """
    device = next(model.parameters()).device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prompt_len = input_ids.shape[1]

    if eos_tokens is None:
        eos_tokens = evaluation_stop_ids(tokenizer)

    generated = generate(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_tokens=eos_tokens,
        max_seq_len=max_seq_len,
    )

    total_len = generated.shape[1]
    n_new = total_len - prompt_len

    # A decoded prompt can normalize spaces or omit a control span. Slice token IDs first.
    continuation = tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True)
    stopped_by = "eos" if n_new and generated[0, -1].item() in eos_tokens else "max_tokens"

    return {
        "prompt": prompt,
        "continuation": continuation,
        "n_tokens": n_new,
        "stopped_by": stopped_by,
    }


def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Apply nucleus (top-p) filtering to logits.

    Sets logits below the cumulative probability threshold to -inf.
    """
    if top_p in (0.0, 1.0):
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    probabilities = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(probabilities, dim=-1)

    # Remove tokens with cumulative probability above the threshold
    # Shift right so the token that crosses the threshold is kept
    sorted_indices_to_remove = cumulative_probs - probabilities >= top_p
    sorted_logits[sorted_indices_to_remove] = float("-inf")

    # Scatter back to original indices
    return sorted_logits.scatter(dim=-1, index=sorted_indices, src=sorted_logits)
