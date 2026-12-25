#!/usr/bin/env python3
"""Time-to-first-token and prefill-cost probes against a live server or gateway (one endpoint).

Subcommands:
  context    TTFT vs prompt length: one streamed chat request per (length, rep), time to the first content chunk.
  multiturn  a growing chat conversation (each turn appends the actual reply plus a new user paragraph), per-turn
             TTFT and total time. With the replica's prefix cache on, TTFT stays near-flat in context depth
             (suffix-only prefill); without it, TTFT grows with the full prompt length.
  decompose  a growing ``/generate`` prompt (each turn shares a long prefix with the one before), printing the
             server-side timing fields: tokenize, prefill, prefix-cache hit, common and suffix tokens.
  steady     steady-state decode rate on a prefix-cache HIT vs a MISS on the same replica, from ``/generate``'s
             ``decode_per_token_ms``. Decode after an extend runs the same compiled step over the same static
             buffers, so the two rates match up to thermal noise.

    python scripts/benchmark/ttft.py context --base http://localhost:2222 --lens 128 512 2048
    python scripts/benchmark/ttft.py multiturn --base http://localhost:2399 --turns 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx

CONTEXT_WORD = "the river flows through ancient valleys and "  # ~8 tokens per repeat
MULTITURN_PARA = (
    "Consider the way rivers carve their valleys over geological time, "
    "patiently negotiating with stone until the landscape itself remembers. "
)


def _ttft_once(base: str, approx_tokens: int) -> float:
    """Seconds to the first streamed content chunk of one chat request of about `approx_tokens` prompt tokens."""
    content = CONTEXT_WORD * max(1, approx_tokens // 8)
    body = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 8,
        "temperature": 0.9,
        "stream": True,
    }
    t0 = time.perf_counter()
    with httpx.stream("POST", f"{base}/v1/chat/completions", json=body, timeout=120) as r:
        for line in r.iter_lines():
            if line.startswith("data:") and "content" in line:
                return time.perf_counter() - t0
    return float("nan")


def cmd_context(args: argparse.Namespace) -> int:
    header = f"{'~prompt tok':>11} | " + " | ".join(f"{'rep' + str(i):>8}" for i in range(args.reps))
    print(header)
    for n in args.lens:
        vals = [_ttft_once(args.base, n) for _ in range(args.reps)]
        print(f"{n:>11} | " + " | ".join(f"{v * 1000:>6.0f}ms" for v in vals))
    return 0


def _chat_turn(base: str, messages: list[dict], max_tokens: int) -> tuple[float, float, str]:
    """One streamed chat turn. Returns (ttft_s, total_s, reply_text)."""
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.9,
        "stream": True,
    }
    ttft = float("nan")
    chunks: list[str] = []
    t0 = time.perf_counter()
    with httpx.stream("POST", f"{base}/v1/chat/completions", json=body, timeout=180) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                delta = json.loads(payload)["choices"][0]["delta"].get("content", "")
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            if delta:
                if not chunks:
                    ttft = time.perf_counter() - t0
                chunks.append(delta)
    return ttft, time.perf_counter() - t0, "".join(chunks)


def cmd_multiturn(args: argparse.Namespace) -> int:
    messages: list[dict] = []
    print(f"{'turn':>4} | {'~ctx tok':>8} | {'ttft':>8} | {'total':>8} | reply head")
    for t in range(args.turns):
        messages.append({"role": "user", "content": MULTITURN_PARA * args.user_paras + f"(turn {t})"})
        approx_ctx = sum(len(m["content"]) // 4 for m in messages)
        ttft, total, reply = _chat_turn(args.base, messages, args.gen_tokens)
        messages.append({"role": "assistant", "content": reply})
        head = reply[:48].replace("\n", " ")
        print(f"{t:>4} | {approx_ctx:>8} | {ttft * 1000:>6.0f}ms | {total * 1000:>6.0f}ms | {head}")
    return 0


def _generate(client: httpx.Client, base: str, prompt: str, n: int) -> dict:
    r = client.post(f"{base}/generate", json={
        "prompt": prompt, "max_new_tokens": n, "temperature": 0.9,
    })
    r.raise_for_status()
    return r.json()


def cmd_decompose(args: argparse.Namespace) -> int:
    prompt = "The history of rivers is the history of patience. " * 40
    client = httpx.Client(timeout=120)
    for turn in range(args.turns):
        d = _generate(client, args.base, prompt, args.gen_tokens)
        t = d["timing"]
        print(
            f"turn {turn}: prompt_tok={d['prompt_tokens']:>5} "
            f"tokenize={t.get('tokenize_ms', 0):>6.1f}ms "
            f"prefill={t.get('prefill_ms', 0):>7.1f}ms "
            f"hit={t.get('prefix_cache_hit')} "
            f"common={t.get('prefix_common_tokens')} "
            f"suffix={t.get('prefill_suffix_tokens')}"
        )
        prompt = prompt + d["text"] + " And the mountains answered with silence. " * 10
    return 0


def cmd_steady(args: argparse.Namespace) -> int:
    client = httpx.Client(timeout=300)
    miss_rates: list[float] = []
    hit_rates: list[float] = []
    for rep in range(args.reps):
        # MISS: a fresh prompt every rep (no shared prefix with anything cached)
        miss_prompt = f"Chronicle number {rep * 7919}: " + "the tide returns to ask its question. " * 30
        d_miss = _generate(client, args.base, miss_prompt, args.gen_tokens)
        # HIT: extend the conversation the miss just cached
        hit_prompt = miss_prompt + d_miss["text"] + " And what came after was stranger still. "
        d_hit = _generate(client, args.base, hit_prompt, args.gen_tokens)
        tm, th = d_miss["timing"], d_hit["timing"]
        miss_rates.append(tm.get("decode_per_token_ms", float("nan")))
        hit_rates.append(th.get("decode_per_token_ms", float("nan")))
        print(
            f"rep {rep}: MISS plen={d_miss['prompt_tokens']:>4} hit={tm.get('prefix_cache_hit')} "
            f"prefill={tm['prefill_ms']:>6.1f}ms decode={miss_rates[-1]:>5.2f}ms/tok | "
            f"HIT plen={d_hit['prompt_tokens']:>4} hit={th.get('prefix_cache_hit')} "
            f"common={th.get('prefix_common_tokens')} prefill={th['prefill_ms']:>6.1f}ms "
            f"decode={hit_rates[-1]:>5.2f}ms/tok"
        )
    print(f"\ndecode ms/tok — miss: {miss_rates}  hit: {hit_rates}")
    if miss_rates:
        print(f"medians: miss={sorted(miss_rates)[len(miss_rates) // 2]:.2f}  "
              f"hit={sorted(hit_rates)[len(hit_rates) // 2]:.2f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("context", help="TTFT vs prompt length (streamed chat)")
    p.add_argument("--base", default="http://localhost:2222")
    p.add_argument("--lens", type=int, nargs="+", default=[128, 512, 1024, 2048, 3000])
    p.add_argument("--reps", type=int, default=3)
    p.set_defaults(fn=cmd_context)

    p = sub.add_parser("multiturn", help="per-turn TTFT over a growing chat conversation")
    p.add_argument("--base", default="http://localhost:2399")
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--gen-tokens", type=int, default=96)
    p.add_argument("--user-paras", type=int, default=2, help="paragraphs (~30 tok each) added per user turn")
    p.set_defaults(fn=cmd_multiturn)

    p = sub.add_parser("decompose", help="server-side prefill timing over a growing /generate prompt")
    p.add_argument("--base", default="http://localhost:2399")
    p.add_argument("--turns", type=int, default=5)
    p.add_argument("--gen-tokens", type=int, default=32)
    p.set_defaults(fn=cmd_decompose)

    p = sub.add_parser("steady", help="decode ms/token on a prefix-cache hit vs a miss")
    p.add_argument("--base", default="http://localhost:2399")
    p.add_argument("--gen-tokens", type=int, default=300)
    p.add_argument("--reps", type=int, default=3)
    p.set_defaults(fn=cmd_steady)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except httpx.HTTPError as exc:
        print(f"request to {args.base} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
