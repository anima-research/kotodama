"""Serving strands models (kotodama.model.strands): ``/strands/generate``, ``/strands/score`` and ``/strands/info``.

A strands checkpoint holds K selves over one trunk. A request names a shared **trunk** text (every row holds it, at
tick -1) and, optionally, one **row prefix** per self (that row's own text at tick 0 before it speaks).
- ``mode="rows"``: every row continues its own text at tick 0, the rows speaking at once and hearing each other as
  they go (the link's tick rule). Rows whose prefixes differ in length start at different columns. A row further
  along then waits for the others to reach its column, which keeps every state equal to the uncached forward's.
- ``mode="merged"``: one text, held by every row in lockstep and merged mid-stack (``strand_merge_layer``). Each
  token comes with the merge weights of the position that predicted it, and ``lead`` (the row with the largest).
- ``mix="confidence"`` (merged): at every position the merge weights are ∝ exp(−H), H being each row's next-token
  entropy with the links cut. A cut per-row decode runs beside the merged one to measure it.

Runtime switches per request: ``hear`` (K × K, reader × source), ``cut``, ``present``, ``mix`` (K weights or
"confidence"), ``delta_off``. They are set on the model for the request and restored after. One strands request runs
at a time on the server's generation thread.

``/strands/score`` gives each row's log-probability of each candidate continuation after the trunk and its prefix (a
teacher-forced strand forward). Under live links a multi-token candidate's later tokens also read the partners'
earlier candidate tokens (the tick rule); with ``cut`` each row is scored alone. With ``mode="merged"`` it gives the
merged text's log-probability instead: every row holds the trunk and the candidate, merged mid-stack under the
request's mix (a council's blended forced choice).

kotodama.model.strand_decode does the decoding; its tests are the parity ruler against the uncached forward.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from concurrent.futures import Executor
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Optional, Union

import torch
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from kotodama.model.llama import KotodamaModel
from kotodama.model.strand_decode import PAD_TICK, StrandDecoder, advance_mask

router = APIRouter(prefix="/strands", tags=["strands"])


class StrandSwitches(BaseModel):
    hear: Optional[list[list[float]]] = Field(None, description="K x K (reader x source) 0/1; None = all hear all")
    cut: bool = Field(False, description="the links write nothing")
    present: Optional[list[int]] = Field(None, description="strands the merge combines; None = all")
    mix: Optional[Union[list[float], Literal["confidence"]]] = Field(
        None, description="merge weights by hand (K non-negative), or 'confidence' (∝ exp(-H) of each row's links-cut "
                          "next-token entropy, per position); None = the learned merge")
    delta_off: bool = Field(False, description="run without the selves' private deltas (the trunk's prior)")


class StrandGenerateRequest(StrandSwitches):
    trunk: str = Field(..., description="the shared text every row holds (tick -1)")
    row_prefix: Optional[list[str]] = Field(None, description="rows mode: one text per row at tick 0 before it speaks")
    mode: Literal["rows", "merged"] = "rows"
    max_new_tokens: int = Field(128, ge=1, le=4096)
    temperature: float = Field(0.8, ge=0.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    min_p: float = Field(0.0, ge=0.0, lt=1.0, description="keep tokens at least min_p times the likeliest (0 = off)")
    repetition_penalty: Optional[float] = Field(
        None, ge=1.0, le=2.0, description="per row, the law of /generate (positive logits / p, negative * p) over the "
                                          "tokens in penalty_scope; None = the server's default")
    penalty_scope: Literal["generated", "row"] = Field(
        "generated", description="the tokens a row's penalty counts: its own generated tokens, or ('row') its prompt "
                                 "(the trunk and its prefix) too")
    seed: Optional[int] = None
    stop: list[str] = Field(default_factory=list, description="a row stops when its text contains one (trimmed)")
    stream: bool = False


class StrandScoreRequest(StrandSwitches):
    trunk: str
    row_prefix: Optional[list[str]] = None
    candidates: list[str] = Field(..., min_length=1, max_length=64)
    mode: Literal["rows", "merged"] = Field(
        "rows", description="rows: each row's log-probability of each candidate; merged: the merged text's (every row "
                            "holds the trunk and the candidate, merged mid-stack, as merged generation reads)")


@dataclass
class _State:
    model: KotodamaModel
    tokenizer: Any
    device: torch.device
    executor: Executor
    max_len: int
    lock: asyncio.Lock
    # decoders kept between requests (their buffers and CUDA graphs), keyed by mode and switches; oldest out first
    pool: "OrderedDict[tuple, StrandDecoder]" = field(default_factory=OrderedDict)
    # hearing masks as device tensors, one per distinct mask: a captured graph reads the tensor it was captured with
    hear: dict[tuple, torch.Tensor] = field(default_factory=dict)
    default_penalty: float = 1.0          # the server's repetition penalty for requests that name none


POOL_SIZE = 4
_state: Optional[_State] = None


def attach(model: KotodamaModel, tokenizer: Any, device: torch.device, executor: Executor, max_len: int,
           default_repetition_penalty: float = 1.0) -> None:
    """Serve ``model`` (a strands model, eval mode) on this router; ``executor`` runs every model call (the server's
    single generation thread); ``default_repetition_penalty`` applies to requests that name none."""
    global _state
    if not model.config.strand_k:
        raise ValueError("strands serving needs a strands checkpoint (strand_k > 0)")
    _state = _State(model, tokenizer, device, executor, int(max_len), asyncio.Lock(),
                    default_penalty=float(default_repetition_penalty))


def detach() -> None:
    global _state
    _state = None


def _need() -> _State:
    if _state is None:
        raise HTTPException(404, "this server holds no strands model (start it with --strands)")
    return _state


@contextlib.contextmanager
def applied(model: KotodamaModel, req: StrandSwitches) -> Iterator[None]:
    """The request's runtime switches on the model, restored afterwards."""
    k = model.config.strand_k
    merge = getattr(model, "strand_merge", None)
    saved = (model.strand_cut, model.strand_hear, model.strand_delta_off,
             None if merge is None else (merge.present, merge.mix))
    if req.hear is not None and (len(req.hear) != k or any(len(r) != k for r in req.hear)):
        raise ValueError(f"hear must be {k} x {k}")
    if (req.present is not None or req.mix is not None) and merge is None:
        raise ValueError("present / mix need a model with a merge (strand_team)")
    if isinstance(req.mix, list) and len(req.mix) != k:
        raise ValueError(f"mix needs {k} weights")
    try:
        model.strand_cut = bool(req.cut)
        model.strand_delta_off = bool(req.delta_off)
        model.strand_hear = None if req.hear is None else _hear_tensor(model, req.hear)
        if merge is not None:
            merge.present = req.present
            merge.mix = req.mix if isinstance(req.mix, list) else None
            merge._present(None)                     # validates present
        yield
    finally:
        model.strand_cut, model.strand_hear, model.strand_delta_off = saved[0], saved[1], saved[2]
        if merge is not None and saved[3] is not None:
            merge.present, merge.mix = saved[3]


def _hear_tensor(model: KotodamaModel, hear: list[list[float]]) -> torch.Tensor:
    """One device tensor per distinct mask, kept for the server's life (a CUDA graph captured with it reads it)."""
    key = tuple(tuple(float(x) for x in row) for row in hear)
    cache = _state.hear if _state is not None else {}
    if key not in cache:
        cache[key] = torch.tensor(key, dtype=torch.float32, device=model.embed_tokens.weight.device)
    return cache[key]


def _decoder(st: _State, mode: str, req: StrandSwitches, role: str = "") -> StrandDecoder:
    """A decoder for this mode and these switches, reset, from the pool (built at the server's context length)."""
    key = (mode, role, bool(req.cut) or role == "cut", bool(req.delta_off),
           None if req.hear is None else tuple(tuple(r) for r in req.hear),
           None if req.present is None else tuple(sorted(req.present)),
           req.mix if isinstance(req.mix, str) or req.mix is None else tuple(req.mix))
    dec = st.pool.pop(key, None)
    if dec is None:
        dec = StrandDecoder(st.model, 1, mode, capacity=st.max_len + 8)
        while len(st.pool) >= POOL_SIZE:
            st.pool.popitem(last=False)
    dec.reset()
    st.pool[key] = dec
    return dec


def _autocast(device: torch.device) -> contextlib.AbstractContextManager:
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()


def sample(logits: torch.Tensor, temperature: float, top_p: float, gen: Optional[torch.Generator],
           penalty: float = 1.0, seen: Optional[torch.Tensor] = None, min_p: float = 0.0) -> torch.Tensor:
    """(rows, V) -> (rows,) token ids. The repetition penalty first, per row over ``seen`` (rows, V) bool, with the
    law of the server's /generate (a positive logit divided by ``penalty``, a negative one multiplied); then greedy at
    temperature 0, else temperature, nucleus (``top_p``) and ``min_p`` truncation, and a draw."""
    logits = logits.float()
    if penalty != 1.0 and seen is not None:
        logits = torch.where(seen, torch.where(logits > 0, logits / penalty, logits * penalty), logits)
    if temperature <= 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits / temperature, -1)
    sp, si = probs.sort(-1, descending=True)
    sp = sp * ((sp.cumsum(-1) - sp) < top_p)
    if min_p > 0:
        sp = sp * (sp >= min_p * sp[:, :1])
    pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen)
    return si.gather(-1, pick).squeeze(-1)


def _seen(rows: int, vocab: int, prompts: list[list[int]], scope: str, dev: torch.device) -> torch.Tensor:
    """(rows, V) bool: the tokens each row's repetition penalty counts so far (its prompt too when scope is 'row')."""
    seen = torch.zeros(rows, vocab, dtype=torch.bool, device=dev)
    if scope == "row":
        for r, ids in enumerate(prompts):
            if ids:
                seen[r, torch.tensor(ids, device=dev)] = True
    return seen


def confidence_weights(logits: torch.Tensor) -> torch.Tensor:
    """(K, n, V) each row's next-token logits -> (1, n, K) weights ∝ exp(-H), H the entropy in nats."""
    lp = torch.log_softmax(logits.float(), -1)
    h = -(lp.exp() * lp).sum(-1)                                   # (K, n)
    return torch.softmax(-h, 0).transpose(0, 1)[None]


class _Text:
    """Incremental detokenisation of one row: the new text since the last call, holding back an unfinished UTF-8
    sequence."""

    def __init__(self, tokenizer: Any) -> None:
        self.tok, self.ids, self.sent = tokenizer, [], ""

    def add(self, t: int) -> str:
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[len(self.sent):], text
        return delta

    def full(self) -> str:
        return self.tok.decode(self.ids)


def _stopped(text: str, stops: list[str]) -> Optional[int]:
    hits = [text.find(s) for s in stops if s and s in text]
    return min(hits) if hits else None


def _encode(tok: Any, s: str) -> list[int]:
    return tok.encode(s, add_special_tokens=False)


def generate_events(st: _State, req: StrandGenerateRequest) -> Iterator[dict[str, Any]]:
    """The request's events: one per decode step, then a final ``{"done": True, ...}`` with the whole result."""
    model, tok, dev = st.model, st.tokenizer, st.device
    k = model.config.strand_k
    trunk = _encode(tok, req.trunk)
    if not trunk:
        raise ValueError("trunk is empty")
    if req.row_prefix is not None and len(req.row_prefix) != k:
        raise ValueError(f"row_prefix needs {k} texts (one per row)")
    prefixes = [_encode(tok, p) for p in (req.row_prefix or [""] * k)]
    if req.mode == "merged" and any(prefixes):
        raise ValueError("merged mode takes the trunk only (every row holds the same text)")
    if req.mix == "confidence" and req.mode != "merged":
        raise ValueError("mix='confidence' is for merged mode")
    total = len(trunk) + max(len(p) for p in prefixes) + req.max_new_tokens
    if total > st.max_len:
        raise ValueError(f"trunk + prefix + max_new_tokens = {total} exceeds the context ({st.max_len})")
    gen = None if req.seed is None else torch.Generator(device=dev).manual_seed(int(req.seed))
    eos = tok.eos_token_id
    # grad mode and autocast are thread-local and this generator yields between model calls on a shared thread, so
    # each call takes them itself (_call); only the model's switches stay set across the request
    with applied(model, req):
        w32 = model.get_lm_head_weight().detach().float()

        def logits(h: torch.Tensor) -> torch.Tensor:
            return h.float() @ w32.T
        if req.mode == "rows":
            yield from _rows(st, req, trunk, prefixes, logits, gen, eos, total)
        else:
            yield from _merged(st, req, trunk, logits, gen, eos, total)


def _call(dev: torch.device, fn, *args: Any, **kwargs: Any) -> Any:
    """One model call under no-grad and the serving autocast (bf16 on CUDA, as the lab runs strands models)."""
    with torch.no_grad(), _autocast(dev):
        return fn(*args, **kwargs)


def _rows(st: _State, req: StrandGenerateRequest, trunk: list[int], prefixes: list[list[int]], logits, gen,
          eos: int, total: int) -> Iterator[dict[str, Any]]:
    model, dev = st.model, st.device
    k = model.config.strand_k
    t0 = time.perf_counter()
    dec = _decoder(st, "rows", req)
    ids = torch.tensor([trunk] * k, device=dev)
    last = logits(_call(dev, dec.feed, ids, torch.full_like(ids, -1)).hidden[:, -1])
    penalty = st.default_penalty if req.repetition_penalty is None else req.repetition_penalty
    seen = _seen(k, last.shape[-1], [trunk + p for p in prefixes], req.penalty_scope, dev)
    queue = [list(p) for p in prefixes]
    texts = [_Text(st.tokenizer) for _ in range(k)]
    stop_why: list[Optional[str]] = [None] * k
    coupled = not model.strand_cut
    zero = torch.zeros(k, dtype=torch.long)
    step = 0
    while any(w is None for w in stop_why):
        active = torch.tensor([w is None for w in stop_why])
        go = advance_mask(zero, dec.next_col.cpu(), active, k, coupled)
        picks = sample(last, req.temperature, req.top_p, gen, penalty, seen, req.min_p).tolist()
        step_ids = torch.zeros(k, 1, dtype=torch.long)
        feed = torch.zeros(k, dtype=torch.bool)
        said = []
        for r in range(k):
            if not go[r]:
                continue
            if queue[r]:
                step_ids[r, 0], feed[r] = queue[r].pop(0), True
                continue
            t = int(picks[r])
            if t == eos:
                stop_why[r] = "eos"
                continue
            step_ids[r, 0], feed[r] = t, True
            seen[r, t] = True
            delta = texts[r].add(t)
            cut_at = _stopped(texts[r].full(), req.stop)
            if cut_at is not None:
                stop_why[r] = "stop"
            elif len(texts[r].ids) >= req.max_new_tokens:
                stop_why[r] = "length"
            said.append({"row": r, "token_id": t, "text": delta})
        if bool(feed.any()):
            out = _call(dev, dec.step, step_ids.to(dev), torch.zeros(k, 1, dtype=torch.long, device=dev),
                        feed[:, None].to(dev))
            new = logits(out.hidden[:, 0])
            last = torch.where(feed[:, None].to(dev), new, last)
        if said:
            step += 1
            yield {"step": step, "rows": said}
    rows = []
    for r in range(k):
        text = texts[r].full()
        cut_at = _stopped(text, req.stop)
        rows.append({"row": r, "text": text if cut_at is None else text[:cut_at], "token_ids": texts[r].ids,
                     "stop": stop_why[r]})
    yield {"done": True, "mode": "rows", "rows": rows, "prompt_tokens": len(trunk), "steps": step,
           "elapsed_s": round(time.perf_counter() - t0, 4)}


def _merged(st: _State, req: StrandGenerateRequest, trunk: list[int], logits, gen, eos: int,
            total: int) -> Iterator[dict[str, Any]]:
    model, dev = st.model, st.device
    k = model.config.strand_k
    t0 = time.perf_counter()
    conf = req.mix == "confidence"
    dec = _decoder(st, "merged", req)
    cut_dec = _decoder(st, "rows", req, role="cut") if conf else None

    def feed(ids: torch.Tensor, ticks: torch.Tensor):
        one = ids.shape[1] == 1                   # a decode step: the decoders' CUDA graphs; a prefill: eager
        mix = None
        if cut_dec is not None:
            live = model.strand_cut
            model.strand_cut = True
            try:
                mix = confidence_weights(logits(_call(dev, cut_dec.step if one else cut_dec.feed, ids, ticks).hidden))
            finally:
                model.strand_cut = live
        return _call(dev, dec.step if one else dec.feed, ids, ticks, merge_mix=mix)

    ids = torch.tensor([trunk] * k, device=dev)
    out = feed(ids, torch.full_like(ids, -1))
    last, last_w = logits(out.hidden[0, -1:]), out.merge_w[0, -1]
    penalty = st.default_penalty if req.repetition_penalty is None else req.repetition_penalty
    seen = _seen(1, last.shape[-1], [trunk], req.penalty_scope, dev)
    text = _Text(st.tokenizer)
    ws: list[list[float]] = []
    why = "length"
    for step in range(1, req.max_new_tokens + 1):
        t = int(sample(last, req.temperature, req.top_p, gen, penalty, seen, req.min_p)[0])
        if t == eos:
            why = "eos"
            break
        seen[0, t] = True
        w = [round(float(x), 5) for x in last_w.tolist()]
        ws.append(w)
        delta = text.add(t)
        yield {"step": step, "token_id": t, "text": delta, "merge_w": w, "lead": int(max(range(k), key=lambda j: w[j]))}
        if _stopped(text.full(), req.stop) is not None:
            why = "stop"
            break
        if step == req.max_new_tokens:
            break
        nxt = torch.full((k, 1), t, dtype=torch.long, device=dev)
        out = feed(nxt, torch.zeros_like(nxt))
        last, last_w = logits(out.hidden[0, -1:]), out.merge_w[0, -1]
    full = text.full()
    cut_at = _stopped(full, req.stop)
    shares = [round(sum(w[j] for w in ws) / max(len(ws), 1), 5) for j in range(k)]
    yield {"done": True, "mode": "merged", "text": full if cut_at is None else full[:cut_at], "token_ids": text.ids,
           "merge_w": ws, "lead": [int(max(range(k), key=lambda j: w[j])) for w in ws], "shares": shares,
           "stop": why, "prompt_tokens": len(trunk), "elapsed_s": round(time.perf_counter() - t0, 4)}


def score(st: _State, req: StrandScoreRequest) -> dict[str, Any]:
    """Each row's log-probability of each candidate after the trunk (tick -1) and its prefix (tick 0): one strand
    episode per candidate, every row continuing with it at tick 0. In merged mode, the merged text's."""
    model, tok, dev = st.model, st.tokenizer, st.device
    k = model.config.strand_k
    trunk = _encode(tok, req.trunk)
    if not trunk:
        raise ValueError("trunk is empty")
    if req.mode == "merged":
        return _score_merged(st, req, trunk)
    if req.row_prefix is not None and len(req.row_prefix) != k:
        raise ValueError(f"row_prefix needs {k} texts (one per row)")
    prefixes = [_encode(tok, p) for p in (req.row_prefix or [""] * k)]
    cands = [_encode(tok, c) for c in req.candidates]
    if any(not c for c in cands):
        raise ValueError("every candidate needs at least one token")
    n_c = len(cands)
    length = len(trunk) + max(len(p) for p in prefixes) + max(len(c) for c in cands)
    if length > st.max_len:
        raise ValueError(f"episode of {length} tokens exceeds the context ({st.max_len})")
    ids = torch.zeros(n_c * k, length, dtype=torch.long)
    ticks = torch.full((n_c * k, length), PAD_TICK, dtype=torch.long)
    valid = torch.zeros(n_c * k, length, dtype=torch.bool)
    spans = []
    for c, cand in enumerate(cands):
        for r in range(k):
            row = trunk + prefixes[r] + cand
            i = c * k + r
            ids[i, :len(row)] = torch.tensor(row)
            ticks[i, :len(trunk)] = -1
            ticks[i, len(trunk):len(row)] = 0
            valid[i, :len(row)] = True
            spans.append((i, len(row) - len(cand), cand))
    with applied(model, req):
        h = _call(dev, model, ids.to(dev), strand_ticks=ticks.to(dev), strand_valid=valid.to(dev),
                  return_hidden=True)["hidden"]
        # the head only at the positions that predict a candidate token
        where = [(i, start - 1 + j, t) for i, start, cand in spans for j, t in enumerate(cand)]
        rows_i = torch.tensor([w[0] for w in where], device=h.device)
        pos_i = torch.tensor([w[1] for w in where], device=h.device)
        tgt = torch.tensor([w[2] for w in where], device=h.device)
        lp = torch.log_softmax(h[rows_i, pos_i].float() @ model.get_lm_head_weight().detach().float().T, -1)
        picked = lp.gather(-1, tgt[:, None]).squeeze(-1).tolist()
    per = torch.zeros(n_c, k, dtype=torch.float64)
    tokens: list[list[list[float]]] = [[[] for _ in range(k)] for _ in range(n_c)]
    at = 0
    for i, start, cand in spans:
        c, r = divmod(i, k)
        vals = picked[at:at + len(cand)]
        at += len(cand)
        tokens[c][r] = [round(v, 5) for v in vals]
        per[c, r] = sum(vals)
    probs = torch.softmax(per, 0)
    return {"candidates": req.candidates,
            "rows": [{"row": r, "logprob": [round(float(per[c, r]), 5) for c in range(n_c)],
                      "prob": [round(float(probs[c, r]), 5) for c in range(n_c)],
                      "token_logprobs": [tokens[c][r] for c in range(n_c)]} for r in range(k)]}


def _score_merged(st: _State, req: StrandScoreRequest, trunk: list[int]) -> dict[str, Any]:
    """The merged text's log-probability of each candidate after the trunk: every row holds the trunk (tick -1) and
    the candidate (tick 0), the rows merged mid-stack under the request's mix, as merged generation reads them."""
    model, tok, dev = st.model, st.tokenizer, st.device
    k = model.config.strand_k
    if req.row_prefix is not None:
        raise ValueError("merged mode takes the trunk only (every row holds the same text)")
    if req.mix == "confidence":
        raise ValueError("score takes a fixed mix (K weights or the learned merge), not 'confidence'")
    if getattr(model, "strand_merge", None) is None:
        raise ValueError("merged mode needs a model with a merge (strand_team)")
    cands = [_encode(tok, c) for c in req.candidates]
    if any(not c for c in cands):
        raise ValueError("every candidate needs at least one token")
    length = len(trunk) + max(len(c) for c in cands)
    if length > st.max_len:
        raise ValueError(f"episode of {length} tokens exceeds the context ({st.max_len})")
    per, tokens = [], []
    with applied(model, req):
        w32 = model.get_lm_head_weight().detach().float()
        for cand in cands:
            row = trunk + cand
            ids = torch.tensor([row] * k, device=dev)
            ticks = torch.tensor([[-1] * len(trunk) + [0] * len(cand)] * k, device=dev)
            h = _call(dev, model, ids, strand_ticks=ticks, return_hidden=True, strand_merge_mid=True)["hidden"]
            pos = torch.arange(len(trunk) - 1, len(row) - 1, device=dev)
            lp = torch.log_softmax(h[0, pos].float() @ w32.T, -1)
            vals = lp.gather(-1, torch.tensor(cand, device=dev)[:, None]).squeeze(-1).tolist()
            tokens.append([round(v, 5) for v in vals])
            per.append(sum(vals))
    probs = torch.softmax(torch.tensor(per, dtype=torch.float64), 0).tolist()
    return {"candidates": req.candidates, "mode": "merged",
            "merged": {"logprob": [round(v, 5) for v in per], "prob": [round(p, 5) for p in probs],
                       "token_logprobs": tokens}}


# ── HTTP ──────────────────────────────────────────────────────────────────────

@router.get("/info")
async def info() -> dict[str, Any]:
    st = _need()
    cfg = st.model.config
    return {"strand_k": cfg.strand_k, "band": [cfg.strand_band_start, cfg.strand_merge_layer or cfg.num_layers],
            "merge_layer": cfg.strand_merge_layer, "link_layers": cfg.strand_link_layers,
            "link_partners": cfg.strand_link_partners, "modes": ["rows", "merged"] if cfg.strand_merge_layer
            else ["rows"], "max_len": st.max_len}


def _drain(st: _State, req: StrandGenerateRequest) -> dict[str, Any]:
    last: dict[str, Any] = {}
    for ev in generate_events(st, req):
        last = ev
    return last


@router.post("/generate")
async def generate(req: StrandGenerateRequest):
    st = _need()
    loop = asyncio.get_running_loop()
    if not req.stream:
        async with st.lock:
            try:
                return await loop.run_in_executor(st.executor, _drain, st, req)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

    async def events():
        async with st.lock:
            it = generate_events(st, req)
            try:
                while True:
                    try:
                        ev = await loop.run_in_executor(st.executor, next, it, None)
                    except ValueError as exc:
                        yield f"data: {json.dumps({'error': str(exc)})}\n\n"
                        return
                    if ev is None:
                        return
                    yield f"data: {json.dumps(ev)}\n\n"
            finally:
                # a client that leaves mid-stream: closing the generator restores the model's switches
                await loop.run_in_executor(st.executor, it.close)

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/score")
async def score_endpoint(req: StrandScoreRequest):
    st = _need()
    loop = asyncio.get_running_loop()
    async with st.lock:
        try:
            return await loop.run_in_executor(st.executor, score, st, req)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
