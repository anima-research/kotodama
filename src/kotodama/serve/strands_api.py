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

**Episodes.** A request may carry ``episodes`` (each its own ``trunk``, ``row_prefix`` and ``seed``) in place of the
top-level ones: they run as one batch under the request's switches and sampling, one decoder step for all of them, and
the response lists them in order. An episode samples from its own seed, so its text does not depend on what it is
batched with (up to the batch's arithmetic). Without ``episodes`` the request is one episode and the response keeps
its single-episode shape.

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


# episodes per request: a generate holds a decoder's caches for every episode (B * K rows at the server's context
# length); a score is one forward. The server's row budget (``max_rows``) bounds both further.
MAX_EPISODES = 32
MAX_SCORE_EPISODES = 64
# a generate's batch is padded with idle episodes to the next of these sizes, so few decoders (and CUDA graphs) exist
EPISODE_BUCKETS = (1, 2, 3, 6, 12, 24, 32)
DEFAULT_MAX_ROWS = 72


def _bucket(b: int) -> int:
    return next(x for x in EPISODE_BUCKETS if x >= b)


class StrandEpisode(BaseModel):
    trunk: str = Field(..., description="the shared text every row of this episode holds (tick -1)")
    row_prefix: Optional[list[str]] = Field(None, description="rows mode: one text per row at tick 0 before it speaks")
    seed: Optional[int] = None


class StrandGenerateRequest(StrandSwitches):
    trunk: str = Field("", description="the shared text every row holds (tick -1); empty with episodes")
    row_prefix: Optional[list[str]] = Field(None, description="rows mode: one text per row at tick 0 before it speaks")
    episodes: Optional[list[StrandEpisode]] = Field(
        None, min_length=1, max_length=MAX_EPISODES,
        description="several episodes in one batch, each with its own trunk, row_prefix and seed (in place of the "
                    "top-level ones); the response lists them in order")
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
    trunk: str = ""
    row_prefix: Optional[list[str]] = None
    episodes: Optional[list[StrandEpisode]] = Field(
        None, min_length=1, max_length=MAX_SCORE_EPISODES,
        description="several episodes scored in one forward, each with its own trunk and row_prefix, against the same "
                    "candidates (in place of the top-level trunk / row_prefix); the response lists them in order")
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
    # the row budget: the most strand rows (episodes x K) a request may decode at once and the pool may hold in all
    # (a decoder's caches are ~0.5 GB a row on a 1B model at a 1.5K context)
    max_rows: int = DEFAULT_MAX_ROWS


POOL_SIZE = 8
_state: Optional[_State] = None


def attach(model: KotodamaModel, tokenizer: Any, device: torch.device, executor: Executor, max_len: int,
           default_repetition_penalty: float = 1.0, max_rows: int = DEFAULT_MAX_ROWS) -> None:
    """Serve ``model`` (a strands model, eval mode) on this router; ``executor`` runs every model call (the server's
    single generation thread); ``default_repetition_penalty`` applies to requests that name none; ``max_rows`` is the
    row budget (requests and the decoder pool)."""
    global _state
    if not model.config.strand_k:
        raise ValueError("strands serving needs a strands checkpoint (strand_k > 0)")
    k = model.config.strand_k
    if max_rows < k:
        raise ValueError(f"max_rows={max_rows} is less than one episode ({k} rows)")
    _state = _State(model, tokenizer, device, executor, int(max_len), asyncio.Lock(),
                    default_penalty=float(default_repetition_penalty), max_rows=int(max_rows))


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


def _decoder(st: _State, mode: str, req: StrandSwitches, role: str = "", n_episodes: int = 1,
             protect: tuple = ()) -> StrandDecoder:
    """A decoder for this mode, these switches and this many episodes, reset, from the pool (built at the server's
    context length). The pool keeps at most POOL_SIZE decoders and ``max_rows`` rows in all: the least recently used
    go first, never one in ``protect`` (another decoder the same request holds)."""
    key = (mode, role, int(n_episodes), bool(req.cut) or role == "cut", bool(req.delta_off),
           None if req.hear is None else tuple(tuple(r) for r in req.hear),
           None if req.present is None else tuple(sorted(req.present)),
           req.mix if isinstance(req.mix, str) or req.mix is None else tuple(req.mix))
    dec = st.pool.pop(key, None)
    need = int(n_episodes) * st.model.config.strand_k
    while st.pool and (len(st.pool) >= POOL_SIZE or sum(d.n_rows for d in st.pool.values()) + need > st.max_rows):
        victim = next((k_ for k_ in st.pool if k_ not in protect), None)
        if victim is None:
            break
        del st.pool[victim]
    if dec is None:
        dec = StrandDecoder(st.model, int(n_episodes), mode, capacity=st.max_len + 8)
    dec.reset()
    dec.pool_key = key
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


def _confidence(h: torch.Tensor, logits, k: int, chunk: int = 64) -> torch.Tensor:
    """confidence_weights from hidden states (B*K, n, D), the entropies computed ``chunk`` positions at a time (a
    prefill's full-vocabulary logits at once would be B*K * n * V floats)."""
    hs = []
    for i in range(0, h.shape[1], chunk):
        lp = torch.log_softmax(logits(h[:, i:i + chunk]).float(), -1)
        hs.append(-(lp.exp() * lp).sum(-1))
    ent = torch.cat(hs, 1)                                         # (B*K, n)
    return torch.softmax(-ent.view(-1, k, ent.shape[-1]), 1).transpose(1, 2)


def confidence_weights(logits: torch.Tensor, k: Optional[int] = None) -> torch.Tensor:
    """(B*K, n, V) each row's next-token logits -> (B, n, K) weights ∝ exp(-H) per episode, H the entropy in nats
    (``k`` = K; default: one episode of all the rows)."""
    lp = torch.log_softmax(logits.float(), -1)
    h = -(lp.exp() * lp).sum(-1)                                   # (B*K, n)
    k = h.shape[0] if k is None else k
    return torch.softmax(-h.view(-1, k, h.shape[-1]), 1).transpose(1, 2)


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


_Episode = tuple[list[int], list[list[int]], Optional[int]]      # (trunk ids, one prefix per row, seed)


def _episodes(st: _State, req: Union[StrandGenerateRequest, StrandScoreRequest]) -> list[_Episode]:
    """The request's episodes, encoded: its ``episodes``, or the top-level trunk / row_prefix / seed as one."""
    tok, k = st.tokenizer, st.model.config.strand_k
    if req.episodes is None:
        raw = [StrandEpisode(trunk=req.trunk, row_prefix=req.row_prefix, seed=getattr(req, "seed", None))]
    else:
        if req.trunk or req.row_prefix is not None or getattr(req, "seed", None) is not None:
            raise ValueError("with episodes, each episode carries its trunk, row_prefix and seed")
        raw = req.episodes
    out = []
    for e, ep in enumerate(raw):
        trunk = _encode(tok, ep.trunk)
        if not trunk:
            raise ValueError("trunk is empty" if req.episodes is None else f"episode {e}: trunk is empty")
        if ep.row_prefix is not None and len(ep.row_prefix) != k:
            raise ValueError(f"row_prefix needs {k} texts (one per row)")
        out.append((trunk, [_encode(tok, p) for p in (ep.row_prefix or [""] * k)], ep.seed))
    return out


def _single(ev: dict[str, Any]) -> dict[str, Any]:
    """A batched event of a one-episode request in the single-episode shape."""
    if ev.get("done"):
        return {"done": True, "mode": ev["mode"], **ev["episodes"][0], "elapsed_s": ev["elapsed_s"]}
    e = ev["episodes"][0]
    return {k_: v for k_, v in e.items() if k_ != "episode"}


def generate_events(st: _State, req: StrandGenerateRequest) -> Iterator[dict[str, Any]]:
    """The request's events: one per decode step, then a final ``{"done": True, ...}`` with the whole result. With
    ``episodes`` a step event lists the episodes that moved (``{"step", "episodes": [{"episode", ...}]}``) and the final
    event lists every episode's result; without, both keep the single-episode shape."""
    model, dev = st.model, st.device
    eps = _episodes(st, req)
    if req.mode == "merged" and any(any(p) for _, ps, _ in eps for p in ps):
        raise ValueError("merged mode takes the trunk only (every row holds the same text)")
    if req.mix == "confidence" and req.mode != "merged":
        raise ValueError("mix='confidence' is for merged mode")
    for trunk, prefixes, _ in eps:
        total = len(trunk) + max(len(p) for p in prefixes) + req.max_new_tokens
        if total > st.max_len:
            raise ValueError(f"trunk + prefix + max_new_tokens = {total} exceeds the context ({st.max_len})")
    k = model.config.strand_k
    b = _bucket(len(eps))
    decoders = 2 if req.mix == "confidence" else 1
    if decoders * b * k > st.max_rows:
        raise ValueError(f"{len(eps)} episodes (a batch of {b}, {decoders} decoder(s)) need {decoders * b * k} rows; "
                         f"the server's budget is {st.max_rows} (--strands-max-rows)")
    gens = [None if seed is None else torch.Generator(device=dev).manual_seed(int(seed)) for _, _, seed in eps]
    n_real = len(eps)
    # idle episodes pad the batch to its bucket: every slot invalid, they never speak and are not reported
    eps = eps + [([], [[] for _ in range(k)], None)] * (b - n_real)
    gens = gens + [None] * (b - n_real)
    eos = st.tokenizer.eos_token_id
    # grad mode and autocast are thread-local and this generator yields between model calls on a shared thread, so
    # each call takes them itself (_call); only the model's switches stay set across the request
    with applied(model, req):
        w32 = model.get_lm_head_weight().detach().float()

        def logits(h: torch.Tensor) -> torch.Tensor:
            return h.float() @ w32.T
        run = _rows if req.mode == "rows" else _merged
        for ev in run(st, req, eps, gens, logits, eos, n_real):
            yield ev if req.episodes is not None else _single(ev)


def _call(dev: torch.device, fn, *args: Any, **kwargs: Any) -> Any:
    """One model call under no-grad and the serving autocast (bf16 on CUDA, as the lab runs strands models)."""
    with torch.no_grad(), _autocast(dev):
        return fn(*args, **kwargs)


def _prefill_batch(eps: list[_Episode], k: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                                            Optional[torch.Tensor]]:
    """Every episode's trunk on its K rows, right-padded with invalid slots to the longest: (ids, ticks, last index
    per row, valid or None when no row is padded)."""
    lens = [len(t) for t, _, _ in eps]
    L = max(lens)
    ids = torch.zeros(len(eps) * k, L, dtype=torch.long)
    valid = torch.zeros(len(eps) * k, L, dtype=torch.bool)
    for e, (trunk, _, _) in enumerate(eps):
        ids[e * k:(e + 1) * k, :len(trunk)] = torch.tensor(trunk)
        valid[e * k:(e + 1) * k, :len(trunk)] = True
    last = torch.tensor([max(lens[r // k] - 1, 0) for r in range(len(eps) * k)], device=dev)
    ids = ids.to(dev)
    return ids, torch.full_like(ids, -1), last, (None if min(lens) == L else valid.to(dev))


def _rows(st: _State, req: StrandGenerateRequest, eps: list[_Episode], gens: list, logits,
          eos: int, n_real: int) -> Iterator[dict[str, Any]]:
    model, dev = st.model, st.device
    k = model.config.strand_k
    b = len(eps)
    n = b * k
    t0 = time.perf_counter()
    dec = _decoder(st, "rows", req, n_episodes=b)
    ids, ticks, last_i, valid = _prefill_batch(eps, k, dev)
    h = _call(dev, dec.feed, ids, ticks, valid).hidden
    last = logits(h[torch.arange(n, device=dev), last_i])
    penalty = st.default_penalty if req.repetition_penalty is None else req.repetition_penalty
    seen = _seen(n, last.shape[-1], [eps[r // k][0] + eps[r // k][1][r % k] for r in range(n)], req.penalty_scope,
                 dev)
    queue = [list(eps[r // k][1][r % k]) for r in range(n)]
    texts = [_Text(st.tokenizer) for _ in range(n)]
    stop_why: list[Optional[str]] = [None if r // k < n_real else "idle" for r in range(n)]
    coupled = not model.strand_cut
    zero = torch.zeros(n, dtype=torch.long)
    step, ep_steps = 0, [0] * b
    while any(w is None for w in stop_why):
        active = torch.tensor([w is None for w in stop_why])
        go = advance_mask(zero, dec.next_col.cpu(), active, k, coupled)
        # each episode samples from its own generator (one draw per row of every episode still speaking)
        drawn = [sample(last[e * k:(e + 1) * k], req.temperature, req.top_p, gens[e], penalty,
                        seen[e * k:(e + 1) * k], req.min_p) if any(stop_why[e * k + j] is None for j in range(k))
                 else torch.zeros(k, dtype=torch.long, device=dev) for e in range(b)]
        picks = torch.cat(drawn).tolist()
        step_ids = torch.zeros(n, 1, dtype=torch.long)
        feed = torch.zeros(n, dtype=torch.bool)
        said: list[list[dict[str, Any]]] = [[] for _ in range(b)]
        for r in range(n):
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
            said[r // k].append({"row": r % k, "token_id": t, "text": delta})
        if bool(feed.any()):
            out = _call(dev, dec.step, step_ids.to(dev), torch.zeros(n, 1, dtype=torch.long, device=dev),
                        feed[:, None].to(dev))
            new = logits(out.hidden[:, 0])
            last = torch.where(feed[:, None].to(dev), new, last)
        if any(said):
            step += 1
            moved = []
            for e in range(b):
                if said[e]:
                    ep_steps[e] += 1
                    moved.append({"episode": e, "step": ep_steps[e], "rows": said[e]})
            yield {"step": step, "episodes": moved}
    results = []
    for e, (trunk, _, _) in enumerate(eps[:n_real]):
        rows = []
        for j in range(k):
            r = e * k + j
            text = texts[r].full()
            cut_at = _stopped(text, req.stop)
            rows.append({"row": j, "text": text if cut_at is None else text[:cut_at], "token_ids": texts[r].ids,
                         "stop": stop_why[r]})
        results.append({"rows": rows, "prompt_tokens": len(trunk), "steps": ep_steps[e]})
    yield {"done": True, "mode": "rows", "episodes": results, "steps": step,
           "elapsed_s": round(time.perf_counter() - t0, 4)}


def _merged(st: _State, req: StrandGenerateRequest, eps: list[_Episode], gens: list, logits,
            eos: int, n_real: int) -> Iterator[dict[str, Any]]:
    model, dev = st.model, st.device
    k = model.config.strand_k
    b = len(eps)
    n = b * k
    t0 = time.perf_counter()
    conf = req.mix == "confidence"
    dec = _decoder(st, "merged", req, n_episodes=b)
    cut_dec = _decoder(st, "rows", req, role="cut", n_episodes=b, protect=(dec.pool_key,)) if conf else None
    merge = model.strand_merge
    # a fixed mix goes to the decoder as merge weights (the same normalised weights the merge's own ``mix`` gives,
    # checked here), so the merged steps keep to their CUDA graph; the merge's ``mix`` stays unset while they run
    fixed = None
    if isinstance(req.mix, list):
        fixed = merge.fixed_weights(1, 1, dev, merge._present(None))[0, 0]

    def feed(ids: torch.Tensor, ticks: torch.Tensor, valid: Optional[torch.Tensor]):
        one = ids.shape[1] == 1                   # a decode step: the decoders' CUDA graphs; a prefill: eager
        mix = None
        if cut_dec is not None:
            live = model.strand_cut
            model.strand_cut = True
            try:
                hc = _call(dev, cut_dec.step if one else cut_dec.feed, ids, ticks, valid).hidden
                mix = _confidence(hc, logits, k)
            finally:
                model.strand_cut = live
        elif fixed is not None:
            mix = fixed.expand(b, ids.shape[1], k)
        held = merge.mix
        merge.mix = None if fixed is not None else held
        try:
            return _call(dev, dec.step if one else dec.feed, ids, ticks, valid, merge_mix=mix)
        finally:
            merge.mix = held

    ids, ticks, last_i, valid = _prefill_batch(eps, k, dev)
    out = feed(ids, ticks, valid)
    ep_last = last_i[::k]
    ar = torch.arange(b, device=dev)
    last, last_w = logits(out.hidden[ar, ep_last]), out.merge_w[ar, ep_last]
    penalty = st.default_penalty if req.repetition_penalty is None else req.repetition_penalty
    seen = _seen(b, last.shape[-1], [t for t, _, _ in eps], req.penalty_scope, dev)
    texts = [_Text(st.tokenizer) for _ in range(b)]
    ws: list[list[list[float]]] = [[] for _ in range(b)]
    why: list[Optional[str]] = [None if e < n_real else "idle" for e in range(b)]
    count = [0] * b
    step = 0
    while any(w is None for w in why):
        step += 1
        moved = []
        nxt = torch.zeros(n, 1, dtype=torch.long)
        go = torch.zeros(n, 1, dtype=torch.bool)
        drawn = [sample(last[e:e + 1], req.temperature, req.top_p, gens[e], penalty, seen[e:e + 1], req.min_p)
                 if why[e] is None else torch.zeros(1, dtype=torch.long, device=dev) for e in range(b)]
        picks = torch.cat(drawn).tolist()
        w_all = last_w.tolist()
        for e in range(b):
            if why[e] is not None:
                continue
            t = int(picks[e])
            if t == eos:
                why[e] = "eos"
                continue
            seen[e, t] = True
            w = [round(float(x), 5) for x in w_all[e]]
            ws[e].append(w)
            count[e] += 1
            delta = texts[e].add(t)
            moved.append({"episode": e, "step": count[e], "token_id": t, "text": delta, "merge_w": w,
                          "lead": int(max(range(k), key=lambda j: w[j]))})
            if _stopped(texts[e].full(), req.stop) is not None:
                why[e] = "stop"
            elif count[e] == req.max_new_tokens:
                why[e] = "length"
            else:
                nxt[e * k:(e + 1) * k, 0], go[e * k:(e + 1) * k, 0] = t, True
        if moved:
            yield {"step": step, "episodes": moved}
        if not bool(go.any()):
            continue
        nxt_d = nxt.to(dev)
        out = feed(nxt_d, torch.zeros_like(nxt_d), None if bool(go.all()) else go.to(dev))
        new, new_w = logits(out.hidden[:, -1]), out.merge_w[:, -1]
        keep = go[::k, 0].to(dev)
        last = torch.where(keep[:, None], new, last)
        last_w = torch.where(keep[:, None], new_w, last_w)
    results = []
    for e, (trunk, _, _) in enumerate(eps[:n_real]):
        full = texts[e].full()
        cut_at = _stopped(full, req.stop)
        shares = [round(sum(w[j] for w in ws[e]) / max(len(ws[e]), 1), 5) for j in range(k)]
        results.append({"text": full if cut_at is None else full[:cut_at], "token_ids": texts[e].ids,
                        "merge_w": ws[e], "lead": [int(max(range(k), key=lambda j: w[j])) for w in ws[e]],
                        "shares": shares, "stop": why[e], "prompt_tokens": len(trunk)})
    yield {"done": True, "mode": "merged", "episodes": results, "steps": step,
           "elapsed_s": round(time.perf_counter() - t0, 4)}


def score(st: _State, req: StrandScoreRequest) -> dict[str, Any]:
    """Each row's log-probability of each candidate after the trunk (tick -1) and its prefix (tick 0): one strand
    episode per candidate, every row continuing with it at tick 0, every request episode's in one forward. In merged
    mode, the merged text's. With ``episodes`` the response lists each episode's result under ``episodes``."""
    model, tok, dev = st.model, st.tokenizer, st.device
    k = model.config.strand_k
    eps = _episodes(st, req)
    if req.mode == "merged":
        res = _score_merged(st, req, eps)
        if req.episodes is None:
            return {"candidates": req.candidates, "mode": "merged", **res[0]}
        return {"candidates": req.candidates, "mode": "merged", "episodes": res}
    cands = [_encode(tok, c) for c in req.candidates]
    if any(not c for c in cands):
        raise ValueError("every candidate needs at least one token")
    n_c = len(cands)
    length = max(len(t) + max(len(p) for p in ps) for t, ps, _ in eps) + max(len(c) for c in cands)
    if length > st.max_len:
        raise ValueError(f"episode of {length} tokens exceeds the context ({st.max_len})")
    n = len(eps) * n_c * k
    if n * length > st.max_rows * st.max_len:
        raise ValueError(f"{len(eps)} episodes x {n_c} candidates x {k} rows x {length} tokens exceeds the server's "
                         f"budget ({st.max_rows} rows x {st.max_len} tokens, --strands-max-rows)")
    ids = torch.zeros(n, length, dtype=torch.long)
    ticks = torch.full((n, length), PAD_TICK, dtype=torch.long)
    valid = torch.zeros(n, length, dtype=torch.bool)
    spans = []
    for e, (trunk, prefixes, _) in enumerate(eps):
        for c, cand in enumerate(cands):
            for r in range(k):
                row = trunk + prefixes[r] + cand
                i = (e * n_c + c) * k + r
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
    per = torch.zeros(len(eps), n_c, k, dtype=torch.float64)
    tokens: list[list[list[list[float]]]] = [[[[] for _ in range(k)] for _ in range(n_c)] for _ in eps]
    at = 0
    for i, start, cand in spans:
        ec, r = divmod(i, k)
        e, c = divmod(ec, n_c)
        vals = picked[at:at + len(cand)]
        at += len(cand)
        tokens[e][c][r] = [round(v, 5) for v in vals]
        per[e, c, r] = sum(vals)
    results = []
    for e in range(len(eps)):
        probs = torch.softmax(per[e], 0)
        results.append({"rows": [{"row": r, "logprob": [round(float(per[e, c, r]), 5) for c in range(n_c)],
                                  "prob": [round(float(probs[c, r]), 5) for c in range(n_c)],
                                  "token_logprobs": [tokens[e][c][r] for c in range(n_c)]} for r in range(k)]})
    if req.episodes is None:
        return {"candidates": req.candidates, **results[0]}
    return {"candidates": req.candidates, "episodes": results}


def _score_merged(st: _State, req: StrandScoreRequest, eps: list[_Episode]) -> list[dict[str, Any]]:
    """The merged text's log-probability of each candidate after each episode's trunk: every row holds the trunk
    (tick -1) and the candidate (tick 0), the rows merged mid-stack under the request's mix, as merged generation reads
    them. Every (episode, candidate) pair is one episode of a single merged prefill (a decoder sized to the request)."""
    model, tok, dev = st.model, st.tokenizer, st.device
    k = model.config.strand_k
    if any(any(p) for _, ps, _ in eps for p in ps):
        raise ValueError("merged mode takes the trunk only (every row holds the same text)")
    if req.mix == "confidence":
        raise ValueError("score takes a fixed mix (K weights or the learned merge), not 'confidence'")
    merge = getattr(model, "strand_merge", None)
    if merge is None:
        raise ValueError("merged mode needs a model with a merge (strand_team)")
    cands = [_encode(tok, c) for c in req.candidates]
    if any(not c for c in cands):
        raise ValueError("every candidate needs at least one token")
    n_c = len(cands)
    pairs = [(trunk, cand) for trunk, _, _ in eps for cand in cands]
    length = max(len(t) + len(c) for t, c in pairs)
    if length > st.max_len:
        raise ValueError(f"episode of {length} tokens exceeds the context ({st.max_len})")
    b = len(pairs)
    if b * k * length > st.max_rows * st.max_len:
        raise ValueError(f"{len(eps)} episodes x {n_c} candidates x {k} rows x {length} tokens exceeds the server's "
                         f"budget ({st.max_rows} rows x {st.max_len} tokens, --strands-max-rows)")
    ids = torch.zeros(b * k, length, dtype=torch.long)
    ticks = torch.full((b * k, length), PAD_TICK, dtype=torch.long)
    valid = torch.zeros(b * k, length, dtype=torch.bool)
    for p, (trunk, cand) in enumerate(pairs):
        row = trunk + cand
        rs = slice(p * k, (p + 1) * k)
        ids[rs, :len(row)] = torch.tensor(row)
        ticks[rs, :len(trunk)] = -1
        ticks[rs, len(trunk):len(row)] = 0
        valid[rs, :len(row)] = True
    with applied(model, req):
        fixed = None
        if isinstance(req.mix, list):
            fixed = merge.fixed_weights(1, 1, dev, merge._present(None))[0, 0].expand(b, length, k)
        dec = StrandDecoder(model, b, "merged", capacity=length)
        held = merge.mix
        merge.mix = None if fixed is not None else held
        try:
            h = _call(dev, dec.feed, ids.to(dev), ticks.to(dev), valid.to(dev), merge_mix=fixed).hidden
        finally:
            merge.mix = held
        w32 = model.get_lm_head_weight().detach().float()
        where = [(p, len(t) - 1 + j, tt) for p, (t, c) in enumerate(pairs) for j, tt in enumerate(c)]
        lp = torch.log_softmax(h[torch.tensor([w[0] for w in where], device=dev),
                                 torch.tensor([w[1] for w in where], device=dev)].float() @ w32.T, -1)
        picked = lp.gather(-1, torch.tensor([w[2] for w in where], device=dev)[:, None]).squeeze(-1).tolist()
    out, at = [], 0
    for e in range(len(eps)):
        per, tokens = [], []
        for c in range(n_c):
            vals = picked[at:at + len(cands[c])]
            at += len(cands[c])
            tokens.append([round(v, 5) for v in vals])
            per.append(sum(vals))
        probs = torch.softmax(torch.tensor(per, dtype=torch.float64), 0).tolist()
        out.append({"merged": {"logprob": [round(v, 5) for v in per], "prob": [round(p_, 5) for p_ in probs],
                               "token_logprobs": tokens}})
    return out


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
