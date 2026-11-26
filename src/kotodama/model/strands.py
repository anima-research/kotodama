"""Strands: K instances of one model that run side by side and read each other's hidden states.

A strand batch holds ``B`` episodes of ``K`` strands each, flattened to ``B * K`` sequences (strand-major inside an
episode: rows ``b * K + k``). Every token carries a **tick** (int): the time at which it exists. Trunk tokens, the
text every strand shares before the fork, carry tick -1; branch tokens carry a non-negative tick (a post's rank in a
thread, or the token offset since the fork). A **link** after a chosen layer lets strand ``k`` read one partner strand
``(k + offset) % K`` with causal cross-attention:

- a query token at (tick t, position p) may read a partner token at (tick t', position p') iff t' < t, or t' == t and
  p' <= p (so two trunk tokens read causally by position, and a branch token reads the partner's whole trunk);
- both sides are RMS-normalised; the partner's values are scaled by a per-token gate sigmoid(w . rms(h) + b), b = 2
  at init;
- one null slot per head (a learned key, a zero value) lets a query read nothing;
- time enters through rotary embeddings on the link's queries and keys at the token's tick (trunk ticks at 0, branch
  tick t at t + 1), so a head can learn sensitivity to the tick gap through its projections, and a learned vector is
  added to the partner's normalised trunk states before the key projection (the partner's trunk is told apart);
- the write added to the reader's residual stream is ``max(tanh(alpha), floor) * r_ema * O(attn)``, where ``r_ema``
  is a running mean of the reader state's per-token RMS (a buffer, updated in training) and ``floor`` a trainer-set
  minimum that keeps a young link from closing. alpha = 0 writes exactly zero.

Each link reads states from before its own write, so one teacher-forced pass over whole episodes computes the same
states as producing the episodes tick by tick.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

ROPE_THETA = 10000.0

_FLEX = None
# Smaller tiles than flex's defaults: at head_dim 128 the default backward kernel needs more shared memory (~265 KB)
# than a B200 SM has (227 KB).
_FLEX_KERNEL_OPTIONS = {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32,
                        "num_stages": 1}


def _flex():
    """flex_attention compiled once (eager flex materialises scores; the compiled kernel does not)."""
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        _FLEX = (torch.compile(flex_attention, dynamic=False), create_block_mask)
    return _FLEX


def partner_offsets(n_links: int, k: int) -> list[int]:
    """Partner offset per link point: 1, 2, ..., K-1, 1, 2, ... (every strand hears every other within K-1 links)."""
    if k < 2:
        raise ValueError(f"strands need K >= 2, got {k}")
    return [1 + (n % (k - 1)) for n in range(n_links)]


def tick_rope(x: torch.Tensor, ticks: torch.Tensor) -> torch.Tensor:
    """Rotary embedding of ``x`` (n, H, T, Dh) at positions from ``ticks`` (n, T): trunk (tick < 0) at 0, branch tick
    t at t + 1 (half-split rotation, fp32 angles)."""
    dh = x.shape[-1]
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh))
    pos = (ticks.clamp(min=-1) + 1).to(torch.float32)
    ang = pos[:, None, :, None] * inv                                       # (n, 1, T, Dh/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., : dh // 2].float(), x[..., dh // 2:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


def allowed_mask(tick_q: torch.Tensor, tick_kv: torch.Tensor, valid_kv: torch.Tensor) -> torch.Tensor:
    """(N, T) query ticks, (N, S) key ticks, (N, S) key validity -> (N, T, S) bool: t' < t, or t' == t and p' <= p."""
    T, S = tick_q.shape[1], tick_kv.shape[1]
    tq = tick_q[:, :, None]
    tk = tick_kv[:, None, :]
    pq = torch.arange(T, device=tick_q.device)[None, :, None]
    pk = torch.arange(S, device=tick_q.device)[None, None, :]
    return ((tk < tq) | ((tk == tq) & (pk <= pq))) & valid_kv[:, None, :]


def roll_strands(t: torch.Tensor, k: int, offset: int) -> torch.Tensor:
    """Row b*K + j  <-  row b*K + (j + offset) % K: each strand's partner at this offset."""
    n = t.shape[0]
    return t.reshape(n // k, k, *t.shape[1:]).roll(-offset, dims=1).reshape(n, *t.shape[1:])


def flex_block_mask(ticks: torch.Tensor, pt: torch.Tensor, pv: torch.Tensor) -> object:
    """The flex BlockMask of ``allowed_mask`` plus the null slot (key index T, always allowed): (n, T) query ticks,
    (n, T) partner ticks and validity. Depends only on the batch and the partner offset, so one forward builds one per
    offset and every link at that offset reuses it."""
    _, create_block_mask = _flex()
    n, T = ticks.shape
    tq = ticks.to(torch.int32)
    tk = torch.cat([pt, pt.new_full((n, 1), -2)], dim=1).to(torch.int32)
    vk = torch.cat([pv, pv.new_ones((n, 1))], dim=1)

    def mask_mod(b, h, qi, ki):
        t, u = tq[b, qi], tk[b, ki]
        return (ki == T) | (vk[b, ki] & ((u < t) | ((u == t) & (ki <= qi))))

    kw = {"_compile": True} if ticks.is_cuda else {}
    return create_block_mask(mask_mod, n, None, T, T + 1, device=ticks.device, **kw)


def link_write(link: "StrandLink", stack: Optional[torch.Tensor], part: torch.Tensor, ticks: torch.Tensor,
               valid: torch.Tensor, k: int, offset: int, block_mask: Optional[object] = None) -> torch.Tensor:
    """``part`` plus the link's write, reading the residual state (the committed blocks' sum + ``part``): the whole
    link step as one function, so a compiled copy fuses the state sum, the link's elementwise work and the add."""
    state = part if stack is None else stack.sum(0) + part
    # the write in the residual stream's dtype: under autocast the state's sum is fp32, and an fp32 write would promote
    # the partial (every later layer and route then runs in fp32, and the fused energy route falls back)
    return part + link(state, ticks, valid, k, offset, block_mask=block_mask).to(part.dtype)


class StrandLink(nn.Module):
    """One link point: every strand reads one partner strand (see the module docstring)."""

    def __init__(self, hidden_size: int, n_heads: int, head_dim: int, eps: float = 1e-6,
                 write_init: float = 0.1, ema_momentum: float = 0.99, mode: str = "state") -> None:
        super().__init__()
        if not 0.0 <= write_init < 1.0:
            raise ValueError(f"write_init={write_init} must be in [0, 1)")
        if mode not in ("state", "diff"):
            raise ValueError(f"mode={mode!r}; expected 'state' or 'diff'")
        # mode "diff": keys and values read the partner's state minus the reader's own at the same position, scaled by
        # 1 / r_ema (not RMS-normalised, so a small difference stays small); identical strands then write exactly 0.
        self.mode = mode
        self.n_heads, self.head_dim, self.eps, self.ema_momentum = n_heads, head_dim, eps, ema_momentum
        inner = n_heads * head_dim
        self.q_norm = nn.Parameter(torch.ones(hidden_size))
        self.kv_norm = nn.Parameter(torch.ones(hidden_size))
        self.q = nn.Linear(hidden_size, inner, bias=False)
        self.k = nn.Linear(hidden_size, inner, bias=False)
        self.v = nn.Linear(hidden_size, inner, bias=False)
        self.o = nn.Linear(inner, hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size, 1)
        self.null_k = nn.Parameter(torch.zeros(n_heads, head_dim))
        self.trunk_k = nn.Parameter(torch.zeros(hidden_size))     # added to the partner's normalised trunk states
        self.alpha = nn.Parameter(torch.tensor(math.atanh(write_init)))
        self.register_buffer("r_ema", torch.tensor(-1.0))   # < 0: not yet measured (the first training call sets it)
        self.floor = 0.0                                      # trainer-set minimum write size (python float)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for lin in (self.q, self.k, self.v, self.o):
            nn.init.normal_(lin.weight, std=lin.in_features ** -0.5)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)

    def _rms(self, x: torch.Tensor, w: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return y * w if w is not None else y

    def write_size(self) -> torch.Tensor:
        a = torch.tanh(self.alpha)
        return torch.clamp(a, min=self.floor) if self.floor > 0 else a

    def forward(self, state: torch.Tensor, ticks: torch.Tensor, valid: torch.Tensor, k: int, offset: int,
                impl: str = "auto", block_mask: Optional[object] = None) -> torch.Tensor:
        """``state`` (B*K, T, D): the reader's residual state (also the partner's, rolled); ``ticks`` (B*K, T) long;
        ``valid`` (B*K, T) bool (False = padding). Returns the write (B*K, T, D) to add to the residual stream."""
        n, T, D = state.shape
        if n % k:
            raise ValueError(f"{n} rows is not a multiple of K={k}")
        b = n // k
        x = state.float()
        if self.training:
            with torch.no_grad():   # no host sync: a masked mean, and the first measurement replaces the -1 marker
                vf = valid.float()
                r = (x.pow(2).mean(-1).sqrt() * vf).sum() / vf.sum().clamp_min(1.0)
                ema = self.r_ema * self.ema_momentum + r * (1 - self.ema_momentum)
                self.r_ema.copy_(torch.where(self.r_ema < 0, r, ema))
        r_ema = self.r_ema.clamp_min(0.0)

        px, pt, pv = roll_strands(x, k, offset), roll_strands(ticks, k, offset), roll_strands(valid, k, offset)
        H, Dh = self.n_heads, self.head_dim
        q = tick_rope(self.q(self._rms(x, self.q_norm)).view(n, T, H, Dh).transpose(1, 2), ticks)   # (n, H, T, Dh)
        if self.mode == "diff":
            hk = (px - x) / r_ema.clamp_min(self.eps) * self.kv_norm
        else:
            hk = self._rms(px, self.kv_norm)
        kk = tick_rope(self.k(hk + self.trunk_k * (pt < 0)[..., None]).view(n, T, H, Dh).transpose(1, 2), pt)
        # the gate as a dot along D (a Linear(D, 1) runs as a K = 1 GEMM in its backward, the slowest kernel of the link)
        g = torch.sigmoid((self._rms(px) * self.gate.weight[0]).sum(-1, keepdim=True) + self.gate.bias)   # (n, T, 1)
        vv = (self.v(hk) * g).view(n, T, H, Dh).transpose(1, 2)
        # null slot appended at index T: learned key, zero value, always allowed, bias 0
        kk = torch.cat([kk, self.null_k[None, :, None, :].expand(n, H, 1, Dh)], dim=2)
        vv = torch.cat([vv, vv.new_zeros(n, H, 1, Dh)], dim=2)
        if impl == "auto":
            impl = "flex" if state.is_cuda else "sdpa"
        if impl == "flex":
            out = self._attend_flex(q, kk, vv, ticks, pt, pv, block_mask)
        elif impl == "sdpa":
            allow = allowed_mask(ticks, pt, pv)                                             # (n, T, T)
            allow = torch.cat([allow, allow.new_ones(n, T, 1)], dim=-1)[:, None]          # null column
            out = F.scaled_dot_product_attention(q, kk, vv, attn_mask=allow)              # (n, H, T, Dh)
        else:
            raise ValueError(f"impl={impl!r}; expected auto, flex or sdpa")
        out = self.o(out.transpose(1, 2).reshape(n, T, H * Dh))
        w = self.write_size() * r_ema * out
        return w.to(state.dtype)

    def _attend_flex(self, q: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor, ticks: torch.Tensor,
                     pt: torch.Tensor, pv: torch.Tensor, block_mask: Optional[object] = None) -> torch.Tensor:
        """The same attention as the sdpa path through flex with a block mask (no score_mod: nothing learned inside
        the kernel, so its backward is a plain attention backward)."""
        flex_attention, _ = _flex()
        bm = block_mask if block_mask is not None else flex_block_mask(ticks, pt, pv)
        dt = torch.bfloat16 if q.is_cuda else q.dtype
        out = flex_attention(q.to(dt), kk.to(dt), vv.to(dt), block_mask=bm,
                             kernel_options=_FLEX_KERNEL_OPTIONS if q.is_cuda else None)
        return out.float()


class StrandMerge(nn.Module):
    """The top choke point: one hidden state per position from the K strands' final (normalised) states, as a learned
    per-position softmax over strands (ParScale's dynamic weighted sum, arXiv 2505.10475). The weights come from a
    small MLP over the RMS-normalised concatenation of the K states; label smoothing keeps every strand's weight at
    least ``smooth / K``. The output projection starts at zero, so at init the merge is the plain mean of the strands.
    """

    def __init__(self, hidden_size: int, k: int, mlp_size: int = 256, smooth: float = 0.1, eps: float = 1e-6):
        super().__init__()
        if not 0.0 <= smooth < 1.0:
            raise ValueError(f"smooth={smooth} must be in [0, 1)")
        self.k, self.smooth, self.eps = k, smooth, eps
        self.up = nn.Linear(k * hidden_size, mlp_size, bias=False)
        self.down = nn.Linear(mlp_size, k, bias=False)
        nn.init.normal_(self.up.weight, std=(k * hidden_size) ** -0.5)
        nn.init.zeros_(self.down.weight)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h (B*K, S, D) strand-major rows -> merged (B, S, D) and the weights (B, S, K), float32."""
        bk, s, d = h.shape
        if bk % self.k:
            raise ValueError(f"{bk} rows is not a multiple of K={self.k}")
        hk = h.view(bk // self.k, self.k, s, d)
        z = hk.permute(0, 2, 1, 3).reshape(bk // self.k, s, self.k * d)
        z = F.rms_norm(z.float(), (self.k * d,), eps=self.eps).to(h.dtype)
        w = torch.softmax(self.down(F.silu(self.up(z))).float(), dim=-1)
        w = (1.0 - self.smooth) * w + self.smooth / self.k
        merged = torch.einsum("bsk,bksd->bsd", w.to(h.dtype), hk)
        return merged, w


class StrandDelta(nn.Module):
    """A private low-rank delta per strand on one linear map: strand k's map is W + B_k A_k. B (K, out, r) starts at
    zero, so at init every strand's map is W exactly. A (K, r, in) starts random and the same in every strand, so the
    strands' deltas are symmetric at init: what tells them apart is the strand embedding (and the optimizer)."""

    def __init__(self, in_features: int, out_features: int, k: int, rank: int):
        super().__init__()
        self.k = k
        self.A = nn.Parameter((torch.randn(1, rank, in_features) * in_features ** -0.5).repeat(k, 1, 1))
        self.B = nn.Parameter(torch.zeros(k, out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B*K, S, in), strand-major rows -> the delta's output (B*K, S, out)."""
        bk = x.shape[0]
        if bk % self.k:
            raise ValueError(f"{bk} rows is not a multiple of K={self.k}")
        xk = x.view(bk // self.k, self.k, *x.shape[1:])
        h = torch.einsum("bksi,kri->bksr", xk, self.A.to(x.dtype))
        return torch.einsum("bksr,kor->bkso", h, self.B.to(x.dtype)).reshape(bk, x.shape[1], -1)


class _StrandLinear(nn.Linear):
    """nn.Linear plus a StrandDelta that is added while ``strand_active`` (set by the model for strand batches).
    Attached to an existing nn.Linear by ``attach_strand_deltas``; its own weight keeps its name."""

    strand_delta: StrandDelta
    strand_active: bool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self.strand_active:
            y = y + self.strand_delta(x)
        return y


DELTA_TARGETS = {"o": ("attn", "o_proj"), "gate": ("ffn", "gate_proj"), "up": ("ffn", "up_proj"),
                 "down": ("ffn", "down_proj")}


def attach_strand_deltas(layers: nn.ModuleList, k: int, rank: int, targets: list[str]) -> list[_StrandLinear]:
    """Give every layer's named linear maps (keys of DELTA_TARGETS) a private low-rank delta per strand."""
    out: list[_StrandLinear] = []
    for layer in layers:
        for t in targets:
            if t not in DELTA_TARGETS:
                raise ValueError(f"unknown strand delta target {t!r}; expected some of {sorted(DELTA_TARGETS)}")
            parent, name = DELTA_TARGETS[t]
            lin = getattr(getattr(layer, parent), name)
            if type(lin) is _StrandLinear:      # a module shared between layers (loop repeats): attached once
                continue
            if type(lin) is not nn.Linear:
                raise TypeError(f"{parent}.{name} is {type(lin).__name__}, not nn.Linear")
            lin.__class__ = _StrandLinear
            lin.strand_delta = StrandDelta(lin.in_features, lin.out_features, k, rank).to(lin.weight.device)
            lin.strand_active = False
            out.append(lin)
    return out
