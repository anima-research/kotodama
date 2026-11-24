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
- each head learns a bias per tick-gap bucket (0, 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64+) plus one for the partner's
  trunk;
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

N_GAP_BUCKETS = 8                    # tick gaps 0, 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64+
TRUNK_BUCKET = N_GAP_BUCKETS         # partner token in its trunk (tick < 0)
N_BUCKETS = N_GAP_BUCKETS + 1
_GAP_EDGES = (1, 2, 4, 8, 16, 32, 64)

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


def gap_bucket(tick_q: torch.Tensor, tick_kv: torch.Tensor) -> torch.Tensor:
    """Bucket index of each (query, key) pair: ``tick_q`` (..., T, 1), ``tick_kv`` (..., 1, S) -> (..., T, S) long.
    Keys in the trunk (tick < 0) get TRUNK_BUCKET; otherwise the log2 bucket of the (non-negative) gap."""
    gap = (tick_q - tick_kv).clamp_min(0)
    b = torch.zeros_like(gap)
    for e in _GAP_EDGES:
        b = b + (gap >= e).long()
    return torch.where(tick_kv < 0, torch.full_like(b, TRUNK_BUCKET), b)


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


class StrandLink(nn.Module):
    """One link point: every strand reads one partner strand (see the module docstring)."""

    def __init__(self, hidden_size: int, n_heads: int, head_dim: int, eps: float = 1e-6,
                 write_init: float = 0.1, ema_momentum: float = 0.99) -> None:
        super().__init__()
        if not 0.0 <= write_init < 1.0:
            raise ValueError(f"write_init={write_init} must be in [0, 1)")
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
        self.gap_bias = nn.Parameter(torch.zeros(n_heads, N_BUCKETS))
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
        q = self.q(self._rms(x, self.q_norm)).view(n, T, H, Dh).transpose(1, 2)            # (n, H, T, Dh)
        hk = self._rms(px, self.kv_norm)
        kk = self.k(hk).view(n, T, H, Dh).transpose(1, 2)
        g = torch.sigmoid(self.gate(self._rms(px)))                                         # (n, T, 1)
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
            bucket = gap_bucket(ticks[:, :, None], pt[:, None, :])                          # (n, T, T)
            bias = self.gap_bias[:, bucket].permute(1, 0, 2, 3)                             # (n, H, T, T)
            bias = bias.masked_fill(~allow[:, None], float("-inf"))
            bias = torch.cat([bias, bias.new_zeros(n, H, T, 1)], dim=-1)                   # null column
            out = F.scaled_dot_product_attention(q, kk, vv, attn_mask=bias)                # (n, H, T, Dh)
        else:
            raise ValueError(f"impl={impl!r}; expected auto, flex or sdpa")
        out = self.o(out.transpose(1, 2).reshape(n, T, H * Dh))
        w = self.write_size() * r_ema * out
        return w.to(state.dtype)

    def _attend_flex(self, q: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor, ticks: torch.Tensor,
                     pt: torch.Tensor, pv: torch.Tensor, block_mask: Optional[object] = None) -> torch.Tensor:
        """The same attention as the sdpa path, with the gap bias computed per score (no (n, H, T, T) tensor)."""
        flex_attention, _ = _flex()
        n, H, T, Dh = q.shape
        tq = ticks.to(torch.int32)
        tk = torch.cat([pt, pt.new_full((n, 1), -2)], dim=1).to(torch.int32)
        gb = self.gap_bias.float()

        def score_mod(score, b, h, qi, ki):
            t, u = tq[b, qi], tk[b, ki]
            gap = torch.clamp(t - u, min=0)
            bk = (gap >= 1).to(torch.int32) + (gap >= 2).to(torch.int32) + (gap >= 4).to(torch.int32) \
                + (gap >= 8).to(torch.int32) + (gap >= 16).to(torch.int32) + (gap >= 32).to(torch.int32) \
                + (gap >= 64).to(torch.int32)
            bk = torch.where(u < 0, TRUNK_BUCKET, bk)
            return torch.where(ki == T, score, score + gb[h, bk])

        bm = block_mask if block_mask is not None else flex_block_mask(ticks, pt, pv)
        dt = torch.bfloat16 if q.is_cuda else q.dtype
        out = flex_attention(q.to(dt), kk.to(dt), vv.to(dt), score_mod=score_mod, block_mask=bm,
                             kernel_options=_FLEX_KERNEL_OPTIONS if q.is_cuda else None)
        return out.float()
