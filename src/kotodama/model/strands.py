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


def default_partner_table(n_links: int, k: int) -> list[list[int]]:
    """The partner table that ``partner_offsets`` implies: table[site][reader] = (reader + offset) % K."""
    return [[(j + off) % k for j in range(k)] for off in partner_offsets(n_links, k)]


def check_partner_table(table: list[list[int]], n_links: int, k: int) -> None:
    """A partner table has one row per link site and one source per reader: a strand index other than the reader,
    or -1 (the reader hears nobody at that site)."""
    if len(table) != n_links or any(len(row) != k for row in table):
        raise ValueError(f"strand_partners must be {n_links} rows (link sites) of {k} sources (readers)")
    for n, row in enumerate(table):
        for j, s in enumerate(row):
            if not (s == -1 or (0 <= s < k and s != j)):
                raise ValueError(f"strand_partners[{n}][{j}] = {s}: a strand in [0, {k}) other than {j}, or -1")


def gather_strands(t: torch.Tensor, k: int, src: tuple[int, ...]) -> torch.Tensor:
    """Row b*K + j  <-  row b*K + src[j] (src[j] = -1 reads the reader's own row; the model zeroes that write)."""
    n = t.shape[0]
    idx = [j if s < 0 else s for j, s in enumerate(src)]
    return t.reshape(n // k, k, *t.shape[1:])[:, idx].reshape(n, *t.shape[1:])


def partner_rows(t: torch.Tensor, k: int, partner: "int | tuple[int, ...]") -> torch.Tensor:
    """Each reader's partner rows: ``partner`` is an offset (roll_strands) or a per-reader source tuple."""
    return roll_strands(t, k, partner) if isinstance(partner, int) else gather_strands(t, k, partner)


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
               valid: torch.Tensor, k: int, offset: "int | tuple[int, ...]",
               block_mask: Optional[object] = None) -> torch.Tensor:
    """``part`` plus the link's write, reading the residual state (the committed blocks' sum + ``part``): the whole
    link step as one function, so a compiled copy fuses the state sum, the link's elementwise work and the add."""
    state = part if stack is None else stack.sum(0) + part
    # the write in the residual stream's dtype: under autocast the state's sum is fp32, and an fp32 write would promote
    # the partial (every later layer and route then runs in fp32, and the fused energy route falls back)
    return part + link(state, ticks, valid, k, offset, block_mask=block_mask).to(part.dtype)


def all_partner_blocks(t: torch.Tensor, k: int) -> torch.Tensor:
    """(B*K, T, ...) strand-major rows -> (B*K, K-1, T, ...): each reader's partners at offsets 1 .. K-1, in order."""
    return torch.stack([roll_strands(t, k, off) for off in range(1, k)], dim=1)


def joint_block_mask(ticks: torch.Tensor, valid: torch.Tensor, k: int,
                     hear: Optional[torch.Tensor] = None) -> object:
    """The flex BlockMask of the joint link: a reader's query may read partner block j's token at (tick t', position
    p') iff t' < t, or t' == t and p' <= p, the token is valid, and the reader hears that source (``hear`` (K, K)
    reader x source, None = all); key index (K-1)*T is the null slot, always allowed. One mask per forward."""
    _, create_block_mask = _flex()
    n, T = ticks.shape
    tq = ticks.to(torch.int32)
    pt = all_partner_blocks(ticks, k).reshape(n, (k - 1) * T)
    pv = all_partner_blocks(valid, k)                                          # (n, K-1, T)
    if hear is not None:
        reader = torch.arange(n, device=ticks.device) % k
        src = (reader[:, None] + torch.arange(1, k, device=ticks.device)[None]) % k           # (n, K-1)
        pv = pv & (hear.to(ticks.device)[reader[:, None], src] > 0)[..., None]
    pv = pv.reshape(n, (k - 1) * T)
    tk = torch.cat([pt, pt.new_full((n, 1), -2)], dim=1).to(torch.int32)
    vk = torch.cat([pv, pv.new_ones((n, 1))], dim=1)
    null = (k - 1) * T

    def mask_mod(b, h, qi, ki):
        t, u = tq[b, qi], tk[b, ki]
        return (ki == null) | (vk[b, ki] & ((u < t) | ((u == t) & (ki % T <= qi))))

    kw = {"_compile": True} if ticks.is_cuda else {}
    return create_block_mask(mask_mod, n, None, T, null + 1, device=ticks.device, **kw)


class StrandLink(nn.Module):
    """One link point. ``partners="one"`` (default): every strand reads one partner strand, at the site's offset or
    partner-table row (see the module docstring). ``partners="all"`` (the joint link): every strand reads all K-1
    partners at once, in one softmax over their tokens (plus the null slot); a learned per-source vector ``src_k``
    (K, D), zero at init, is added to a partner's normalised states before the key projection, so a reader can tell
    which self it is reading. Runtime switches (eval): ``hear`` (K, K) reader x source masks a source's keys;
    ``value_off`` (a list of source strands) zeroes those sources' values for every reader, and ``value_mask`` (K, K)
    reader x source (0 = zero) zeroes them for one reader alone (that reader's direct read of the source, with any
    relay through a third strand kept), both with every attention weight unchanged;
    ``record_mass`` stores the per-source attention mass in ``last_mass``."""

    def __init__(self, hidden_size: int, n_heads: int, head_dim: int, eps: float = 1e-6,
                 write_init: float = 0.1, ema_momentum: float = 0.99, mode: str = "state",
                 partners: str = "one", k: int = 0) -> None:
        super().__init__()
        if partners not in ("one", "all"):
            raise ValueError(f"partners={partners!r}; expected 'one' or 'all'")
        if partners == "all" and (mode != "state" or k < 2):
            raise ValueError("the joint link (partners='all') needs mode='state' and K >= 2")
        self.partners, self.k_strands = partners, k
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
        if partners == "all":
            self.src_k = nn.Parameter(torch.zeros(k, hidden_size))     # which self a key comes from
        self.hear: Optional[torch.Tensor] = None             # joint link: (K, K) reader x source, None = all
        self.value_off: Optional[list[int]] = None           # joint link, eval: sources whose values are zeroed
        self.value_mask: Optional[torch.Tensor] = None       # joint link, eval: (K, K) reader x source value keep
        self.record_mass = False                              # joint link, eval: keep per-source attention mass
        self.last_mass: Optional[dict[str, torch.Tensor]] = None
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

    def forward(self, state: torch.Tensor, ticks: torch.Tensor, valid: torch.Tensor, k: int,
                offset: "int | tuple[int, ...]", impl: str = "auto",
                block_mask: Optional[object] = None) -> torch.Tensor:
        """``state`` (B*K, T, D): the reader's residual state (also the partner's, rolled); ``ticks`` (B*K, T) long;
        ``valid`` (B*K, T) bool (False = padding); ``offset``: the partner offset, or a source strand per reader (a
        partner table row, ``gather_strands``). Returns the write (B*K, T, D) to add to the residual stream."""
        n, T, D = state.shape
        if n % k:
            raise ValueError(f"{n} rows is not a multiple of K={k}")
        if self.partners == "all":
            return self._forward_all(state, ticks, valid, k, impl, block_mask)
        b = n // k
        x = state.float()
        if self.training:
            with torch.no_grad():   # no host sync: a masked mean, and the first measurement replaces the -1 marker
                vf = valid.float()
                r = (x.pow(2).mean(-1).sqrt() * vf).sum() / vf.sum().clamp_min(1.0)
                ema = self.r_ema * self.ema_momentum + r * (1 - self.ema_momentum)
                self.r_ema.copy_(torch.where(self.r_ema < 0, r, ema))
        r_ema = self.r_ema.clamp_min(0.0)

        px, pt, pv = partner_rows(x, k, offset), partner_rows(ticks, k, offset), partner_rows(valid, k, offset)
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

    def _update_r_ema(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                vf = valid.float()
                r = (x.pow(2).mean(-1).sqrt() * vf).sum() / vf.sum().clamp_min(1.0)
                ema = self.r_ema * self.ema_momentum + r * (1 - self.ema_momentum)
                self.r_ema.copy_(torch.where(self.r_ema < 0, r, ema))
        return self.r_ema.clamp_min(0.0)

    def _forward_all(self, state: torch.Tensor, ticks: torch.Tensor, valid: torch.Tensor, k: int, impl: str,
                     block_mask: Optional[object]) -> torch.Tensor:
        """The joint link: keys and values are computed once per strand row, then each reader attends over its K-1
        partners' tokens (concatenated along time) and the null slot, in one softmax."""
        n, T, D = state.shape
        if k != self.k_strands:
            raise ValueError(f"joint link built for K={self.k_strands}, called with K={k}")
        x = state.float()
        r_ema = self._update_r_ema(x, valid)
        H, Dh = self.n_heads, self.head_dim
        src = torch.arange(n, device=x.device) % k                                     # each row's own strand
        q = tick_rope(self.q(self._rms(x, self.q_norm)).view(n, T, H, Dh).transpose(1, 2), ticks)
        hk = self._rms(x, self.kv_norm)                                                # each row as a source
        # the source vector and the trunk marker go into the keys only, as in the one-partner link
        kin = hk + self.src_k[src][:, None, :] + self.trunk_k * (ticks < 0)[..., None]
        k_own = tick_rope(self.k(kin).view(n, T, H, Dh).transpose(1, 2), ticks)
        g = torch.sigmoid((self._rms(x) * self.gate.weight[0]).sum(-1, keepdim=True) + self.gate.bias)
        v_own = (self.v(hk) * g).view(n, T, H, Dh).transpose(1, 2)                     # (n, H, T, Dh)
        if self.value_off:
            keep = torch.ones(k, device=x.device, dtype=v_own.dtype)
            keep[list(self.value_off)] = 0
            v_own = v_own * keep[src][:, None, None, None]
        # each reader's partners at offsets 1..K-1, along time: (n, H, (K-1)*T, Dh)
        kk = all_partner_blocks(k_own, k).permute(0, 2, 1, 3, 4).reshape(n, H, (k - 1) * T, Dh)
        vb = all_partner_blocks(v_own, k)                                              # (n, K-1, H, T, Dh)
        if self.value_mask is not None:
            srcs_ = (src[:, None] + torch.arange(1, k, device=x.device)[None]) % k     # (n, K-1) block -> source
            vb = vb * self.value_mask.to(vb.device, vb.dtype)[src[:, None], srcs_][:, :, None, None, None]
        vv = vb.permute(0, 2, 1, 3, 4).reshape(n, H, (k - 1) * T, Dh)
        kk = torch.cat([kk, self.null_k[None, :, None, :].expand(n, H, 1, Dh)], dim=2)
        vv = torch.cat([vv, vv.new_zeros(n, H, 1, Dh)], dim=2)
        if impl == "auto":
            impl = "flex" if state.is_cuda else "sdpa"
        if impl not in ("flex", "sdpa"):
            raise ValueError(f"impl={impl!r}; expected auto, flex or sdpa")
        if self.record_mass:
            # an explicit score pass (eval): the write comes from these same weights, so mass and write agree
            allow = self._joint_allowed(ticks, valid, k)                               # (n, T, (K-1)T + 1)
            sc = (q.float() @ kk.float().transpose(-1, -2)) * Dh ** -0.5
            w = torch.softmax(sc.masked_fill(~allow[:, None], float("-inf")), dim=-1)  # (n, H, T, (K-1)T + 1)
            per = w[..., :-1].reshape(n, H, T, k - 1, T).sum(-1)                       # mass per partner block
            srcs = (src[:, None] + torch.arange(1, k, device=x.device)[None]) % k      # (n, K-1) block -> source
            by_src = per.new_zeros(n, H, T, k).scatter_(3, srcs[:, None, None, :].expand(n, H, T, k - 1), per)
            self.last_mass = {"by_source": by_src.detach(), "null": w[..., -1].detach()}
            out = w @ vv.float()
        elif impl == "flex":
            out = self._attend_flex_joint(q, kk, vv, ticks, valid, k, block_mask)
        else:
            allow = self._joint_allowed(ticks, valid, k)
            out = F.scaled_dot_product_attention(q, kk, vv, attn_mask=allow[:, None])  # (n, H, T, Dh)
        out = self.o(out.to(q.dtype).transpose(1, 2).reshape(n, T, H * Dh))
        w_ = self.write_size() * r_ema * out
        return w_.to(state.dtype)

    def _joint_allowed(self, ticks: torch.Tensor, valid: torch.Tensor, k: int) -> torch.Tensor:
        """(n, T, (K-1)*T + 1) bool: the joint link's mask (partner blocks, then the null column)."""
        n, T = ticks.shape
        pt = all_partner_blocks(ticks, k)                                              # (n, K-1, T)
        pv = all_partner_blocks(valid, k)
        if self.hear is not None:
            reader = torch.arange(n, device=ticks.device) % k
            srcs = (reader[:, None] + torch.arange(1, k, device=ticks.device)[None]) % k
            pv = pv & (self.hear.to(ticks.device)[reader[:, None], srcs] > 0)[..., None]
        blocks = [allowed_mask(ticks, pt[:, j], pv[:, j]) for j in range(k - 1)]        # each (n, T, T)
        return torch.cat(blocks + [torch.ones(n, T, 1, dtype=torch.bool, device=ticks.device)], dim=-1)

    def _attend_flex_joint(self, q: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor, ticks: torch.Tensor,
                           valid: torch.Tensor, k: int, block_mask: Optional[object]) -> torch.Tensor:
        flex_attention, _ = _flex()
        bm = block_mask if block_mask is not None else joint_block_mask(ticks, valid, k, self.hear)
        dt = torch.bfloat16 if q.is_cuda else q.dtype
        out = flex_attention(q.to(dt), kk.to(dt), vv.to(dt), block_mask=bm,
                             kernel_options=_FLEX_KERNEL_OPTIONS if q.is_cuda else None)
        return out.to(q.dtype)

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

    ``present`` (a sorted list of strand indices, or None = all) merges only those strands: the MLP reads their blocks
    alone (normalised over them, with their input columns), the softmax and the floor ``smooth / len(present)`` run
    over them, and an absent strand gets weight 0. With the present strands' weights unchanged, a merge over a subset
    of a larger K computes exactly what a K = len(present) merge computes.

    ``mix`` (the voice dial; None = the learned weights) fixes the merge by hand: K non-negative weights, or (B, K)
    for one mix per episode, each row normalised to sum 1 and used at every position in place of the learned softmax
    (no smoothing floor). A strand with weight 0 is left out. With ``present`` set, every strand outside it must have
    weight 0.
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
        self.present: Optional[list[int]] = None     # runtime choice (not saved): the strands merged; None = all
        self.mix: Optional[torch.Tensor | list[float]] = None   # runtime choice (not saved): a fixed mix; None = learned

    def _present(self, present: Optional[list[int]]) -> Optional[list[int]]:
        p = self.present if present is None else present
        if p is None:
            return None
        p = sorted(int(j) for j in p)
        if not p or len(set(p)) != len(p) or p[0] < 0 or p[-1] >= self.k:
            raise ValueError(f"present={p}: distinct strands in [0, {self.k})")
        return None if len(p) == self.k else p

    def forward(self, h: torch.Tensor, present: Optional[list[int]] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """h (B*K, S, D) strand-major rows -> merged (B, S, D) and the weights (B, S, K), float32."""
        bk, s, d = h.shape
        if bk % self.k:
            raise ValueError(f"{bk} rows is not a multiple of K={self.k}")
        p = self._present(present)
        hk = h.view(bk // self.k, self.k, s, d)
        if self.mix is not None:
            w = self.fixed_weights(bk // self.k, s, h.device, p)
            return torch.einsum("bsk,bksd->bsd", w.to(h.dtype), hk), w
        if p is None:
            z = hk.permute(0, 2, 1, 3).reshape(bk // self.k, s, self.k * d)
            z = F.rms_norm(z.float(), (self.k * d,), eps=self.eps).to(h.dtype)
            w = torch.softmax(self.down(F.silu(self.up(z))).float(), dim=-1)
            w = (1.0 - self.smooth) * w + self.smooth / self.k
            merged = torch.einsum("bsk,bksd->bsd", w.to(h.dtype), hk)
            return merged, w
        kp = len(p)
        hp = hk[:, p]
        z = hp.permute(0, 2, 1, 3).reshape(bk // self.k, s, kp * d)
        z = F.rms_norm(z.float(), (kp * d,), eps=self.eps).to(h.dtype)
        up_w = torch.cat([self.up.weight[:, j * d:(j + 1) * d] for j in p], dim=1).contiguous()
        wp = torch.softmax(F.linear(F.silu(F.linear(z, up_w)), self.down.weight[p].contiguous()).float(), dim=-1)
        wp = (1.0 - self.smooth) * wp + self.smooth / kp
        merged = torch.einsum("bsk,bksd->bsd", wp.to(h.dtype), hp)
        w = wp.new_zeros(*wp.shape[:-1], self.k)
        w[..., p] = wp
        return merged, w

    def fixed_weights(self, b: int, s: int, device: torch.device, present: Optional[list[int]] = None) -> torch.Tensor:
        """``mix`` as merge weights (b, s, K), float32: each row normalised to sum 1, the same at every position."""
        m = torch.as_tensor(self.mix, dtype=torch.float32, device=device)
        if m.dim() == 1:
            m = m.expand(b, -1)
        if m.shape != (b, self.k):
            raise ValueError(f"mix of shape {tuple(m.shape)}: expected ({self.k},) or ({b}, {self.k})")
        if not bool(torch.isfinite(m).all()) or bool((m < 0).any()):
            raise ValueError("mix weights must be finite and non-negative")
        total = m.sum(-1, keepdim=True)
        if bool((total <= 0).any()):
            raise ValueError("every mix row needs a positive weight")
        if present is not None:
            absent = [j for j in range(self.k) if j not in present]
            if absent and bool((m[:, absent] > 0).any()):
                raise ValueError(f"mix gives weight to strands {absent}, which are not present ({present})")
        return (m / total)[:, None, :].expand(b, s, self.k)

    def combine(self, w: torch.Tensor, t: torch.Tensor, present: Optional[list[int]] = None) -> torch.Tensor:
        """Apply merge weights ``w`` (B, S, K) to strand-major rows ``t`` (B*K, S, ...) over the present strands."""
        p = self._present(present)
        tk = t.view(-1, self.k, *t.shape[1:])
        if p is not None:
            w, tk = w[..., p], tk[:, p]
        return torch.einsum("bsk,bksd->bsd", w.to(t.dtype), tk)


class StrandDelta(nn.Module):
    """A private low-rank delta per strand on one linear map: strand k's map is W + B_k A_k. B (K, out, r) starts at
    zero, so at init every strand's map is W exactly. A (K, r, in) starts random and the same in every strand, so the
    strands' deltas are symmetric at init: what tells them apart is the strand embedding (and the optimizer).

    ``grown`` > 0: the last ``grown`` strands' slices are separate parameters (``A_grow``, ``B_grow``), so an optimizer
    can train a strand added to a trained model without touching the others (its weight decay and step-size rules act
    per tensor). The forward is the same as one (K, ...) tensor."""

    def __init__(self, in_features: int, out_features: int, k: int, rank: int, grown: int = 0):
        super().__init__()
        if not 0 <= grown < k:
            raise ValueError(f"grown={grown} must be in [0, K={k})")
        self.k, self.grown = k, grown
        a0 = torch.randn(1, rank, in_features) * in_features ** -0.5
        self.A = nn.Parameter(a0.repeat(k - grown, 1, 1))
        self.B = nn.Parameter(torch.zeros(k - grown, out_features, rank))
        if grown:
            self.A_grow = nn.Parameter(a0.repeat(grown, 1, 1))
            self.B_grow = nn.Parameter(torch.zeros(grown, out_features, rank))

    def factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """A (K, r, in) and B (K, out, r) over all strands."""
        if not self.grown:
            return self.A, self.B
        return torch.cat([self.A, self.A_grow], 0), torch.cat([self.B, self.B_grow], 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B*K, S, in), strand-major rows -> the delta's output (B*K, S, out)."""
        bk = x.shape[0]
        if bk % self.k:
            raise ValueError(f"{bk} rows is not a multiple of K={self.k}")
        a, b = self.factors()
        xk = x.view(bk // self.k, self.k, *x.shape[1:])
        h = torch.einsum("bksi,kri->bksr", xk, a.to(x.dtype))
        return torch.einsum("bksr,kor->bkso", h, b.to(x.dtype)).reshape(bk, x.shape[1], -1)


class _StrandLinear(nn.Linear):
    """nn.Linear plus a StrandDelta that is added while ``strand_active`` (set by the model for strand batches).
    Attached to an existing nn.Linear by ``attach_strand_deltas``; its own weight keeps its name. ``strand_delta_extra``
    (optional, ``attach_extra_deltas``) is a second per-strand delta added beside the first, B at zero."""

    strand_delta: StrandDelta
    strand_active: bool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias)
        if self.strand_active:
            y = y + self.strand_delta(x)
            extra = getattr(self, "strand_delta_extra", None)
            if extra is not None:
                y = y + extra(x)
        return y


def attach_extra_deltas(linears: list["_StrandLinear"], rank: int) -> None:
    """Give each strand linear a second per-strand delta of ``rank`` beside its first (B at zero, so the model is
    unchanged at init): fresh capacity for a late phase that keeps every self's trained delta."""
    for lin in linears:
        d = lin.strand_delta
        lin.strand_delta_extra = StrandDelta(lin.in_features, lin.out_features, d.k, rank, d.grown).to(
            lin.weight.device)


DELTA_TARGETS = {"o": ("attn", "o_proj"), "gate": ("ffn", "gate_proj"), "up": ("ffn", "up_proj"),
                 "down": ("ffn", "down_proj")}


def attach_strand_deltas(layers: nn.ModuleList, k: int, rank: int, targets: list[str],
                         grown: int = 0) -> list[_StrandLinear]:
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
            lin.strand_delta = StrandDelta(lin.in_features, lin.out_features, k, rank, grown).to(lin.weight.device)
            lin.strand_active = False
            out.append(lin)
    return out


def _fold_grown(state: dict[str, torch.Tensor], base: str, grow: str, dim: int) -> Optional[torch.Tensor]:
    """The base tensor with an earlier grow's rows folded back in (they become old strands); pops the grow key."""
    if base not in state:
        return None
    t = state[base]
    g = state.pop(grow, None)
    return t if g is None else torch.cat([t, g], dim)


def grow_strands(config: dict, state: dict[str, torch.Tensor], new_partners: list[list[int]], n_new: int = 1,
                 row_init: str = "mean") -> tuple[dict, dict[str, torch.Tensor]]:
    """A K-strand checkpoint (its config dict and model state) -> a (K + n_new)-strand one that leaves the old strands
    as they are: every old tensor is copied into place, and the old strands keep their partner-table rows.

    - ``new_partners[site]``: the n_new new strands' sources at each link site (old strands or each other, or -1);
    - the new strands' private parameters are the grow tensors (``strand_k_grown = n_new``; an earlier grow's are
      folded into the base tensors first): delta ``B_grow`` at zero (their maps start as the trunk's), ``A_grow``, the
      embedding and role rows at the old strands' mean (``row_init="mean"``) or zero (``"zero"``, A excepted);
    - the merge gets zero input columns and a zero output row for each new strand (set ``strand_merge.present`` to
      merge the old strands alone, which is then exactly the K-strand merge).

    Under the joint link (``strand_link_partners="all"``) there is no partner table: ``new_partners`` is unused, every
    reader reads every partner, and each ``src_k`` gets a zero row per new strand. A blank newcomer has no valid keys,
    so it adds nothing to an old reader's softmax.

    With the new strands' rows blank (no valid tokens) and nobody reading them, every old strand computes what it
    computed in the K-strand model."""
    if row_init not in ("mean", "zero"):
        raise ValueError(f"row_init={row_init!r}; expected 'mean' or 'zero'")
    k0 = int(config["strand_k"])
    if not k0 or n_new < 1:
        raise ValueError(f"grow needs a strand checkpoint (strand_k={k0}) and n_new >= 1 (got {n_new})")
    k1 = k0 + n_new
    n_sites = len(config["strand_link_layers"])
    joint = config.get("strand_link_partners", "one") == "all"
    table1: Optional[list[list[int]]] = None
    if not joint:
        table0 = config.get("strand_partners") or default_partner_table(n_sites, k0)
        if len(new_partners) != n_sites or any(len(r) != n_new for r in new_partners):
            raise ValueError(f"new_partners must be {n_sites} rows (link sites) of {n_new} sources")
        table1 = [list(table0[n]) + [int(x) for x in new_partners[n]] for n in range(n_sites)]
        check_partner_table(table1, n_sites, k1)

    st = dict(state)
    out: dict[str, torch.Tensor] = {}

    def rows(base: torch.Tensor, dim: int, zero: bool) -> torch.Tensor:
        shape = list(base.shape)
        shape[dim] = n_new
        if zero or row_init == "zero":
            return base.new_zeros(shape)
        return base.mean(dim, keepdim=True).expand(shape).clone()

    emb = _fold_grown(st, "strand_embed", "strand_embed_grow", 0)
    if emb is not None:
        out["strand_embed"], out["strand_embed_grow"] = emb, rows(emb, 0, zero=False)
    role = _fold_grown(st, "strand_role", "strand_role_grow", 1)
    if role is not None:
        out["strand_role"], out["strand_role_grow"] = role, rows(role, 1, zero=False)
    for key in [k_ for k_ in st if k_.endswith(".strand_delta.A")]:
        pre = key[: -len("A")]
        a = _fold_grown(st, pre + "A", pre + "A_grow", 0)
        b = _fold_grown(st, pre + "B", pre + "B_grow", 0)
        assert a is not None and b is not None
        out[pre + "A"], out[pre + "B"] = a, b
        out[pre + "A_grow"] = a.mean(0, keepdim=True).expand(n_new, *a.shape[1:]).clone()
        out[pre + "B_grow"] = b.new_zeros(n_new, *b.shape[1:])
    if "strand_merge.up.weight" in st:
        up, down = st["strand_merge.up.weight"], st["strand_merge.down.weight"]
        d = up.shape[1] // k0
        out["strand_merge.up.weight"] = torch.cat([up, up.new_zeros(up.shape[0], n_new * d)], 1)
        out["strand_merge.down.weight"] = torch.cat([down, down.new_zeros(n_new, down.shape[1])], 0)
    for key in [k_ for k_ in st if k_.endswith(".src_k")]:
        out[key] = torch.cat([st[key], st[key].new_zeros(n_new, st[key].shape[1])], 0)
    for key, v in st.items():
        if key not in out and not key.endswith(("_grow", ".strand_delta.B")):
            out[key] = v
    cfg = dict(config, strand_k=k1, strand_k_grown=n_new, strand_partners=table1)
    return cfg, out
