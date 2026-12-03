"""Cached decoding for strands models (kotodama.model.strands): K rows per episode, joint links, the mid-stack merge.

The uncached strand forward (``KotodamaModel.forward(strand_ticks=...)``) is the reference: on the same episode, a
:class:`StrandDecoder` fed slot by slot computes what that forward computes at every position. Its state:

- **AttnRes needs no cache.** Every route mixes one position's committed blocks and partial over depth, so a step
  builds its new positions' blocks from scratch, as the uncached forward does at those positions.
- **Self-attention keys and values** per effective layer: one cache row per strand row (B * K) up to the merge layer,
  then one per episode (B) in merged mode, or B * K in per-row mode.
- **The link cache** per link site: every row's link keys (with tick rotary, the source vector and the trunk marker)
  and gated values. A reader attends over its partners' cached slots and the null slot. Hearing and the value
  switches (``value_off``, ``value_mask``) act when the cache is read, so the cache holds raw values.

**Slots.** The caches are indexed by slot (storage order). Each slot carries its token's column (the rotary position
and the link's position), tick and validity, and every mask is built from those as the uncached forward builds them:
self-attention reads its own row's valid slots at columns up to its own; a link reads a partner's valid slots at
(tick u, column p') with u < t, or u == t and p' <= p, from sources the reader hears. A row that does not advance in
a step holds an invalid slot there, which nothing reads. So rows may advance at different times and prompts may have
different lengths.

**Order.** A slot's state is final when it is computed, so a token must be fed after every token it can see (equal
(tick, column) tokens may share a step: they read each other's new slots in that forward). :func:`advance_mask`
picks the rows that may advance under that rule.

**Modes.** ``"rows"``: every row runs the whole stack (the forward without ``strand_merge_mid``). ``"merged"``: the
rows of an episode hold the same text in lockstep; at ``strand_merge_layer`` the decoder merges them as
``StrandMerge`` does and runs the remaining layers once per episode, returning the merge weights.

The model's runtime switches (``strand_cut``, ``strand_hear``, ``strand_delta_off``, ``strand_merge.present`` /
``mix``, each link's ``value_off`` / ``value_mask``) are read at every step, so a session should keep them fixed:
changing one mid-session mixes two models in one cache. The model must be in eval mode (a link's ``r_ema`` and
anything else that updates in training would move)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kotodama.model import strands as st
from kotodama.model.llama import KotodamaModel, apply_rope

PAD_TICK = 2 ** 30
MODES = ("rows", "merged")
# Masked attention whose shape changes every step: cuDNN's SDPA re-plans its graph per new shape (~12 ms of host time a
# call on a B200, most of a decode step), so the decoder keeps to the memory-efficient and math kernels.
_SDPA_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, gqa: bool = False) -> torch.Tensor:
    with sdpa_kernel(_SDPA_BACKENDS):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)


@dataclass
class StepOutput:
    """``hidden`` (rows, n, D): the final normed state of every new slot (rows = B * K, or B in merged mode);
    ``merge_w`` (B, n, K) float32 in merged mode, else None."""

    hidden: torch.Tensor
    merge_w: Optional[torch.Tensor]


def _hand_mix(mix: torch.Tensor, present: Optional[list[int]]) -> torch.Tensor:
    """(B, n, K) hand weights -> merge weights, float32: zero outside ``present``, normalised to sum 1."""
    w = mix.float().clamp_min(0.0)
    if present is not None:
        keep = torch.zeros(w.shape[-1], device=w.device)
        keep[present] = 1.0
        w = w * keep
    total = w.sum(-1, keepdim=True)
    if bool((total <= 0).any()):
        raise ValueError("merge_mix needs a positive weight on a present strand at every position")
    return w / total


def advance_mask(next_tick: torch.Tensor, next_col: torch.Tensor, active: torch.Tensor, k: int,
                 coupled: bool) -> torch.Tensor:
    """(B*K,) bool: the rows that may feed their next token now. ``next_tick`` / ``next_col``: each row's next token;
    ``active``: rows with a token to feed. Uncoupled (links cut): every active row. Coupled: in each episode, the
    active rows whose (tick, column) is the episode's smallest; equal ones advance together (they read each other in
    the same step), and a row further along waits until nothing it can see is still to come."""
    if not coupled:
        return active.clone()
    n = next_tick.shape[0]
    big = torch.iinfo(torch.long).max
    key_t = torch.where(active, next_tick, torch.full_like(next_tick, big)).view(n // k, k)
    t_min = key_t.min(1, keepdim=True).values
    key_c = torch.where(key_t == t_min, next_col.view(n // k, k), torch.full_like(key_t, big))
    c_min = key_c.min(1, keepdim=True).values
    return ((key_t == t_min) & (key_c == c_min)).view(n) & active


class StrandDecoder:
    """Incremental strand forward over a fixed batch of ``n_episodes`` episodes (see the module docstring).

    ``feed(ids, ticks, valid)`` takes the next ``n`` slots of every row ((B*K, n) each) and returns the new slots'
    hidden states (and merge weights in merged mode). Logits are ``hidden @ model.get_lm_head_weight().T``."""

    def __init__(self, model: KotodamaModel, n_episodes: int, mode: str = "rows", capacity: int = 256) -> None:
        cfg = model.config
        if not cfg.strand_k:
            raise ValueError("StrandDecoder needs a strands model (strand_k > 0)")
        if mode not in MODES:
            raise ValueError(f"mode={mode!r}; expected one of {MODES}")
        if mode == "merged" and not cfg.strand_merge_layer:
            raise ValueError("merged mode needs strand_merge_layer (the diamond)")
        if cfg.strand_link_partners != "all":
            raise NotImplementedError("cached decoding covers the joint link (strand_link_partners='all') only")
        if cfg.strand_band_feedback or cfg.latent_feedback:
            raise NotImplementedError("cached decoding does not cover band or latent feedback")
        if model.training:
            raise ValueError("StrandDecoder needs model.eval() (training mode updates link buffers)")
        if model.block_hooks:
            raise NotImplementedError("cached decoding does not run block_hooks")
        self.model, self.cfg, self.mode = model, cfg, mode
        self.k, self.b = cfg.strand_k, n_episodes
        self.n_rows = n_episodes * cfg.strand_k
        self.merge_at = cfg.strand_merge_layer if mode == "merged" else 0
        self.capacity = 0
        self.length = 0                       # slots filled (every row has the same number of slots)
        self.next_col = torch.zeros(self.n_rows, dtype=torch.long)
        # per-slot meta of every row: column (-1 = invalid), tick, validity
        self.col = torch.empty(self.n_rows, 0, dtype=torch.long)
        self.tick = torch.empty(self.n_rows, 0, dtype=torch.long)
        self.valid = torch.empty(self.n_rows, 0, dtype=torch.bool)
        self.kv: list[Optional[tuple[torch.Tensor, torch.Tensor]]] = [None] * cfg.num_layers
        self.link_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._initial_capacity = max(1, capacity)

    # ── storage ───────────────────────────────────────────────────────────────

    def _reserve(self, need: int, device: torch.device) -> None:
        if need <= self.capacity:
            return
        cap = max(need, self._initial_capacity, 2 * self.capacity)

        def grow(t: torch.Tensor, fill: int | bool) -> torch.Tensor:
            out = torch.full((t.shape[0], cap), fill, dtype=t.dtype, device=device)
            out[:, : t.shape[1]] = t.to(device)
            return out

        self.col, self.tick, self.valid = grow(self.col, -1), grow(self.tick, PAD_TICK), grow(self.valid, False)
        self.next_col = self.next_col.to(device)

        def grow_kv(pair: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            out = []
            for t in pair:
                g = t.new_zeros(*t.shape[:2], cap, t.shape[3])
                g[:, :, : t.shape[2]] = t
                out.append(g)
            return out[0], out[1]

        self.kv = [None if p is None else grow_kv(p) for p in self.kv]
        self.link_kv = {i: grow_kv(p) for i, p in self.link_kv.items()}
        self.capacity = cap

    def _write(self, store: Optional[tuple[torch.Tensor, torch.Tensor]], k_new: torch.Tensor,
               v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write (rows, H, n, Dh) keys and values into slots [length, length + n) of a (rows, H, cap, Dh) store."""
        if store is None or store[0].dtype != k_new.dtype:
            shape = (k_new.shape[0], k_new.shape[1], self.capacity, k_new.shape[3])
            old = store
            store = (k_new.new_zeros(shape), v_new.new_zeros(shape))
            if old is not None:
                store[0][:, :, : self.length] = old[0][:, :, : self.length].to(k_new.dtype)
                store[1][:, :, : self.length] = old[1][:, :, : self.length].to(v_new.dtype)
        s, n = self.length, k_new.shape[2]
        store[0][:, :, s:s + n] = k_new
        store[1][:, :, s:s + n] = v_new
        return store

    # ── one step ──────────────────────────────────────────────────────────────

    @torch.no_grad()
    def feed(self, ids: torch.Tensor, ticks: Optional[torch.Tensor] = None,
             valid: Optional[torch.Tensor] = None, merge_mix: Optional[torch.Tensor] = None) -> StepOutput:
        """The next ``n`` slots of every row: ``ids`` (B*K, n) long, ``ticks`` (B*K, n) long (default 0), ``valid``
        (B*K, n) bool (default all; an invalid slot is a row that does not advance there). In merged mode every
        episode's rows must hold the same slots, and ``merge_mix`` (B, n, K), non-negative, sets the merge weights of
        each new position by hand (normalised over the strands, zero outside ``strand_merge.present``) in place of
        the merge's own (a per-position ``strand_merge.mix``)."""
        model, cfg, k = self.model, self.cfg, self.k
        if ids.dim() != 2 or ids.shape[0] != self.n_rows:
            raise ValueError(f"ids must be ({self.n_rows}, n), got {tuple(ids.shape)}")
        n = ids.shape[1]
        dev = ids.device
        ticks = torch.zeros_like(ids) if ticks is None else ticks.to(dev)
        valid = torch.ones_like(ids, dtype=torch.bool) if valid is None else valid.to(dev)
        if merge_mix is not None and (self.mode != "merged" or merge_mix.shape != (self.b, n, k)):
            raise ValueError(f"merge_mix must be ({self.b}, {n}, {k}) in merged mode")
        if self.mode == "merged":
            for t in (ids, ticks, valid):
                g = t.view(self.b, k, n)
                if not bool((g == g[:, :1]).all()):
                    raise ValueError("merged mode: every row of an episode must hold the same slots")
        self._reserve(self.length + n, dev)
        cols = self.next_col[:, None] + valid.long().cumsum(1) - 1
        cols = torch.where(valid, cols, torch.full_like(cols, -1))
        ticks = torch.where(valid, ticks, torch.full_like(ticks, PAD_TICK))
        s0 = self.length
        self.col[:, s0:s0 + n], self.tick[:, s0:s0 + n], self.valid[:, s0:s0 + n] = cols, ticks, valid

        deltas = getattr(model, "_strand_delta_linears", [])
        saved = [lin.strand_active for lin in deltas]
        for lin in deltas:
            lin.strand_active = not model.strand_delta_off
        try:
            out = self._forward(ids, cols, ticks, valid, merge_mix)
        finally:
            for lin, a in zip(deltas, saved):
                lin.strand_active = a
        self.length += n
        self.next_col = self.next_col + valid.long().sum(1)
        return out

    def _forward(self, ids: torch.Tensor, cols: torch.Tensor, ticks: torch.Tensor, valid: torch.Tensor,
                 merge_mix: Optional[torch.Tensor] = None) -> StepOutput:
        model, cfg, k = self.model, self.cfg, self.k
        x = model.embed_tokens(ids)
        if not cfg.strand_band_start:
            x = x + model.strand_embed_all().to(x.dtype).repeat(self.b, 1)[:, None, :]
        band_start = cfg.strand_band_start
        links = not model.strand_cut
        roles = cfg.strand_role_bias
        sites = set(model._strand_offsets)
        merge_w: Optional[torch.Tensor] = None
        in_band = True                           # False after the merge: one row per episode

        def band_embed(part: torch.Tensor, stack: Optional[torch.Tensor]) -> torch.Tensor:
            e = model.strand_embed_all().to(part.dtype).repeat(self.b, 1)[:, None, :]
            if cfg.strand_band_embed_scale == "state":
                state = part if stack is None else stack.sum(0) + part
                e = e * state.float().pow(2).mean(-1, keepdim=True).sqrt().to(part.dtype)
            return part + e

        def site(i: int, stack: Optional[torch.Tensor], part: torch.Tensor) -> torch.Tensor:
            if roles:
                role = model.strand_role_all()[model._strand_site_index[i]].to(part.dtype)
                part = part + role.repeat(self.b, 1)[:, None, :]
            return self._link(i, stack, part, cols, ticks, valid) if links else part

        committed: list[torch.Tensor] = []
        stack: Optional[torch.Tensor] = None
        partial = x
        template = x
        for block_start, block_end in model._attn_res_block_ranges:
            if self.merge_at and block_start == self.merge_at:
                state = stack.sum(0) + partial if committed else partial
                if merge_mix is None:
                    _, merge_w = model.strand_merge(state)
                else:
                    merge_w = _hand_mix(merge_mix, model.strand_merge._present(None))
                committed = [model.strand_merge.combine(merge_w, c) for c in committed]
                partial = model.strand_merge.combine(merge_w, partial)
                stack = torch.stack(committed, 0) if committed else None
                template = template.view(self.b, k, *template.shape[1:])[:, 0]
                in_band = False
            if in_band and band_start and block_start == band_start:
                partial = band_embed(partial, stack)
            if committed:
                h_attn, _ = model._route_p12(stack, len(committed), partial, model.layers[block_start].attn_res_query,
                                             model.layers[block_start].attn_res_norm,
                                             energy=model._energy_for(model.layers[block_start], "attn"))
            else:
                h_attn = partial
            committed.append(partial)
            partial = torch.zeros_like(template)
            stack = torch.stack(committed, 0)
            for i in range(block_start, block_end):
                lyr = model.layers[i]
                if in_band and (i - 1) in sites and i != block_start:
                    partial = site(i - 1, stack, partial)
                if in_band and band_start and i == band_start and i != block_start:
                    partial = band_embed(partial, stack)
                if i != block_start:
                    h_attn, _ = model._route_p12(stack, len(committed), partial, lyr.attn_res_query,
                                                 lyr.attn_res_norm, energy=model._energy_for(lyr, "attn"))
                partial = partial + self._attend(i, lyr.attn, lyr.attn_norm(h_attn), cols, valid)
                h_mlp, _ = model._route_p12(stack, len(committed), partial, lyr.mlp_res_query, lyr.mlp_res_norm,
                                            energy=model._energy_for(lyr, "mlp"))
                partial = partial + lyr.ffn(lyr.ffn_norm(h_mlp))
            if in_band and (block_end - 1) in sites:
                partial = site(block_end - 1, stack, partial)
        h_final, _ = model._route_p12(stack, len(committed), partial, model.final_res_query, model.final_res_norm,
                                      energy=model._energy_for(model, "final"))
        return StepOutput(hidden=model.norm(h_final), merge_w=merge_w)

    # ── self-attention over the cache ─────────────────────────────────────────

    def _attend(self, i: int, attn: torch.nn.Module, x: torch.Tensor, cols: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        """The layer's attention for the new slots (same ops as GQAttention._forward_sdpa with position ids), keys
        and values written into layer i's cache; the mask: same row, valid key, key column <= query column (an
        invalid query reads its own slot alone)."""
        rows, n, _ = x.shape
        if rows != self.n_rows:                   # after the merge: one row per episode (the rows agree)
            cols, valid = cols[:: self.k], valid[:: self.k]
            kcol, kvalid = self.col[:: self.k], self.valid[:: self.k]
        else:
            kcol, kvalid = self.col, self.valid
        H, Hkv, Dh = attn.num_heads, attn.num_kv_heads, attn.head_dim
        q = attn.q_proj(x).view(rows, n, H, Dh).transpose(1, 2)
        kk = attn.k_proj(x).view(rows, n, Hkv, Dh).transpose(1, 2)
        vv = attn.v_proj(x).view(rows, n, Hkv, Dh).transpose(1, 2)
        if attn.qk_norm:
            q, kk = attn.q_norm(q), attn.k_norm(kk)
        pos = cols.clamp_min(0)
        cos, sin = self.model.rope_cos[pos], self.model.rope_sin[pos]
        q, kk = apply_rope(q, cos, sin), apply_rope(kk, cos, sin)
        self.kv[i] = self._write(self.kv[i], kk, vv)
        end = self.length + n
        key_c, key_v = kcol[:, :end], kvalid[:, :end]
        allow = key_v[:, None, :] & (key_c[:, None, :] <= cols[:, :, None])
        own = torch.arange(end, device=x.device)[None, None, :] == (self.length + torch.arange(n, device=x.device))[
            None, :, None]
        allow = allow | (own & ~valid[:, :, None])
        k_all, v_all = self.kv[i][0][:, :, :end], self.kv[i][1][:, :, :end]
        out = _sdpa(q, k_all, v_all, allow[:, None], gqa=True)
        return attn.o_proj(out.transpose(1, 2).contiguous().view(rows, n, H * Dh))

    # ── the joint link over the link cache ────────────────────────────────────

    def _link(self, i: int, stack: Optional[torch.Tensor], part: torch.Tensor, cols: torch.Tensor,
              ticks: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """``part`` plus link i's write (StrandLink._forward_all on the new slots, reading every partner's cached
        slots), as strands.link_write adds it."""
        model, k = self.model, self.k
        link = model.strand_links[str(i)]
        state = part if stack is None else stack.sum(0) + part
        x = state.float()
        n_rows, n, _ = x.shape
        H, Dh = link.n_heads, link.head_dim
        r_ema = link.r_ema.clamp_min(0.0)
        src = torch.arange(n_rows, device=x.device) % k
        q = st.tick_rope(link.q(link._rms(x, link.q_norm)).view(n_rows, n, H, Dh).transpose(1, 2), ticks)
        hk = link._rms(x, link.kv_norm)
        kin = hk + link.src_k[src][:, None, :] + link.trunk_k * (ticks < 0)[..., None]
        k_own = st.tick_rope(link.k(kin).view(n_rows, n, H, Dh).transpose(1, 2), ticks)
        g = torch.sigmoid((link._rms(x) * link.gate.weight[0]).sum(-1, keepdim=True) + link.gate.bias)
        v_own = (link.v(hk) * g).view(n_rows, n, H, Dh).transpose(1, 2)
        self.link_kv[i] = self._write(self.link_kv.get(i), k_own, v_own)
        end = self.length + n
        ck, cv = self.link_kv[i][0][:, :, :end], self.link_kv[i][1][:, :, :end]
        offs = torch.arange(1, k, device=x.device)
        reader = src
        srcs = (reader[:, None] + offs[None]) % k                                       # (rows, K-1) block -> source
        part_rows = (torch.arange(n_rows, device=x.device) // k * k)[:, None] + srcs    # partner row of each block
        vb = cv[part_rows]                                                               # (rows, K-1, H, S, Dh)
        if link.value_off:
            keep = torch.ones(k, device=x.device, dtype=vb.dtype)
            keep[list(link.value_off)] = 0
            vb = vb * keep[srcs][:, :, None, None, None]
        if link.value_mask is not None:
            vb = vb * link.value_mask.to(vb.device, vb.dtype)[reader[:, None], srcs][:, :, None, None, None]
        kk = ck[part_rows].permute(0, 2, 1, 3, 4).reshape(n_rows, H, (k - 1) * end, Dh)
        vv = vb.permute(0, 2, 1, 3, 4).reshape(n_rows, H, (k - 1) * end, Dh)
        kk = torch.cat([kk, link.null_k[None, :, None, :].to(kk.dtype).expand(n_rows, H, 1, Dh)], dim=2)
        vv = torch.cat([vv, vv.new_zeros(n_rows, H, 1, Dh)], dim=2)
        # the tick rule over each partner block's slots, the source's validity and hearing; the null slot always
        pt, pc, pv = self.tick[part_rows, :end], self.col[part_rows, :end], self.valid[part_rows, :end]
        tq, cq = ticks[:, None, :, None], cols[:, None, :, None]
        allow = pv[:, :, None, :] & ((pt[:, :, None, :] < tq) | ((pt[:, :, None, :] == tq) & (pc[:, :, None, :] <= cq)))
        hear = model.strand_hear
        if hear is not None:
            allow = allow & (hear.to(x.device)[reader[:, None], srcs] > 0)[:, :, None, None]
        allow = allow.permute(0, 2, 1, 3).reshape(n_rows, n, (k - 1) * end)
        allow = torch.cat([allow, allow.new_ones(n_rows, n, 1)], dim=-1)
        out = _sdpa(q, kk.to(q.dtype), vv.to(q.dtype), allow[:, None])
        out = link.o(out.to(q.dtype).transpose(1, 2).reshape(n_rows, n, H * Dh))
        w = link.write_size() * r_ema * out
        return part + w.to(state.dtype).to(part.dtype)
