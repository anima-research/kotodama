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
    """Masked attention, q (rows, H, n, Dh) over k / v (rows, Hkv, S, Dh), mask (rows, 1, n, S). Grouped-query
    attention runs as plain attention with each kv head's query heads folded into the query length (head h reads kv
    head h // (H / Hkv), as ``enable_gqa`` has it): the memory-efficient kernel takes no ``enable_gqa`` with a mask, and
    the math kernel it falls back to copies every key and value per query head and attends in fp32."""
    rows, h, n, dh = q.shape
    hkv = k.shape[1]
    with sdpa_kernel(_SDPA_BACKENDS):
        if not gqa or hkv == h:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
        g = h // hkv
        qg = q.reshape(rows, hkv, g * n, dh)
        mg = mask[:, :, None].expand(rows, mask.shape[1], g, n, mask.shape[-1]).reshape(rows, mask.shape[1], g * n,
                                                                                        mask.shape[-1])
        out = F.scaled_dot_product_attention(qg, k, v, attn_mask=mg)
        return out.view(rows, hkv, g, n, dh).reshape(rows, h, n, dh)


@dataclass
class StepOutput:
    """``hidden`` (rows, n, D): the final normed state of every new slot (rows = B * K, or B in merged mode);
    ``merge_w`` (B, n, K) float32 in merged mode, else None."""

    hidden: torch.Tensor
    merge_w: Optional[torch.Tensor]


def _hand_mix(mix: torch.Tensor, keep: Optional[torch.Tensor], check: bool = True) -> torch.Tensor:
    """(B, n, K) hand weights -> merge weights, float32: zero where ``keep`` (K,) is 0 (strands outside
    ``strand_merge.present``), normalised to sum 1. ``check=False`` skips the host-side check (inside a CUDA graph)."""
    w = mix.float().clamp_min(0.0)
    if keep is not None:
        w = w * keep
    total = w.sum(-1, keepdim=True)
    if check and bool((total <= 0).any()):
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
    hidden states (and merge weights in merged mode). Logits are ``hidden @ model.get_lm_head_weight().T``.

    ``step(ids, ticks, valid)`` feeds one slot. On CUDA it runs as a CUDA graph, captured at the first step after a
    prefill: every attention reads the whole preallocated capacity under its mask, and every write goes to a slot
    index held on the device, so the step's shapes never change and it makes no host round trip. ``reset()`` empties
    the decoder and keeps its buffers and graph, for the next request with the same switches. Switches that index by
    a Python list on the device (a ``present`` subset, a fixed ``strand_merge.mix``, a link's ``value_off`` /
    ``value_mask``) and a hearing mask held off the device run eagerly instead."""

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
        self._slots: Optional[torch.Tensor] = None     # (n,) the slots the current forward writes
        self._keep: Optional[torch.Tensor] = None      # (K,) the merge's present strands as 0/1, None = all
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._g: dict[str, torch.Tensor] = {}          # the graph's static inputs and outputs
        self._g_out: Optional[StepOutput] = None
        self._capturing = False

    # ── storage ───────────────────────────────────────────────────────────────

    def _reserve(self, need: int, device: torch.device) -> None:
        if need <= self.capacity:
            return
        if self._graph is not None:
            raise ValueError(f"capacity {self.capacity} is full and a CUDA graph holds the buffers: build the decoder "
                             f"with a larger capacity")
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
        """Write (rows, H, n, Dh) keys and values into the current slots (``_slots``) of a (rows, H, cap, Dh)
        store."""
        if store is None or store[0].dtype != k_new.dtype:
            shape = (k_new.shape[0], k_new.shape[1], self.capacity, k_new.shape[3])
            old = store
            store = (k_new.new_zeros(shape), v_new.new_zeros(shape))
            if old is not None:
                store[0][:, :, : self.length] = old[0][:, :, : self.length].to(k_new.dtype)
                store[1][:, :, : self.length] = old[1][:, :, : self.length].to(v_new.dtype)
        store[0].index_copy_(2, self._slots, k_new.to(store[0].dtype))
        store[1].index_copy_(2, self._slots, v_new.to(store[1].dtype))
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
        self._slots = torch.arange(self.length, self.length + n, device=dev)
        self.col.index_copy_(1, self._slots, cols)
        self.tick.index_copy_(1, self._slots, ticks)
        self.valid.index_copy_(1, self._slots, valid)
        self._keep = self._present_keep(dev)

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
        self.next_col.add_(valid.long().sum(1))
        if "pos" in self._g:
            self._g["pos"].fill_(self.length)
        return out

    def _present_keep(self, dev: torch.device) -> Optional[torch.Tensor]:
        merge = getattr(self.model, "strand_merge", None)
        present = None if (merge is None or not self.merge_at) else merge._present(None)
        if present is None:
            return None
        keep = torch.zeros(self.k, device=dev)
        keep[present] = 1.0
        return keep

    # ── single-slot steps as a CUDA graph ─────────────────────────────────────

    def _graph_ok(self, dev: torch.device) -> bool:
        model = self.model
        merge = getattr(model, "strand_merge", None)
        hear = model.strand_hear
        return (dev.type == "cuda" and self.length > 0
                and (not self.merge_at or (merge.present is None and merge.mix is None))
                and (hear is None or hear.device == dev)
                and not any(link.value_off or link.value_mask is not None for link in model.strand_links.values()))

    def _static_step(self) -> StepOutput:
        """One slot from the static inputs in ``_g``; all state moves on the device (no host round trip)."""
        g = self._g
        valid = g["valid"]
        cols = torch.where(valid, self.next_col[:, None], torch.full_like(g["ids"], -1))
        ticks = torch.where(valid, g["ticks"], torch.full_like(g["ticks"], PAD_TICK))
        self._slots = g["pos"]
        self.col.index_copy_(1, g["pos"], cols)
        self.tick.index_copy_(1, g["pos"], ticks)
        self.valid.index_copy_(1, g["pos"], valid)
        out = self._forward(g["ids"], cols, ticks, valid, g.get("mix"))
        self.next_col.add_(valid[:, 0].long())
        g["pos"].add_(1)
        return out

    def _capture(self, merged_mix: bool) -> None:
        dev = self.col.device
        n = self.n_rows
        self._g = {"ids": torch.zeros(n, 1, dtype=torch.long, device=dev),
                   "ticks": torch.zeros(n, 1, dtype=torch.long, device=dev),
                   "valid": torch.zeros(n, 1, dtype=torch.bool, device=dev),
                   "pos": torch.full((1,), self.length, dtype=torch.long, device=dev)}
        if merged_mix:
            self._g["mix"] = torch.ones(self.b, 1, self.k, device=dev)
        self._keep = None
        self._capturing = True
        try:
            # warm-up on a side stream with every slot invalid: it writes one invalid slot and moves nothing else
            side = torch.cuda.Stream(dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._static_step()
                    self._g["pos"].fill_(self.length)
            torch.cuda.current_stream(dev).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._g_out = self._static_step()
            self._g["pos"].fill_(self.length)
            self._graph = graph
        finally:
            self._capturing = False

    @torch.no_grad()
    def step(self, ids: torch.Tensor, ticks: Optional[torch.Tensor] = None, valid: Optional[torch.Tensor] = None,
             merge_mix: Optional[torch.Tensor] = None) -> StepOutput:
        """One slot of every row: (B*K, 1) inputs as for :meth:`feed`. On CUDA after a prefill, a CUDA graph replay
        (captured at the first call; later calls must keep the same switches and the same use of ``merge_mix``);
        elsewhere, :meth:`feed`. In merged mode the rows must agree (not checked on the graph path)."""
        if ids.shape != (self.n_rows, 1):
            raise ValueError(f"step takes ({self.n_rows}, 1) ids, got {tuple(ids.shape)}")
        dev = ids.device
        if not self._graph_ok(dev):
            return self.feed(ids, ticks, valid, merge_mix)
        if merge_mix is not None and (self.mode != "merged" or merge_mix.shape != (self.b, 1, self.k)):
            raise ValueError(f"merge_mix must be ({self.b}, 1, {self.k}) in merged mode")
        if self.length + 1 > self.capacity:
            raise ValueError(f"capacity {self.capacity} is full")
        deltas = getattr(self.model, "_strand_delta_linears", [])
        saved = [lin.strand_active for lin in deltas]
        for lin in deltas:
            lin.strand_active = not self.model.strand_delta_off
        try:
            if self._graph is None:
                self._capture(merge_mix is not None)
            elif ("mix" in self._g) != (merge_mix is not None):
                raise ValueError("this decoder's graph was captured with" + ("" if "mix" in self._g else "out") +
                                 " merge_mix; keep to it")
            g = self._g
            g["ids"].copy_(ids)
            g["ticks"].copy_(torch.zeros_like(ids) if ticks is None else ticks)
            g["valid"].copy_(torch.ones_like(ids, dtype=torch.bool) if valid is None else valid)
            if merge_mix is not None:
                g["mix"].copy_(merge_mix)
            self._graph.replay()
        finally:
            for lin, a in zip(deltas, saved):
                lin.strand_active = a
        self.length += 1
        out = self._g_out
        return StepOutput(hidden=out.hidden.clone(), merge_w=None if out.merge_w is None else out.merge_w.clone())

    def reset(self) -> None:
        """Empty the decoder (every slot invalid, every row at column 0) and keep its buffers and graph."""
        self.length = 0
        if self.capacity:
            self.col.fill_(-1)
            self.tick.fill_(PAD_TICK)
            self.valid.fill_(False)
            self.next_col.zero_()
        if "pos" in self._g:
            self._g["pos"].fill_(0)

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
                    merge_w = _hand_mix(merge_mix, self._keep, check=self._graph is None and not self._capturing)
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
        # every slot of the capacity under the mask (unused slots are invalid): the shapes never change
        allow = kvalid[:, None, :] & (kcol[:, None, :] <= cols[:, :, None])
        own = torch.arange(self.capacity, device=x.device)[None, None, :] == self._slots[None, :, None]
        allow = allow | (own & ~valid[:, :, None])
        out = _sdpa(q, self.kv[i][0], self.kv[i][1], allow[:, None], gqa=True)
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
        end = self.capacity
        ck, cv = self.link_kv[i]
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
