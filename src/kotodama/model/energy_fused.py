"""Fused energy routing: kotodama.model.energy_route.route_energy_split in five Triton kernels (CUDA, bf16 sources).

Same op as the PyTorch path (``--attn_res_energy_impl torch``), with the unit step or, under ``damped``, the damped
step of ``energy_route._damped_eta`` (computed per token in registers, without a host sync); every big tensor is read
once per kernel:
- F-A ``_terms_kernel``: per source and token, ρ = rsqrt(mean(x²) + ε) and [P | ℓ] = ρ · x [nw ⊙ U | qw] (one tl.dot).
- F-B ``_steps_mix_kernel``: the mirror-descent steps per token in registers, then h = Σ α_s x_s.
- B-1 ``_g_kernel``: g_s = dh · x_s. B-S ``_steps_bwd_kernel``: the steps' closed-form backward per token (dℓ, dP, dσ,
  the dρ coefficient; under ``damped``, the gradient through the step size η as well). B-2 ``_dx_kernel``: dx for
  every source with split-K partials of dW = Σ ρ x ⊗ dP and dq = Σ ρ dℓ x.
Saved for backward: ρ, [P | ℓ] and α per site (small fp32), never the per-step tensors. Registered as
``kotodama::energy_split_fwd`` / ``energy_split_bwd`` custom ops, so compiled regions treat them as opaque.
``fused_supported`` says when a call can run here; ``route_energy_split_fused`` falls back to the PyTorch path otherwise.

Per-block batching (``--attn_res_energy_impl fused_block``): ``energy_block_terms`` computes every site's [P | ℓ]
against a block's committed sources in one GEMM, and ``route_energy_cached`` runs a site from its slice of it (the
committed sources' terms and their backward move to the block op; see the section below).
"""
from __future__ import annotations

import functools
import math
from typing import Any, Optional

import torch

try:
    import triton
    import triton.language as tl

    AVAILABLE = True
except ImportError:  # CPU-only installs: the PyTorch path serves every call
    AVAILABLE = False

if AVAILABLE:

    @triton.jit
    def _terms_kernel(src_ptr, wq_ptr, rho_ptr, pl_ptr, s_off, BT, eps,
                      D: tl.constexpr, R_: tl.constexpr, RW_: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
        """F-A: for source (s_off + program_id(1)) and BLOCK_T tokens: ρ, and [P | ℓ] = ρ · x [W | q] (fp32)."""
        pid_t = tl.program_id(0)
        s = tl.program_id(1)
        t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        dd = tl.arange(0, BLOCK_D)
        jj = tl.arange(0, RW_)
        src = src_ptr + s.to(tl.int64) * BT * D
        acc = tl.zeros((BLOCK_T, RW_), dtype=tl.float32)
        ss = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            x = tl.load(src + t[:, None].to(tl.int64) * D + d0 + dd[None, :])
            xf = x.to(tl.float32)
            ss += tl.sum(xf * xf, axis=1)
            w = tl.load(wq_ptr + (d0 + dd)[:, None] * RW_ + jj[None, :])
            acc = tl.dot(x, w, acc)
        rho = tl.rsqrt(ss / D + eps)
        so = (s_off + s).to(tl.int64)
        tl.store(rho_ptr + so * BT + t, rho)
        tl.store(pl_ptr + (so * BT + t[:, None].to(tl.int64)) * RW_ + jj[None, :], acc * rho[:, None])


    @triton.jit
    def _src(committed_ptr, partial_ptr, s: tl.constexpr, N_COMMITTED: tl.constexpr, BT, D: tl.constexpr):
        if s < N_COMMITTED:
            return committed_ptr + s * BT * D
        else:
            return partial_ptr


    @triton.jit
    def _pl(pc_ptr, pp_ptr, s: tl.constexpr, t, BT, PC_STRIDE, N_COMMITTED: tl.constexpr, RW_: tl.constexpr):
        """Row pointers (BLOCK_T, 1) of source s's [P | ℓ]: committed rows at pc_ptr with row stride PC_STRIDE, the
        partial's at pp_ptr with row stride RW_."""
        if s < N_COMMITTED:
            return pc_ptr + (s * BT + t[:, None].to(tl.int64)) * PC_STRIDE
        else:
            return pp_ptr + t[:, None].to(tl.int64) * RW_


    @triton.jit
    def _ell(pc_ptr, pp_ptr, sid, t, BT, PC_STRIDE, N_COMMITTED: tl.constexpr, S: tl.constexpr, R_: tl.constexpr,
             RW_: tl.constexpr):
        """ℓ (S_PAD, BLOCK_T) for every source, -inf on padding rows."""
        is_c = sid[:, None] < N_COMMITTED
        lc = tl.load(pc_ptr + (sid[:, None] * BT + t[None, :].to(tl.int64)) * PC_STRIDE + R_, mask=is_c, other=0.0)
        lp = tl.load(pp_ptr + t[None, :].to(tl.int64) * RW_ + R_ + sid[:, None] * 0, mask=sid[:, None] == N_COMMITTED,
                     other=0.0)
        return tl.where(is_c, lc, tl.where(sid[:, None] < S, lp, float("-inf")))


    @triton.jit
    def _row(m, sid, s: tl.constexpr):
        return tl.sum(tl.where(sid[:, None] == s, m, 0.0), axis=0)


    @triton.jit
    def _softmax0(z):
        mx = tl.max(z, axis=0)
        e = tl.exp(z - mx[None, :])
        return e / tl.sum(e, axis=0)[None, :]


    @triton.jit
    def _logsoftmax0(z):
        mx = tl.max(z, axis=0)
        return z - mx[None, :] - tl.log(tl.sum(tl.exp(z - mx[None, :]), axis=0))[None, :]


    @triton.jit
    def _span(pc_ptr, pp_ptr, PC_STRIDE, ell, t, BT, sid, N_COMMITTED: tl.constexpr, S: tl.constexpr,
              R_: tl.constexpr, RW_: tl.constexpr):
        """(max_s P, min_s P, their span) per token and rank column, each (BLOCK_T, R), over the sources whose ℓ is
        finite (span 0 for a token with none)."""
        rr = tl.arange(0, R_)
        pmax = tl.full((t.shape[0], R_), float("-inf"), dtype=tl.float32)
        pmin = tl.full((t.shape[0], R_), float("inf"), dtype=tl.float32)
        for s in tl.static_range(S):
            Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
            act = (_row(ell, sid, s) > float("-inf"))[:, None]
            pmax = tl.where(act, tl.maximum(pmax, Ps), pmax)
            pmin = tl.where(act, tl.minimum(pmin, Ps), pmin)
        return pmax, pmin, tl.where(pmax >= pmin, pmax - pmin, 0.0)


    @triton.jit
    def _lip(sig, span):
        """L = 1/4 Σ_{σ_j < 0} (−σ_j) span_j² per token, (BLOCK_T,)."""
        return 0.25 * tl.sum(tl.maximum(-sig, 0.0)[None, :] * span * span, axis=1)


    @triton.jit
    def _eta(pc_ptr, pp_ptr, PC_STRIDE, sig, ell, t, BT, sid, N_COMMITTED: tl.constexpr, S: tl.constexpr,
             R_: tl.constexpr, RW_: tl.constexpr):
        """The damped step size 1 / max(L, 1) per token, (BLOCK_T,): energy_route._damped_eta over the sources whose
        ℓ is finite."""
        _pmax, _pmin, span = _span(pc_ptr, pp_ptr, PC_STRIDE, ell, t, BT, sid, N_COMMITTED, S, R_, RW_)
        return 1.0 / tl.maximum(_lip(sig, span), 1.0)


    @triton.jit
    def _damp(ell, z, la, eta):
        """The damped step's softmax argument (1 - η) log a + η z on the sources with finite ℓ, ℓ elsewhere."""
        return tl.where(ell > float("-inf"), (1.0 - eta)[None, :] * la + eta[None, :] * z, ell)


    @triton.jit
    def _steps_fwd(pc_ptr, pp_ptr, PC_STRIDE, sig, ell, t, BT, sid, N_COMMITTED: tl.constexpr,
                   S: tl.constexpr, R_: tl.constexpr, RW_: tl.constexpr, K: tl.constexpr, DAMPED: tl.constexpr):
        """a^K from ℓ (S_PAD, BLOCK_T; -inf on padding), P (loaded per source), σ (R,)."""
        rr = tl.arange(0, R_)
        a = _softmax0(ell)
        if DAMPED:
            eta = _eta(pc_ptr, pp_ptr, PC_STRIDE, sig, ell, t, BT, sid, N_COMMITTED, S, R_, RW_)
            la = _logsoftmax0(ell)
        for _k in tl.static_range(K):
            c = tl.zeros((t.shape[0], R_), dtype=tl.float32)
            for s in tl.static_range(S):
                Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                c += _row(a, sid, s)[:, None] * Ps
            sc = c * sig[None, :]
            z = ell
            for s in tl.static_range(S):
                Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                z = tl.where(sid[:, None] == s, z + tl.sum(Ps * sc, axis=1)[None, :], z)
            if DAMPED:
                z = _damp(ell, z, la, eta)
                la = _logsoftmax0(z)
            a = _softmax0(z)
        return a


    @triton.jit
    def _steps_mix_kernel(committed_ptr, partial_ptr, pc_ptr, pp_ptr, PC_STRIDE, sig_ptr, a_ptr, h_ptr, BT,
                          D: tl.constexpr, N_COMMITTED: tl.constexpr, S: tl.constexpr, S_PAD: tl.constexpr,
                          R_: tl.constexpr, RW_: tl.constexpr, K: tl.constexpr, DAMPED: tl.constexpr,
                          BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
        """F-B: the steps per token, store α (S, BT), then h = Σ α_s x_s."""
        t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
        sid = tl.arange(0, S_PAD)
        rr = tl.arange(0, R_)
        sig = tl.load(sig_ptr + rr).to(tl.float32)
        ell = _ell(pc_ptr, pp_ptr, sid, t, BT, PC_STRIDE, N_COMMITTED, S, R_, RW_)
        a = _steps_fwd(pc_ptr, pp_ptr, PC_STRIDE, sig, ell, t, BT, sid, N_COMMITTED, S, R_, RW_, K, DAMPED)
        tl.store(a_ptr + sid[:, None] * BT + t[None, :], a, mask=sid[:, None] < S)
        dd = tl.arange(0, BLOCK_D)
        for d0 in range(0, D, BLOCK_D):
            h = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            for s in tl.static_range(S):
                src = _src(committed_ptr, partial_ptr, s, N_COMMITTED, BT, D)
                x = tl.load(src + t[:, None].to(tl.int64) * D + d0 + dd[None, :]).to(tl.float32)
                h += _row(a, sid, s)[:, None] * x
            tl.store(h_ptr + t[:, None].to(tl.int64) * D + d0 + dd[None, :], h.to(h_ptr.dtype.element_ty))


    @triton.jit
    def _g_kernel(committed_ptr, partial_ptr, dh_ptr, g_ptr, BT,
                  D: tl.constexpr, N_COMMITTED: tl.constexpr, S: tl.constexpr, S_PAD: tl.constexpr,
                  BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
        """B-1: g_s = dh · x_s per token."""
        t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
        sid = tl.arange(0, S_PAD)
        dd = tl.arange(0, BLOCK_D)
        g = tl.zeros((S_PAD, BLOCK_T), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            dh = tl.load(dh_ptr + t[:, None].to(tl.int64) * D + d0 + dd[None, :]).to(tl.float32)
            for s in tl.static_range(S):
                src = _src(committed_ptr, partial_ptr, s, N_COMMITTED, BT, D)
                x = tl.load(src + t[:, None].to(tl.int64) * D + d0 + dd[None, :]).to(tl.float32)
                g = tl.where(sid[:, None] == s, g + tl.sum(dh * x, axis=1)[None, :], g)
        tl.store(g_ptr + sid[:, None] * BT + t[None, :], g, mask=sid[:, None] < S)


    @triton.jit
    def _steps_bwd_kernel(pc_ptr, pp_ptr, PC_STRIDE, rho_ptr, sig_ptr, g_ptr, dl_ptr, dp_ptr, coef_ptr, dsig_part_ptr,
                          BT, D: tl.constexpr, N_COMMITTED: tl.constexpr, S: tl.constexpr, S_PAD: tl.constexpr,
                          R_: tl.constexpr, RW_: tl.constexpr, K: tl.constexpr, DAMPED: tl.constexpr,
                          BLOCK_T: tl.constexpr):
        """B-S: backward of the K steps per token (forward recomputed in registers). Writes dℓ (S, BT), dP (S, BT, R),
        coef_s = dρ_s ρ_s³ / D (S, BT), and this program's dσ partial (R,).

        Under DAMPED step k is a^(k+1) = softmax(u_k), u_k = (1 - η) log a^k + η z_k on the active sources, with
        z_k = ℓ + P (σ ⊙ c^k) and η = 1 / max(L, 1) (energy_route._damped_eta). Its backward sends (1 - η) du_k to
        log a^k, which log a^k = u_(k-1) - logsumexp(u_(k-1)) feeds back into the previous step, and η du_k to z_k.
        η depends on P and σ, and its gradient dη = Σ_k Σ_s du_k,s (z_k,s - log a^k_s) reaches them through
        L = 1/4 Σ_j relu(−σ_j) span_j², span_j = max_s P_sj − min_s P_sj, with dL = −η² dη where L ≥ 1 (0 below):
        dσ_j += −1/4 dL span_j² where σ_j ≤ 0, and dspan_j = 1/2 dL relu(−σ_j) span_j goes to P_sj with +1 at the
        column's max and −1 at its min, split evenly over ties: autograd's subgradient of the torch op."""
        pid = tl.program_id(0)
        t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        sid = tl.arange(0, S_PAD)
        rr = tl.arange(0, R_)
        smask = sid[:, None] < S
        sig = tl.load(sig_ptr + rr).to(tl.float32)
        ell = _ell(pc_ptr, pp_ptr, sid, t, BT, PC_STRIDE, N_COMMITTED, S, R_, RW_)
        # forward recompute, keeping a^0..a^K (K <= 3 supported by the static unroll)
        a0 = _softmax0(ell)
        a_list_0 = a0
        a_prev = a0
        a1 = a0
        a2 = a0
        a3 = a0
        if DAMPED:
            eta = _eta(pc_ptr, pp_ptr, PC_STRIDE, sig, ell, t, BT, sid, N_COMMITTED, S, R_, RW_)
            la_prev = _logsoftmax0(ell)
            la0 = la_prev                        # log a^0..log a^2, the steps' log a inputs (dη needs them)
            la1 = la_prev
            la2 = la_prev
        for k in tl.static_range(K):
            c = tl.zeros((BLOCK_T, R_), dtype=tl.float32)
            for s in tl.static_range(S):
                Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                c += _row(a_prev, sid, s)[:, None] * Ps
            sc = c * sig[None, :]
            z = ell
            for s in tl.static_range(S):
                Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                z = tl.where(sid[:, None] == s, z + tl.sum(Ps * sc, axis=1)[None, :], z)
            if DAMPED:
                z = _damp(ell, z, la_prev, eta)
                la_prev = _logsoftmax0(z)
                if k == 0:
                    la1 = la_prev
                elif k == 1:
                    la2 = la_prev
            a_new = _softmax0(z)
            if k == 0:
                a1 = a_new
            elif k == 1:
                a2 = a_new
            else:
                a3 = a_new
            a_prev = a_new
        # zero dP (it accumulates per step)
        for s in tl.static_range(S):
            tl.store(dp_ptr + (s * BT + t[:, None].to(tl.int64)) * R_ + rr[None, :], tl.zeros((BLOCK_T, R_), tl.float32))
        g = tl.load(g_ptr + sid[:, None] * BT + t[None, :], mask=smask, other=0.0)
        da = g
        dl = tl.zeros((S_PAD, BLOCK_T), dtype=tl.float32)
        dsig = tl.zeros((R_,), dtype=tl.float32)
        dla = tl.zeros((S_PAD, BLOCK_T), dtype=tl.float32)   # DAMPED: the gradient on log a of the step's output a
        deta = tl.zeros((BLOCK_T,), dtype=tl.float32)        # DAMPED: the gradient on η
        for kk in tl.static_range(K):
            k = K - 1 - kk                       # step k maps a^k -> a^(k+1)
            if k == 0:
                a_in = a_list_0
                a_out = a1
            elif k == 1:
                a_in = a1
                a_out = a2
            else:
                a_in = a2
                a_out = a3
            dz = a_out * (da - tl.sum(a_out * da, axis=0)[None, :])
            if DAMPED:
                dz += dla - a_out * tl.sum(dla, axis=0)[None, :]
            dz = tl.where(smask, dz, 0.0)
            if DAMPED:
                du = dz                          # the gradient on the step's softmax argument u_k
                dla = (1.0 - eta)[None, :] * dz
                dz = eta[None, :] * dz
            dl += dz
            c = tl.zeros((BLOCK_T, R_), dtype=tl.float32)
            for s in tl.static_range(S):
                Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                c += _row(a_in, sid, s)[:, None] * Ps
            sc = c * sig[None, :]
            if DAMPED:
                if k == 0:
                    la_in = la0
                elif k == 1:
                    la_in = la1
                else:
                    la_in = la2
                zk = ell                         # z_k = ℓ + P (σ ⊙ c^k)
                for s in tl.static_range(S):
                    Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                    zk = tl.where(sid[:, None] == s, zk + tl.sum(Ps * sc, axis=1)[None, :], zk)
                deta += tl.sum(tl.where(ell > float("-inf"), du * (zk - la_in), 0.0), axis=0)
            dc = tl.zeros((BLOCK_T, R_), dtype=tl.float32)
            for s in tl.static_range(S):
                Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                dz_s = _row(dz, sid, s)
                dc += dz_s[:, None] * Ps * sig[None, :]
                dsig += tl.sum(dz_s[:, None] * Ps * c, axis=0)
                dp_addr = dp_ptr + (s * BT + t[:, None].to(tl.int64)) * R_ + rr[None, :]
                tl.store(dp_addr, tl.load(dp_addr) + dz_s[:, None] * sc)
            da_new = tl.zeros((S_PAD, BLOCK_T), dtype=tl.float32)
            for s in tl.static_range(S):
                Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                da_new = tl.where(sid[:, None] == s, tl.sum(Ps * dc, axis=1)[None, :], da_new)
                dp_addr = dp_ptr + (s * BT + t[:, None].to(tl.int64)) * R_ + rr[None, :]
                tl.store(dp_addr, tl.load(dp_addr) + _row(a_in, sid, s)[:, None] * dc)
            da = da_new
        dz0 = a_list_0 * (da - tl.sum(a_list_0 * da, axis=0)[None, :])
        if DAMPED:
            dz0 += dla - a_list_0 * tl.sum(dla, axis=0)[None, :]
            # η = 1 / max(L, 1): dL = −η² dη where L ≥ 1, and L's gradient to σ and (through the span) to P
            pmax, pmin, span = _span(pc_ptr, pp_ptr, PC_STRIDE, ell, t, BT, sid, N_COMMITTED, S, R_, RW_)
            dL = tl.where(_lip(sig, span) >= 1.0, -deta * eta * eta, 0.0)
            dsig += tl.sum(tl.where((sig <= 0.0)[None, :], -0.25 * dL[:, None] * span * span, 0.0), axis=0)
            dspan = tl.where(pmax >= pmin, 0.5 * dL[:, None] * tl.maximum(-sig, 0.0)[None, :] * span, 0.0)
            n_max = tl.zeros((BLOCK_T, R_), dtype=tl.float32)
            n_min = tl.zeros((BLOCK_T, R_), dtype=tl.float32)
            for s in tl.static_range(S):
                Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                act = (_row(ell, sid, s) > float("-inf"))[:, None]
                n_max += tl.where(act & (Ps == pmax), 1.0, 0.0)
                n_min += tl.where(act & (Ps == pmin), 1.0, 0.0)
            for s in tl.static_range(S):
                Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
                act = (_row(ell, sid, s) > float("-inf"))[:, None]
                share = (tl.where(act & (Ps == pmax), 1.0, 0.0) / tl.maximum(n_max, 1.0)
                         - tl.where(act & (Ps == pmin), 1.0, 0.0) / tl.maximum(n_min, 1.0))
                dp_addr = dp_ptr + (s * BT + t[:, None].to(tl.int64)) * R_ + rr[None, :]
                tl.store(dp_addr, tl.load(dp_addr) + dspan * share)
        dl += tl.where(smask, dz0, 0.0)
        tl.store(dl_ptr + sid[:, None] * BT + t[None, :], dl, mask=smask)
        rho = tl.load(rho_ptr + sid[:, None] * BT + t[None, :], mask=smask, other=1.0)
        coef = tl.zeros((S_PAD, BLOCK_T), dtype=tl.float32)
        for s in tl.static_range(S):
            Ps = tl.load(_pl(pc_ptr, pp_ptr, s, t, BT, PC_STRIDE, N_COMMITTED, RW_) + rr[None, :])
            dPs = tl.load(dp_ptr + (s * BT + t[:, None].to(tl.int64)) * R_ + rr[None, :])
            rho_s = _row(rho, sid, s)
            ell_s = _row(tl.where(smask, ell, 0.0), sid, s)
            drho = (_row(dl, sid, s) * ell_s + tl.sum(dPs * Ps, axis=1)) / rho_s
            coef = tl.where(sid[:, None] == s, (drho * rho_s * rho_s * rho_s / D)[None, :], coef)
        tl.store(coef_ptr + sid[:, None] * BT + t[None, :], coef, mask=smask)
        tl.store(dsig_part_ptr + pid * R_ + rr, dsig)


    @triton.jit
    def _dx_one(x_base, dx_base, s, dh, t, d, rr, W, q, a_ptr, dl_ptr, dp_ptr, coef_ptr, rho_ptr, dw, dq, BT,
                D: tl.constexpr, R_: tl.constexpr):
        """One source's dx tile and its contribution to the dW / dq partials (runtime s: one set of dot buffers)."""
        x = tl.load(x_base + t[:, None].to(tl.int64) * D + d[None, :])
        xf = x.to(tl.float32)
        so = (BT * s).to(tl.int64)          # BT is a runtime int; s may be specialised to a constexpr (n == 1)
        a_s = tl.load(a_ptr + so + t)
        dl_s = tl.load(dl_ptr + so + t)
        co_s = tl.load(coef_ptr + so + t)
        rho_s = tl.load(rho_ptr + so + t)
        dP = tl.load(dp_ptr + (so + t[:, None].to(tl.int64)) * R_ + rr[None, :])                     # (BLOCK_T, R) fp32
        wdp = tl.dot(dP.to(tl.bfloat16), tl.trans(W))                                                 # (BLOCK_T, BLOCK_D)
        dx = a_s[:, None] * dh + rho_s[:, None] * (dl_s[:, None] * q[None, :] + wdp) - co_s[:, None] * xf
        tl.store(dx_base + t[:, None].to(tl.int64) * D + d[None, :], dx.to(dx_base.dtype.element_ty))
        dw = tl.dot(tl.trans(x), (dP * rho_s[:, None]).to(tl.bfloat16), dw)
        # dq's partial through the tensor cores: column 0 of the 16-wide right-hand side is ρ dℓ, the rest zero (an
        # axis-0 reduction per source and tile costs more than the whole dot)
        c16 = tl.arange(0, 16)
        v = tl.where(c16[None, :] == 0, (rho_s * dl_s)[:, None], 0.0).to(tl.bfloat16)
        dq = tl.dot(tl.trans(x), v, dq)
        return dw, dq


    @triton.jit
    def _dx_kernel(committed_ptr, partial_ptr, dh_ptr, a_ptr, dl_ptr, dp_ptr, coef_ptr, rho_ptr, w_ptr, q_ptr,
                   dcommitted_ptr, dpartial_ptr, dw_part_ptr, dq_part_ptr, BT, T_CHUNK, N_COMMITTED,
                   D: tl.constexpr, R_: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
        """B-2: program (token chunk, D chunk): dx_s = α_s dh + ρ_s (dℓ_s q + W dP_s) − coef_s x_s for every source,
        and this chunk's partials of dW = Σ ρ x ⊗ dP (BLOCK_D, R) and dq = Σ ρ dℓ x (BLOCK_D; accumulated as column 0
        of a (BLOCK_D, 16) dot)."""
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        rr = tl.arange(0, R_)
        W = tl.load(w_ptr + d[:, None] * R_ + rr[None, :])                       # (BLOCK_D, R) bf16
        q = tl.load(q_ptr + d).to(tl.float32)
        dw = tl.zeros((BLOCK_D, R_), dtype=tl.float32)
        dq = tl.zeros((BLOCK_D, 16), dtype=tl.float32)
        for t0 in range(pid_c * T_CHUNK, pid_c * T_CHUNK + T_CHUNK, BLOCK_T):
            t = t0 + tl.arange(0, BLOCK_T)
            dh = tl.load(dh_ptr + t[:, None].to(tl.int64) * D + d[None, :]).to(tl.float32)
            for s in range(N_COMMITTED):
                off = (BT * s).to(tl.int64) * D
                dw, dq = _dx_one(committed_ptr + off, dcommitted_ptr + off, s, dh, t, d, rr, W, q, a_ptr, dl_ptr, dp_ptr,
                                 coef_ptr, rho_ptr, dw, dq, BT, D, R_)
            dw, dq = _dx_one(partial_ptr, dpartial_ptr, N_COMMITTED, dh, t, d, rr, W, q, a_ptr, dl_ptr, dp_ptr, coef_ptr,
                             rho_ptr, dw, dq, BT, D, R_)
        tl.store(dw_part_ptr + (pid_c * D + d[:, None]) * R_ + rr[None, :], dw)
        c16 = tl.arange(0, 16)
        tl.store(dq_part_ptr + pid_c * D + d, tl.sum(tl.where(c16[None, :] == 0, dq, 0.0), axis=1))



# _dx_kernel launch: token chunks, tile sizes, warps, pipeline stages (best or tied at C n=5 / n=8 and 1B n=7 in the sweep).
DX_CFG = {"n_chunks": 128, "BLOCK_T": 32, "BLOCK_D": 128, "num_warps": 4, "num_stages": 3}
MAX_STEPS = 3


@functools.lru_cache(maxsize=256)
def _dx_chunk(BT: int, block_t: int, n_chunks: int) -> int:
    """_dx_kernel's token chunk: the multiple of ``block_t`` dividing ``BT`` nearest (in ratio) to BT / n_chunks. The
    kernel walks a chunk in unmasked ``block_t`` steps, so it must divide BT; nearest rather than next-larger keeps
    ~n_chunks programs when BT has a large prime factor (BT % 64 == 0 under fused_supported, so ``block_t`` = 32
    always qualifies)."""
    target = max(block_t, BT / n_chunks)
    fits = [c for c in range(block_t, BT + 1, block_t) if BT % c == 0]
    return min(fits, key=lambda c: (abs(math.log(c / target)), c))


def _rw(r: int) -> int:
    return triton.next_power_of_2(r + 1)


def fused_supported(committed: torch.Tensor, partial: torch.Tensor, U: torch.Tensor, steps: int) -> bool:
    """True when the fused kernels can run this call: CUDA bf16 sources, committed (n, *partial.shape), BT % 64 == 0,
    D % 128 == 0, a power-of-two rank >= 16, at most MAX_STEPS steps."""
    if not AVAILABLE or not partial.is_cuda:
        return False
    if partial.dtype != torch.bfloat16 or committed.dtype != torch.bfloat16:
        return False
    if committed.dim() != partial.dim() + 1 or tuple(committed.shape[1:]) != tuple(partial.shape):
        return False
    D = partial.shape[-1]
    BT = partial.numel() // D
    r = U.shape[1]
    return BT % 64 == 0 and D % 128 == 0 and r >= 16 and (r & (r - 1)) == 0 and 0 <= steps <= MAX_STEPS


@torch.library.custom_op("kotodama::energy_split_fwd", mutates_args=())
def energy_split_fwd(committed: torch.Tensor, partial: torch.Tensor, qw: torch.Tensor, nw: torch.Tensor,
                     U: torch.Tensor, sigma: torch.Tensor, eps: float, steps: int, damped: bool
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(h, ρ (S, BT), [P | ℓ] (S, BT, RW), α (S, BT)) for one energy-routed site."""
    n = committed.shape[0]
    D = partial.shape[-1]
    BT = partial.numel() // D
    R = U.shape[1]
    RW = _rw(R)
    S = n + 1
    S_PAD = max(2, triton.next_power_of_2(S))
    dev = partial.device
    committed = committed.reshape(n, BT, D).contiguous()
    part = partial.reshape(BT, D).contiguous()
    wq = torch.zeros(D, RW, device=dev, dtype=part.dtype)
    wq[:, :R] = (nw.float().unsqueeze(-1) * U.float()).to(part.dtype)
    wq[:, R] = qw.to(part.dtype)
    rho = torch.empty(S, BT, device=dev, dtype=torch.float32)
    pl = torch.empty(S, BT, RW, device=dev, dtype=torch.float32)
    if n:
        _terms_kernel[(BT // 64, n)](committed, wq, rho, pl, 0, BT, eps, D=D, R_=R, RW_=RW, BLOCK_T=64, BLOCK_D=128)
    _terms_kernel[(BT // 64, 1)](part, wq, rho, pl, n, BT, eps, D=D, R_=R, RW_=RW, BLOCK_T=64, BLOCK_D=128)
    a = torch.empty(S, BT, device=dev, dtype=torch.float32)
    h = torch.empty(BT, D, device=dev, dtype=part.dtype)
    _steps_mix_kernel[(BT // 16,)](committed, part, pl, pl[n], RW, sigma, a, h, BT, D=D, N_COMMITTED=n, S=S,
                                   S_PAD=S_PAD, R_=R, RW_=RW, K=steps, DAMPED=damped, BLOCK_T=16, BLOCK_D=128)
    return h.reshape(partial.shape), rho, pl, a


@energy_split_fwd.register_fake
def _(committed, partial, qw, nw, U, sigma, eps, steps, damped):
    S = committed.shape[0] + 1
    BT = partial.numel() // partial.shape[-1]
    RW = 1 << (U.shape[1]).bit_length()
    f32 = dict(device=partial.device, dtype=torch.float32)
    return (partial.new_empty(partial.shape), torch.empty(S, BT, **f32), torch.empty(S, BT, RW, **f32),
            torch.empty(S, BT, **f32))


@torch.library.custom_op("kotodama::energy_split_bwd", mutates_args=())
def energy_split_bwd(dh: torch.Tensor, committed: torch.Tensor, partial: torch.Tensor, qw: torch.Tensor,
                     nw: torch.Tensor, U: torch.Tensor, sigma: torch.Tensor, rho: torch.Tensor, pl: torch.Tensor,
                     a: torch.Tensor, steps: int, damped: bool
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of energy_split_fwd's h for committed, partial, qw, nw, U and sigma."""
    n = committed.shape[0]
    D = partial.shape[-1]
    BT = partial.numel() // D
    R = U.shape[1]
    RW = _rw(R)
    S = n + 1
    S_PAD = max(2, triton.next_power_of_2(S))
    dev = dh.device
    committed_c = committed.reshape(n, BT, D).contiguous()
    part = partial.reshape(BT, D).contiguous()
    dh = dh.reshape(BT, D).contiguous()
    g = torch.empty(S, BT, device=dev, dtype=torch.float32)
    _g_kernel[(BT // 16,)](committed_c, part, dh, g, BT, D=D, N_COMMITTED=n, S=S, S_PAD=S_PAD, BLOCK_T=16,
                           BLOCK_D=128)
    dl = torch.empty(S, BT, device=dev, dtype=torch.float32)
    dp = torch.empty(S, BT, R, device=dev, dtype=torch.float32)
    coef = torch.empty(S, BT, device=dev, dtype=torch.float32)
    dsig_part = torch.empty(BT // 16, R, device=dev, dtype=torch.float32)
    _steps_bwd_kernel[(BT // 16,)](pl, pl[n], RW, rho, sigma, g, dl, dp, coef, dsig_part, BT, D=D, N_COMMITTED=n, S=S,
                                   S_PAD=S_PAD, R_=R, RW_=RW, K=steps, DAMPED=damped, BLOCK_T=16)
    W = (nw.float().unsqueeze(-1) * U.float())
    cfg = DX_CFG
    bt_dx, bd_dx = cfg["BLOCK_T"], cfg["BLOCK_D"]
    while D % bd_dx:
        bd_dx //= 2
    t_chunk = _dx_chunk(BT, bt_dx, cfg["n_chunks"])
    n_chunks = BT // t_chunk
    dcommitted = torch.empty_like(committed_c)
    dpartial = torch.empty_like(part)
    dw_part = torch.empty(n_chunks, D, R, device=dev, dtype=torch.float32)
    dq_part = torch.empty(n_chunks, D, device=dev, dtype=torch.float32)
    _dx_kernel[(n_chunks, D // bd_dx)](committed_c, part, dh, a, dl, dp, coef, rho, W.to(part.dtype), qw,
                                       dcommitted, dpartial, dw_part, dq_part, BT, t_chunk, n,
                                       D=D, R_=R, BLOCK_T=bt_dx, BLOCK_D=bd_dx,
                                       num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    dW = dw_part.sum(0)
    return (dcommitted.reshape(committed.shape), dpartial.reshape(partial.shape), dq_part.sum(0).to(qw.dtype),
            (dW * U.float()).sum(-1).to(nw.dtype), (nw.float().unsqueeze(-1) * dW).to(U.dtype),
            dsig_part.sum(0).to(sigma.dtype))


@energy_split_bwd.register_fake
def _(dh, committed, partial, qw, nw, U, sigma, rho, pl, a, steps, damped):
    return (committed.new_empty(committed.shape), partial.new_empty(partial.shape), qw.new_empty(qw.shape),
            nw.new_empty(nw.shape), U.new_empty(U.shape), sigma.new_empty(sigma.shape))


def _setup_context(ctx: Any, inputs: tuple, output: tuple) -> None:
    committed, partial, qw, nw, U, sigma, _eps, steps, damped = inputs
    _h, rho, pl, a = output
    ctx.save_for_backward(committed, partial, qw, nw, U, sigma, rho, pl, a)
    ctx.steps = steps
    ctx.damped = damped


def _backward(ctx: Any, dh: torch.Tensor, _drho: Any, _dpl: Any, _da: Any) -> tuple:
    committed, partial, qw, nw, U, sigma, rho, pl, a = ctx.saved_tensors
    grads = energy_split_bwd(dh, committed, partial, qw, nw, U, sigma, rho, pl, a, ctx.steps, ctx.damped)
    return (*grads, None, None, None)


energy_split_fwd.register_autograd(_backward, setup_context=_setup_context)


def route_energy_split_fused(committed: torch.Tensor, partial: torch.Tensor, qw: torch.Tensor,
                             norm_weight: torch.Tensor, eps: float, U: torch.Tensor, sigma: torch.Tensor,
                             steps: int, damped: bool = False) -> torch.Tensor:
    """kotodama.model.energy_route.route_energy_split on the fused kernels when ``fused_supported``; otherwise the
    PyTorch path (same op)."""
    if not fused_supported(committed, partial, U, steps):
        from kotodama.model.energy_route import route_energy_split

        return route_energy_split(committed, partial, qw, norm_weight, eps, U, sigma, steps, damped)
    return energy_split_fwd(committed, partial, qw, norm_weight, U, sigma, float(eps), int(steps), bool(damped))[0]


# ── Per-block batching ────────────────────────────────────────────────────────────────────────────────────────────
# Within an AttnRes block the committed sources are fixed and every site's query is a parameter, so each site's
# [P | ℓ] against the committed sources (ρ x [nw ⊙ U | qw]) is one GEMM per block over all of the block's sites:
# ``energy_block_terms``. A site then runs ``route_energy_cached``: F-A on the partial alone, the steps and the mixture
# reading the committed rows from its cache slice. In backward a site sends its committed [P | ℓ] gradients to the
# block op, and adds the mixture's α dh into the block's committed-gradient accumulator in place (fused with B-1);
# the block op's backward, which runs after every site's, applies ρ's and the projection's backward once (two GEMMs)
# and adds the accumulator: one committed gradient per block, no per-site full-size gradients to sum.

if AVAILABLE:

    @triton.jit
    def _g_acc_kernel(committed_ptr, partial_ptr, dh_ptr, a_ptr, gpart_ptr, acc_ptr, BT,
                      D: tl.constexpr, N_COMMITTED: tl.constexpr, S: tl.constexpr, BLOCK_T: tl.constexpr,
                      BLOCK_D: tl.constexpr, RESET: tl.constexpr):
        """B-1 and the committed sources' mixture backward, per (token tile, D tile): this D tile's partial of
        g_s = dh · x_s for every source (gpart (D / BLOCK_D, S, BT)), and acc_s += α_s dh (in place) for the committed
        ones."""
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        off = t[:, None].to(tl.int64) * D + d[None, :]
        dh = tl.load(dh_ptr + off).to(tl.float32)
        for s in tl.static_range(S):
            src = _src(committed_ptr, partial_ptr, s, N_COMMITTED, BT, D)
            x = tl.load(src + off).to(tl.float32)
            tl.store(gpart_ptr + (pid_d * S + s) * BT + t, tl.sum(dh * x, axis=1))
            if s < N_COMMITTED:
                a_s = tl.load(a_ptr + s * BT + t)
                ap = acc_ptr + s * BT * D + off
                value = a_s[:, None] * dh
                if not RESET:
                    value = tl.load(ap).to(tl.float32) + value
                tl.store(ap, value.to(acc_ptr.dtype.element_ty))


def _cache_stride(plc: torch.Tensor) -> tuple[torch.Tensor, int]:
    """(plc, its row stride) with rows addressable as base + (s * BT + t) * stride (copies only if not)."""
    if plc.stride(-1) != 1 or plc.stride(0) != plc.shape[1] * plc.stride(1):
        plc = plc.contiguous()
    return plc, plc.stride(1)


@torch.library.custom_op("kotodama::energy_cached_fwd", mutates_args=())
def energy_cached_fwd(committed: torch.Tensor, partial: torch.Tensor, plc: torch.Tensor, dacc: torch.Tensor,
                      qw: torch.Tensor, nw: torch.Tensor, U: torch.Tensor, sigma: torch.Tensor, eps: float, steps: int,
                      damped: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(h, the partial's ρ (1, BT) and [P | ℓ] (1, BT, RW), α (S, BT)) for one site whose committed [P | ℓ]
    (n, BT, R + 1) is ``plc`` and whose block's committed-gradient accumulator is ``dacc`` (both from
    energy_block_terms; dacc is only written, in backward)."""
    n = committed.shape[0]
    D = partial.shape[-1]
    BT = partial.numel() // D
    R = U.shape[1]
    RW = _rw(R)
    S = n + 1
    S_PAD = max(2, triton.next_power_of_2(S))
    dev = partial.device
    committed = committed.reshape(n, BT, D).contiguous()
    part = partial.reshape(BT, D).contiguous()
    plc, pc_stride = _cache_stride(plc)
    wq = torch.zeros(D, RW, device=dev, dtype=part.dtype)
    wq[:, :R] = (nw.float().unsqueeze(-1) * U.float()).to(part.dtype)
    wq[:, R] = qw.to(part.dtype)
    rho_p = torch.empty(1, BT, device=dev, dtype=torch.float32)
    pl_p = torch.empty(1, BT, RW, device=dev, dtype=torch.float32)
    _terms_kernel[(BT // 64, 1)](part, wq, rho_p, pl_p, 0, BT, eps, D=D, R_=R, RW_=RW, BLOCK_T=64, BLOCK_D=128)
    a = torch.empty(S, BT, device=dev, dtype=torch.float32)
    h = torch.empty(BT, D, device=dev, dtype=part.dtype)
    _steps_mix_kernel[(BT // 16,)](committed, part, plc, pl_p, pc_stride, sigma, a, h, BT, D=D, N_COMMITTED=n, S=S,
                                   S_PAD=S_PAD, R_=R, RW_=RW, K=steps, DAMPED=damped, BLOCK_T=16, BLOCK_D=128)
    return h.reshape(partial.shape), rho_p, pl_p, a


@energy_cached_fwd.register_fake
def _(committed, partial, plc, dacc, qw, nw, U, sigma, eps, steps, damped):
    S = committed.shape[0] + 1
    BT = partial.numel() // partial.shape[-1]
    RW = 1 << (U.shape[1]).bit_length()
    f32 = dict(device=partial.device, dtype=torch.float32)
    return (partial.new_empty(partial.shape), torch.empty(1, BT, **f32), torch.empty(1, BT, RW, **f32),
            torch.empty(S, BT, **f32))


def _mixture_task() -> int:
    """One identity per autograd traversal, shared by the sites and their block."""
    current = getattr(torch._C, "_current_graph_task_id", None)
    task = current() if callable(current) else None
    if type(task) is not int or task < 0:
        raise RuntimeError("Batched energy routing needs an integer autograd graph task ID during backward")
    return task


def _restart_accumulator(dacc: torch.Tensor) -> bool:
    """Return true on the first write of a second or later backward through the same block.

    A partial autograd.grad can execute a site's backward but prune the block's backward. Clearing after
    the block would miss that case. Sites share storage even when their saved tensor views differ.
    """
    storage = dacc.untyped_storage()
    task = _mixture_task()
    prior = getattr(storage, "_kotodama_mixture_task", None)
    storage._kotodama_mixture_task = task
    return prior is not None and prior != task


# energy_cached_bwd writes into ``dacc`` but does not declare it mutated: a declared mutation bumps dacc's version
# counter, and every later site of the block saved dacc for its own backward (autograd's saved-tensor check would
# refuse it). Nothing reads dacc inside a graph; its one reader is the block op's backward, which autograd runs after
# every site's backward, and a graph input's storage is never reused, so the undeclared write is safe.
@torch.library.custom_op("kotodama::energy_cached_bwd", mutates_args=())
def energy_cached_bwd(dh: torch.Tensor, committed: torch.Tensor, partial: torch.Tensor, plc: torch.Tensor,
                      dacc: torch.Tensor, qw: torch.Tensor, nw: torch.Tensor, U: torch.Tensor, sigma: torch.Tensor,
                      rho_p: torch.Tensor, pl_p: torch.Tensor, a: torch.Tensor, steps: int, damped: bool
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of energy_cached_fwd's h for partial, plc, qw, nw, U and sigma (qw / nw / U through the partial's
    terms only: the committed terms' share is the block op's); the committed sources' mixture gradient α dh is added
    into ``dacc``."""
    n = committed.shape[0]
    D = partial.shape[-1]
    BT = partial.numel() // D
    R = U.shape[1]
    RW = _rw(R)
    S = n + 1
    S_PAD = max(2, triton.next_power_of_2(S))
    dev = dh.device
    committed_c = committed.reshape(n, BT, D).contiguous()
    part = partial.reshape(BT, D).contiguous()
    dh = dh.reshape(BT, D).contiguous()
    plc, pc_stride = _cache_stride(plc)
    if not dacc.is_contiguous():
        raise ValueError("energy_cached_bwd: the committed-gradient accumulator must be contiguous")
    gpart = torch.empty(D // 128, S, BT, device=dev, dtype=torch.float32)
    _g_acc_kernel[(BT // 32, D // 128)](committed_c, part, dh, a, gpart, dacc, BT, D=D, N_COMMITTED=n, S=S,
                                        BLOCK_T=32, BLOCK_D=128, RESET=_restart_accumulator(dacc))
    g = gpart.sum(0)
    # B-S's ρ coefficient is used for the partial only; committed rows get ρ = 1 (their coefficient is unused)
    rho = torch.ones(S, BT, device=dev, dtype=torch.float32)
    rho[n] = rho_p[0]
    dl = torch.empty(S, BT, device=dev, dtype=torch.float32)
    dp = torch.empty(S, BT, R, device=dev, dtype=torch.float32)
    coef = torch.empty(S, BT, device=dev, dtype=torch.float32)
    dsig_part = torch.empty(BT // 16, R, device=dev, dtype=torch.float32)
    _steps_bwd_kernel[(BT // 16,)](plc, pl_p, pc_stride, rho, sigma, g, dl, dp, coef, dsig_part, BT, D=D,
                                   N_COMMITTED=n, S=S, S_PAD=S_PAD, R_=R, RW_=RW, K=steps, DAMPED=damped, BLOCK_T=16)
    W = (nw.float().unsqueeze(-1) * U.float())
    cfg = DX_CFG
    bt_dx, bd_dx = cfg["BLOCK_T"], cfg["BLOCK_D"]
    while D % bd_dx:
        bd_dx //= 2
    t_chunk = _dx_chunk(BT, bt_dx, cfg["n_chunks"])
    n_chunks = BT // t_chunk
    dpartial = torch.empty_like(part)
    dw_part = torch.empty(n_chunks, D, R, device=dev, dtype=torch.float32)
    dq_part = torch.empty(n_chunks, D, device=dev, dtype=torch.float32)
    _dx_kernel[(n_chunks, D // bd_dx)](committed_c, part, dh, a[n:], dl[n:], dp[n:], coef[n:], rho[n:],
                                       W.to(part.dtype), qw, dpartial, dpartial, dw_part, dq_part, BT, t_chunk, 0,
                                       D=D, R_=R, BLOCK_T=bt_dx, BLOCK_D=bd_dx,
                                       num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    dplc = torch.cat([dp[:n], dl[:n, :, None]], dim=-1)
    dW = dw_part.sum(0)
    return (dpartial.reshape(partial.shape), dplc, dq_part.sum(0).to(qw.dtype),
            (dW * U.float()).sum(-1).to(nw.dtype), (nw.float().unsqueeze(-1) * dW).to(U.dtype),
            dsig_part.sum(0).to(sigma.dtype))


@energy_cached_bwd.register_fake
def _(dh, committed, partial, plc, dacc, qw, nw, U, sigma, rho_p, pl_p, a, steps, damped):
    n = committed.shape[0]
    BT = partial.numel() // partial.shape[-1]
    return (partial.new_empty(partial.shape),
            torch.empty(n, BT, U.shape[1] + 1, device=partial.device, dtype=torch.float32), qw.new_empty(qw.shape),
            nw.new_empty(nw.shape), U.new_empty(U.shape), sigma.new_empty(sigma.shape))


def _cached_setup_context(ctx: Any, inputs: tuple, output: tuple) -> None:
    committed, partial, plc, dacc, qw, nw, U, sigma, _eps, steps, damped = inputs
    _h, rho_p, pl_p, a = output
    ctx.save_for_backward(committed, partial, plc, dacc, qw, nw, U, sigma, rho_p, pl_p, a)
    ctx.steps = steps
    ctx.damped = damped


def _cached_backward(ctx: Any, dh: torch.Tensor, _drho: Any, _dpl: Any, _da: Any) -> tuple:
    committed, partial, plc, dacc, qw, nw, U, sigma, rho_p, pl_p, a = ctx.saved_tensors
    dpartial, dplc, dqw, dnw, dU, dsigma = energy_cached_bwd(dh, committed, partial, plc, dacc, qw, nw, U, sigma,
                                                             rho_p, pl_p, a, ctx.steps, ctx.damped)
    # committed: its gradient from this site went into dacc, which the block op returns
    return None, dpartial, dplc, None, dqw, dnw, dU, dsigma, None, None, None


energy_cached_fwd.register_autograd(_cached_backward, setup_context=_cached_setup_context)


def _mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b with fp32 output (bf16 tensor-core GEMM with fp32 accumulation on CUDA; fp32 math elsewhere)."""
    if a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


class _EnergyBlockTerms(torch.autograd.Function):
    """The committed sources' [P | ℓ] for every site of a block: Y = ρ x Wcat, Wcat = [nw_j ⊙ U | qw_j] per site j
    (D, Q (R + 1)), one bf16 GEMM with fp32 output. Returns one (n, BT, R + 1) view per site, so each site's gradient
    arrives on its own output and the backward runs once per block, when all of them have; and the block's
    committed-gradient accumulator (zeros, the committed stack's shape and dtype; not differentiable), which the
    sites' backwards add their mixture gradients into and this backward adds to the committed gradient."""

    @staticmethod
    def forward(ctx: Any, committed: torch.Tensor, wcat: torch.Tensor, eps: float, q: int) -> tuple:
        n, D = committed.shape[0], committed.shape[-1]
        BT = committed[0].numel() // D
        r1 = wcat.shape[1] // q
        x = committed.reshape(n * BT, D)
        if not x.is_contiguous():
            x = x.contiguous()
        wb = wcat.to(torch.bfloat16)
        rho = torch.rsqrt(torch.linalg.vector_norm(x, dim=-1, dtype=torch.float32).square_() / D + eps)
        y = _mm_f32(x, wb)
        y.mul_(rho[:, None])
        dacc = torch.zeros(committed.shape, device=committed.device, dtype=committed.dtype)
        ctx.save_for_backward(x, wb, rho, y, dacc)
        ctx.dims = (n, BT, D, q, r1)
        ctx.committed_shape = committed.shape
        ctx.wdtype = wcat.dtype
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(dacc)
        y3 = y.view(n, BT, q * r1)
        return (*(y3[:, :, j * r1:(j + 1) * r1] for j in range(q)), dacc)

    @staticmethod
    def backward(ctx: Any, *grads: Optional[torch.Tensor]) -> tuple:
        x, wb, rho, y, dacc = ctx.saved_tensors
        n, BT, D, q, r1 = ctx.dims
        g = torch.zeros(n, BT, q, r1, device=x.device, dtype=torch.float32)
        for j, gj in enumerate(grads[:q]):
            if gj is not None:
                g[:, :, j] = gj
        g = g.view(n * BT, q * r1)
        # ρ's backward: dρ = Σ_cols g ⊙ y / ρ, dx += -dρ ρ³ x / D
        coef = rho.square() * torch.linalg.vecdot(g, y) / D
        gr = (g * rho[:, None]).to(torch.bfloat16)
        del g
        dwcat = _mm_f32(x.t(), gr)
        dx = torch.empty_like(x)
        # A loss on the block terms alone has no mixture contribution from any routing site.
        active = getattr(dacc.untyped_storage(), "_kotodama_mixture_task", None) == _mixture_task()
        acc = dacc.reshape(n * BT, D)
        for s in range(n):
            sl = slice(s * BT, (s + 1) * BT)
            z = _mm_f32(gr[sl], wb.t())
            z.addcmul_(coef[sl, None], x[sl], value=-1.0)
            if active:
                z += acc[sl]
            dx[sl] = z
        return dx.view(ctx.committed_shape), dwcat.to(ctx.wdtype), None, None


def energy_block_wcat(nws: list[torch.Tensor], qws: list[torch.Tensor], U: torch.Tensor) -> torch.Tensor:
    """[nw_j ⊙ U | qw_j] for the block's sites in order (D, Q (R + 1), fp32)."""
    Uf = U.float()
    return torch.cat([torch.cat([nw.float().unsqueeze(-1) * Uf, qw.float().unsqueeze(-1)], dim=1)
                      for nw, qw in zip(nws, qws)], dim=1)


def energy_block_terms(committed: torch.Tensor, nws: list[torch.Tensor], qws: list[torch.Tensor], U: torch.Tensor,
                       eps: float) -> tuple[list[torch.Tensor], torch.Tensor]:
    """(per site, in the order of ``nws`` / ``qws``: the committed sources' [P | ℓ] (n, BT, R + 1); the block's
    committed-gradient accumulator), for route_energy_cached. Every site routed with them must run its backward before
    the block op's, which autograd guarantees: the block op's backward needs every site's [P | ℓ] gradient."""
    out = _EnergyBlockTerms.apply(committed, energy_block_wcat(nws, qws, U), float(eps), len(qws))
    return list(out[:-1]), out[-1]


def route_energy_cached(committed: torch.Tensor, partial: torch.Tensor, plc: torch.Tensor, dacc: torch.Tensor,
                        qw: torch.Tensor, norm_weight: torch.Tensor, eps: float, U: torch.Tensor, sigma: torch.Tensor,
                        steps: int, damped: bool = False) -> torch.Tensor:
    """route_energy_split_fused with the committed [P | ℓ] precomputed (``plc``) and the committed sources' gradient
    going into the block's accumulator ``dacc`` (both from energy_block_terms over the same ``committed``). Same op;
    needs ``fused_supported``."""
    return energy_cached_fwd(committed, partial, plc, dacc, qw, norm_weight, U, sigma, float(eps), int(steps),
                             bool(damped))[0]
