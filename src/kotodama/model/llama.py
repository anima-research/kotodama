"""
kotodama model definition.

Standard Llama architecture with QK-norm and z-loss.
Designed for clean interpretability tooling compatibility.

Optional Liger kernel fusion (--use_liger):
  - LigerRMSNorm: fused RMSNorm for standard norms (NOT AttnRes norms)
  - LigerSiLUMulFunction: fused SwiGLU inner multiply
  - LigerCrossEntropyLoss: fused CE with z-loss (lse_square_scale)
  - LigerFusedLinearCrossEntropyLoss: fused lm_head + CE + z-loss (training-only)
  - liger_rotary_pos_emb: fused Triton RoPE for SDPA path

Optional attention backends (--attn_impl):
  - "sdpa": PyTorch F.scaled_dot_product_attention (default)
  - "fa2": Flash Attention 2 (flash_attn_func)
  - "fa4": Flash Attention 4 CuTeDSL SM100 kernels (lazy import; custom ops, compile-safe)
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import math
import os
import types
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from kotodama.presets import resolved_boundaries

logger = logging.getLogger(__name__)

# ── Optional Liger kernel imports ────────────────────────────────────────────
# Gracefully degrade if liger-kernel is not installed.
_LIGER_AVAILABLE = False
try:
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction
    from liger_kernel.transformers.cross_entropy import LigerCrossEntropyLoss
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
    from liger_kernel.transformers.rms_norm import LigerRMSNorm
    from liger_kernel.transformers.rope import liger_rotary_pos_emb

    _LIGER_AVAILABLE = True
except ImportError:
    LigerRMSNorm = None  # type: ignore[assignment,misc]
    LigerSiLUMulFunction = None  # type: ignore[assignment,misc]
    LigerCrossEntropyLoss = None  # type: ignore[assignment,misc]
    LigerFusedLinearCrossEntropyLoss = None  # type: ignore[assignment,misc]
    liger_rotary_pos_emb = None  # type: ignore[assignment,misc]

if LigerFusedLinearCrossEntropyLoss is not None:

    class EagerFusedLinearCrossEntropyLoss(LigerFusedLinearCrossEntropyLoss):
        """Liger's fused lm_head + CE + z-loss, kept out of torch.compile's tracing.

        The kernel reads its count of non-ignored targets with ``Tensor.item()``, so dynamo cannot trace it and
        runs it eagerly in any case. Excluding the call outright makes the compiled graph end at the hidden
        states, with no graph-break warning per rank at compile time. Same kernels, same math.
        """

        @torch.compiler.disable
        def forward(self, lin_weight, _input, target, bias=None):  # type: ignore[override]
            return super().forward(lin_weight, _input, target, bias)

else:
    EagerFusedLinearCrossEntropyLoss = None  # type: ignore[assignment,misc]

# ── Optional fused Triton AttnRes kernels ───────────────────────────────────
_TRITON_ATTN_RES_AVAILABLE = False
_BATCH_PHASE1 = bool(os.environ.get("KOTODAMA_BATCH_P1"))  # opt-IN: batched Phase 1 regresses throughput (register spilling)
_P1_MAX_BATCH = 10
# opt-IN: the sublayer routes that share a committed stack hand its gradient along a chain (ops.phase_1
# phase_1_route_chained) instead of each returning a full stack gradient for autograd to sum. Same math; the sum's
# order and rounding differ, so a lineage keeps whichever it started with. train.py --attnres_stack_grad_chain.
# Measured on the 1B tsumugi shape (8xB200, 2 runs per arm, to 2.5B tokens): +3% tok/s; the training loss runs
# +0.01 higher over the first ~300 steps, then a steady +0.002; induction / rider gauges converge by 2.5B tokens.
_STACK_GRAD_CHAIN = os.environ.get("KOTODAMA_ATTNRES_STACK_GRAD_CHAIN", "0") == "1"
_TRITON_ATTN_RES_IMPORT_ERROR: Optional[str] = None
if not os.environ.get("KOTODAMA_NO_TRITON_ATTNRES"):
    try:
        import triton  # noqa: F401
        from .flash_attn_res import phase_1_batched_attention_triton_op  # noqa: F401
        from .flash_attn_res import phase_1_route_chained  # noqa: F401
        from .flash_attn_res import phase_2_online_softmax_merge_triton_op  # noqa: F401
        _TRITON_ATTN_RES_AVAILABLE = True
    except Exception as _triton_exc:  # keep the reason inspectable, not silent
        _TRITON_ATTN_RES_IMPORT_ERROR = repr(_triton_exc)

# ── Optional Flash Attention 2 import ────────────────────────────────────────
_FA2_AVAILABLE = False
_FA2_VARLEN_AVAILABLE = False
try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func

    _FA2_AVAILABLE = True
    _FA2_VARLEN_AVAILABLE = True
except ImportError:
    flash_attn_func = None  # type: ignore[assignment,misc]
    flash_attn_varlen_func = None  # type: ignore[assignment,misc]

# ── Optional FlexAttention (torch-native, Inductor-fused) ────────────────────
# Doc masking via BlockMask instead of FA2 varlen.
# Unlike FA2's opaque custom op, flex lowers through Inductor — the AC-budget
# partitioner can see and schedule around attention. Same math as SDPA up to
# fp reassociation. The BlockMask is built once per step in the train loop
# (outside compile) and threaded down as `block_mask`.
_FLEX_AVAILABLE = False
try:
    from torch.nn.attention.flex_attention import flex_attention

    _FLEX_AVAILABLE = True
except ImportError:
    flex_attention = None  # type: ignore[assignment,misc]

# ── Optional Flash Attention 4 (CuTeDSL SM100) ────────────────────────────
# Lazy import: FA4 patches cute.compile globally on import. Both paths go
# through the kotodama::fa4_* custom ops (fa4_varlen.py), which make the CuTe
# kernels opaque to torch.compile.
_fa4_dense_op = None
_fa4_varlen_op = None


def _init_fa4() -> bool:
    """Load the FA4 custom ops on first use. Heavy import — not done at module level."""
    global _fa4_dense_op, _fa4_varlen_op
    if _fa4_dense_op is not None:
        return True
    try:
        from .fa4_varlen import fa4_dense_op, fa4_varlen_available, fa4_varlen_op
    except ImportError:
        return False
    if not fa4_varlen_available():
        return False
    _fa4_dense_op = fa4_dense_op
    _fa4_varlen_op = fa4_varlen_op
    return True


ATTN_RES_GAIN_MODES = ("learned", "frozen", "folded")
COMPILE_REGION_SCOPES = ("sublayer", "layer")
ENERGY_IMPLS = ("torch", "fused", "fused_block")


class UnitRoutingQuery(nn.Module):
    """Parametrization of an AttnRes routing query as ``temperature * q / |q|``: the direction and the sharpness are
    separate parameters (routing's analogue of QK-norm). The temperature starts at 0, so routing starts uniform, as a
    zero-init query does; the direction gets its gradient once the temperature moves off 0."""

    def __init__(self, gain: float = 1.0) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.zeros(1))  # 1-D: FSDP2 cannot shard a 0-dim parameter
        # Constant multiplier on the temperature. AdamW moves a scalar by ~lr per step but a D-element query's norm by
        # ~lr * sqrt(D); gain sqrt(D) makes the sharpness learn at a plain query's rate.
        self.gain = float(gain)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        norm = q.float().norm().clamp_min(1e-12)
        return (self.gain * self.temperature.float() * q.float() / norm).to(q.dtype)


_SHARED_PARAMETRIZED_CLASSES: dict[tuple[type, tuple[str, ...]], type] = {}


def _parametrized_property(name: str) -> property:
    """torch.nn.utils.parametrize's property for ``name``, read from ``self`` rather than from one module, so any
    instance of a shared class can carry it (parametrize.cached() keys on the instance, as torch's own does)."""

    def get(self: nn.Module) -> torch.Tensor:
        plist = self.parametrizations[name]
        if parametrize._cache_enabled:
            key = (id(self), name)
            tensor = parametrize._cache.get(key)
            if tensor is None:
                tensor = parametrize._cache[key] = plist()
            return tensor
        return plist()

    def set_original(self: nn.Module, value: torch.Tensor) -> None:
        self.parametrizations[name].right_inverse(value)

    return property(get, set_original)


def _shared_parametrized_class(module: nn.Module) -> type:
    """One parametrized class per (original class, parametrized names), in place of the class per module that
    torch.nn.utils.parametrize.register_parametrization builds. Dynamo guards a module's class, so a class per layer
    makes regional compile trace every layer separately (and stop at its recompile limit). The state_dict, the
    ``parametrizations`` modules and type_before_parametrizations are unchanged. remove_parametrizations on one
    module would delete the shared property from every module of its class; the model never removes one."""
    own = type(module)
    base = parametrize.type_before_parametrizations(module)
    names = tuple(module.parametrizations.keys())
    key = (base, names)
    if key not in _SHARED_PARAMETRIZED_CLASSES:
        # torch's __getstate__ (refuses pickling) and __deepcopy__ read nothing module-specific: reuse them
        dct: dict[str, Any] = {k: v for k, v in vars(own).items() if k in ("__getstate__", "__deepcopy__")}
        dct.update({n: _parametrized_property(n) for n in names})
        _SHARED_PARAMETRIZED_CLASSES[key] = type(own.__name__, (base,), dct)
    return _SHARED_PARAMETRIZED_CLASSES[key]
LIGER_RMSNORM_TUNED_SCOPES = ("all", "qk")


@dataclass
class KotodamaModelConfig:
    """Model configuration; named shapes live in kotodama.presets."""

    hidden_size: int = 3072
    num_layers: int = 28
    num_attention_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 8192
    vocab_size: int = 49152
    max_position_embeddings: int = 4096
    rope_theta: float = 500000.0
    norm_eps: float = 1e-5
    qk_norm: bool = True
    tie_word_embeddings: bool = True
    z_loss_weight: float = 1e-5
    activation_checkpointing: bool = False
    # Liger fused kernels (RMSNorm, SwiGLU, CrossEntropy)
    use_liger: bool = False
    # With use_liger: Liger's RMSNorm kernels launched with B200-tuned grids (kotodama.model.liger_tuned) — same
    # kernels and math; reduction grouping of dW (and of a few dX elements) differs, so a lineage keeps its choice.
    liger_rmsnorm_tuned: bool = False
    # Which norms get the tuned launch: "all", or "qk" (only the QK-norms, whose dX is bitwise Liger's; only their
    # dW partial-sum grouping differs — the smallest numerics perturbation available, for sensitivity controls).
    liger_rmsnorm_tuned_scope: str = "all"
    # Rotate in fp32 with fp32-typed RoPE cos/sin tables (one rounding back to the activation dtype). The tables
    # hold bf16-rounded values once the model is cast to bf16 (23% of cos entries are exactly 1.0), as every model
    # trained with this flag saw them; rope_table_exact keeps them exact.
    rope_fp32: bool = False
    # With rope_fp32: tables computed in fp64, stored in fp32, and kept exact through .to(bf16).
    rope_table_exact: bool = False
    # Attention implementation: "auto" (FA2 if available, else SDPA), "fa2",
    # "fa4", "flex" (FlexAttention + BlockMask doc masking), "sdpa"
    attn_impl: str = "auto"
    # Pluggable modules: "pkg.module:factory" builds the FFN / the attention of the listed layers (None = every layer)
    # as factory(config, layer_idx, **options) (load_external_module). An external FFN maps x -> x; an external
    # attention takes the standard attention's call (x, rope_cos, rope_sin, mask, position_ids=, cu_seqlens=,
    # max_seqlen=, block_mask=) and must honour or refuse packed documents (cu_seqlens). Such a model trains and runs
    # the reference forward; the decode, capture and steering paths refuse it (refuse_external_modules).
    ffn_module: Optional[str] = None
    ffn_module_layers: Optional[list[int]] = None
    ffn_module_options: Optional[dict] = None
    attn_module: Optional[str] = None
    attn_module_layers: Optional[list[int]] = None
    attn_module_options: Optional[dict] = None
    # Block Attention Residuals (Moonshot, 2026)
    attn_res: bool = False
    attn_res_n_blocks: int = 7  # N=7 divides 28 layers cleanly into blocks of 4
    attn_res_boundaries: Optional[list[int]] = None  # explicit boundary layers (overrides n_blocks)
    # Freeze the first boundary layer's pre-attn routing params (never used:
    # routing is skipped when no blocks are committed). Lets DDP run with
    # find_unused_parameters=False. Disable only when resuming a checkpoint
    # whose optimizer state was saved without this freeze (AdamW param-count mismatch).
    attn_res_freeze_unused: bool = True
    # The routing query only ever acts as q * res_norm.weight, so the pair has a rescaling symmetry (q*c, g/c) that the
    # optimizer can drift along. "learned": both trained (as before). "frozen": the gain is not trained (its init, or
    # loaded, value is kept). "folded": fold_attn_res_gains() moves the gain into the query (q <- q*g, g <- 1) and the
    # gain is not trained; outputs are unchanged by the fold. Fresh runs: frozen == folded (the gain starts at 1).
    attn_res_gain: str = "learned"
    # Each routing query as temperature * q / |q| (UnitRoutingQuery): a learned per-site sharpness and a unit
    # direction. Fresh runs only (the parameter names differ from a plain query's); pair with attn_res_gain "folded"
    # or "frozen" so the gain cannot rescale the direction.
    attn_res_query_norm: bool = False
    # UnitRoutingQuery's constant temperature gain (1.0: the temperature is the query norm; sqrt(hidden_size): its
    # AdamW steps move the norm at a plain query's rate).
    attn_res_query_temp_gain: float = 1.0
    # Looped depth: effective positions [loop_start, loop_start + loop_len*loop_times) reuse the attention
    # and FFN weights of the core [loop_start, loop_start + loop_len), run loop_times times. num_layers stays the
    # EFFECTIVE depth (AttnRes masks/boundaries, KV caches and capture all see one layer per position); each
    # position keeps its own pre-norms and AttnRes routing params (small), so every pass routes separately.
    loop_start: Optional[int] = None
    loop_len: int = 0
    loop_times: int = 1
    # Energy routing (kotodama.model.energy_route): every AttnRes site's weights take this many mirror-descent steps on a
    # learned energy over the mixture of its sources. 0 = the one-softmax router. rank = the shared projection's width.
    attn_res_energy_steps: int = 0
    attn_res_energy_rank: int = 32
    # Damped mirror-descent steps (energy_route._damped_eta): a per-token step size that keeps the energy decreasing when
    # a sigma is negative. Off keeps the unit step, so a checkpoint routes as it trained. A damped model's checkpoint
    # carries ``attn_res_energy_damped_buf``, so loaders enable it from the weights.
    attn_res_energy_damped: bool = False
    # How the committed/partial energy route runs: "torch" (kotodama.model.energy_route) or "fused" (Triton,
    # kotodama.model.energy_fused; same op, falls back to torch outside its shape support). "fused_block": "fused"
    # with every site's committed terms computed once per block (energy_fused.energy_block_terms) in training
    # forwards on CUDA outside a whole-model compile; other forwards run as "fused".
    attn_res_energy_impl: str = "torch"
    # Strands (kotodama.model.strands): batches of K instances of this model side by side, each with its own token
    # stream and tick array, reading one partner strand through a link after each of these layers (partners rotate
    # across link points). 0 = off. A strand batch also adds a learned per-strand embedding to the input.
    strand_k: int = 0
    strand_link_layers: Optional[list[int]] = None
    strand_write_init: float = 0.1
    # strand_role_bias: a learned per-strand vector added to the residual stream at every link point (also with the
    # links cut), so strands can differ in role on identical input. strand_team: a StrandMerge (the top choke point)
    # that combines the K strands' final states into one prediction, for a loss on the group (the trainer's).
    strand_role_bias: bool = False
    strand_team: bool = False
    # strand_delta_rank > 0: a private low-rank delta per strand (B_k A_k, B at zero) on each layer's maps named in
    # strand_delta_targets (of o, gate, up, down), active in strand batches only; the plain path is the shared weights.
    strand_delta_rank: int = 0
    strand_delta_targets: str = "o,gate,up,down"
    # strand_link_mode: "state" (the link reads the partner's state) or "diff" (partner minus own, per position).
    strand_link_mode: str = "state"
    # strand_partners: who each strand reads at each link site, table[site][reader] = source strand (-1: nobody), sites
    # in link-layer order. None = the rotating offsets of strands.partner_offsets (site n reads offset 1 + n mod K-1).
    # An explicit table keeps the old strands' wiring when strands are added (strands.grow_strands).
    strand_partners: Optional[list[list[int]]] = None
    # strand_link_partners: "one" (each link site reads one partner, by strand_partners or the rotating offsets) or
    # "all" (the joint link: each reader attends over all K-1 partners' tokens in one softmax, with a learned
    # per-source key vector; strand_hear then masks a source's keys).
    strand_link_partners: str = "one"
    # strand_k_grown: the last strand_k_grown strands were added to a trained model; their private parameters (delta
    # slices, embedding and role rows) are separate tensors (*_grow), so they train while the others stay as they are.
    strand_k_grown: int = 0
    # strand_delta_extra_rank > 0: a second private delta per strand on the same maps, beside the first, B at zero
    # (strands.attach_extra_deltas): fresh capacity a late phase can train while every self keeps its trained delta.
    strand_delta_extra_rank: int = 0
    # strand_band_feedback (the diamond, needs strand_band_start > 0 and strand_merge_layer): latent feedback that stays
    # inside the band. A strand batch with forward(feedback_passes=2) runs pass 1, keeps each strand's own residual
    # state at the band's end (the sum the mid merge reads, before any merge), and on pass 2 adds
    # band_feedback_fusion(rms(that state at t-1)) where the strand embedding enters, at the band's first layer. Layers
    # below the band and above the merge are untouched; plain batches run one pass. The fusion starts at zero.
    strand_band_feedback: bool = False
    # The diamond: strands differ only in the band [strand_band_start, strand_merge_layer or num_layers). The strand
    # embedding enters at the band's first layer, private deltas sit on band layers only, and links must sit in the
    # band. strand_merge_layer > 0 (a block start; needs strand_team): a forward with strand_merge_mid=True merges the
    # K strands' AttnRes state there (every committed block and the running partial, with one set of StrandMerge
    # weights) and runs the remaining layers once per episode. Without strand_merge_mid each strand runs the whole
    # stack. 0, 0 = strands span the whole stack.
    strand_band_start: int = 0
    strand_merge_layer: int = 0
    # How the diamond's band-start strand embedding is sized: "abs" adds it as is (at a band start the residual state
    # is ~10^4 larger, so it barely registers); "state" scales it by the per-token RMS of the residual state there, so
    # its share of the state is ~|e|/sqrt(D) whatever the state's size. No effect when the band starts at 0.
    strand_band_embed_scale: str = "abs"
    # Latent feedback (the feedback Transformer form): position t's input adds W rms(top_{t-1}), the previous
    # position's final AttnRes output (before the final norm). Trained with sampled passes (forward(feedback_passes=)):
    # pass 1 reads no feedback, each later pass reads the previous pass's top states, detached. W starts at zero, so a
    # model without feedback loads into this one unchanged. No feedback crosses a document start (position_ids == 0).
    latent_feedback: bool = False
    # Compiled Triton routing uses a runtime epsilon when enabled. None inherits the operators' process default.
    attnres_eps_fp64_compat: bool | None = None

    # The vocabulary is part of the checkpoint. Local files carry an identity independent of their location.
    tokenizer: str | None = None
    tokenizer_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.attnres_eps_fp64_compat is not None and type(self.attnres_eps_fp64_compat) is not bool:
            raise ValueError("attnres_eps_fp64_compat must be a boolean or None")
        if self.liger_rmsnorm_tuned_scope not in LIGER_RMSNORM_TUNED_SCOPES:
            raise ValueError(f"liger_rmsnorm_tuned_scope={self.liger_rmsnorm_tuned_scope!r}; "
                             f"expected one of {LIGER_RMSNORM_TUNED_SCOPES}")
        if self.attn_res and self.attn_res_boundaries is not None and \
                (not self.attn_res_boundaries or min(self.attn_res_boundaries) != 0):
            raise ValueError(f"attn_res_boundaries={self.attn_res_boundaries} must start at layer 0: the training "
                             f"forward runs the blocks from the first boundary on, so it would skip the layers before "
                             f"it while the KV-cached forward runs them")
        if self.rope_table_exact and not self.rope_fp32:
            raise ValueError("rope_table_exact needs rope_fp32: a bf16 rotation would round the exact table anyway")
        if self.attn_res_gain not in ATTN_RES_GAIN_MODES:
            raise ValueError(f"attn_res_gain={self.attn_res_gain!r}; expected one of {ATTN_RES_GAIN_MODES}")
        if self.attn_res_query_norm and self.attn_res_gain == "learned":
            raise ValueError("attn_res_query_norm needs attn_res_gain 'folded' or 'frozen' (a learned gain rescales the "
                             "unit direction per channel)")
        if self.attn_res_energy_steps < 0 or self.attn_res_energy_rank < 1:
            raise ValueError(f"attn_res_energy_steps={self.attn_res_energy_steps} (>= 0) and "
                             f"attn_res_energy_rank={self.attn_res_energy_rank} (>= 1)")
        if self.attn_res_energy_impl not in ENERGY_IMPLS:
            raise ValueError(f"attn_res_energy_impl={self.attn_res_energy_impl!r}; expected one of {ENERGY_IMPLS}")
        if self.attn_res_energy_steps > 0 and not self.attn_res:
            raise ValueError("attn_res_energy_steps > 0 needs attn_res")
        if self.attn_res_energy_damped and self.attn_res_energy_steps == 0:
            raise ValueError("attn_res_energy_damped needs attn_res_energy_steps > 0")
        if self.latent_feedback and not self.attn_res:
            raise ValueError("latent_feedback needs attn_res")
        if self.strand_k:
            if self.strand_k < 2 or not self.attn_res or not self.strand_link_layers:
                raise ValueError(f"strand_k={self.strand_k} needs K >= 2, attn_res and strand_link_layers")
            if any(not 0 <= i < self.num_layers for i in self.strand_link_layers) or \
                    len(set(self.strand_link_layers)) != len(self.strand_link_layers):
                raise ValueError(f"strand_link_layers={self.strand_link_layers}: distinct layers in [0, {self.num_layers})")
            band_end = self.strand_merge_layer or self.num_layers
            if not 0 <= self.strand_band_start < band_end <= self.num_layers:
                raise ValueError(f"strand band [{self.strand_band_start}, {band_end}) must lie in [0, {self.num_layers})")
            if any(not self.strand_band_start <= i < band_end for i in self.strand_link_layers):
                raise ValueError(f"strand_link_layers={self.strand_link_layers} must lie in the band "
                                 f"[{self.strand_band_start}, {band_end})")
            if self.strand_merge_layer and not self.strand_team:
                raise ValueError("strand_merge_layer needs strand_team (the merge module)")
            if self.strand_link_partners not in ("one", "all"):
                raise ValueError(f"strand_link_partners={self.strand_link_partners!r}; expected 'one' or 'all'")
            if self.strand_link_partners == "all" and (self.strand_partners is not None
                                                        or self.strand_link_mode != "state"):
                raise ValueError("strand_link_partners='all' reads every partner: it takes no strand_partners table "
                                 "and needs strand_link_mode='state'")
            if self.strand_partners is not None:
                from kotodama.model.strands import check_partner_table
                check_partner_table(self.strand_partners, len(self.strand_link_layers), self.strand_k)
            if self.strand_band_feedback and not (self.strand_band_start and self.strand_merge_layer):
                raise ValueError("strand_band_feedback needs the diamond: strand_band_start > 0 and strand_merge_layer")
            if self.strand_delta_extra_rank and not self.strand_delta_rank:
                raise ValueError("strand_delta_extra_rank needs strand_delta_rank (it sits beside the first delta)")
            if not 0 <= self.strand_k_grown < self.strand_k:
                raise ValueError(f"strand_k_grown={self.strand_k_grown} must be in [0, strand_k={self.strand_k})")
        elif self.strand_band_start or self.strand_merge_layer or self.strand_partners or self.strand_k_grown:
            raise ValueError("strand_band_start / strand_merge_layer / strand_partners / strand_k_grown need strand_k")
        if self.strand_band_embed_scale not in ("abs", "state"):
            raise ValueError(f"strand_band_embed_scale={self.strand_band_embed_scale!r}; expected 'abs' or 'state'")
        if self.loop_start is not None:
            end = self.loop_start + self.loop_len * self.loop_times
            if self.loop_start < 0 or self.loop_len < 1 or self.loop_times < 2 or end > self.num_layers:
                raise ValueError(f"bad loop spec start={self.loop_start} len={self.loop_len} "
                                 f"times={self.loop_times} for num_layers={self.num_layers}")

    def layer_source(self, i: int) -> int:
        """The effective position whose attn/FFN weights position i uses (i itself unless it is a loop repeat)."""
        if self.loop_start is None or not (self.loop_start <= i < self.loop_start + self.loop_len * self.loop_times):
            return i
        return self.loop_start + (i - self.loop_start) % self.loop_len

    @property
    def num_unique_layers(self) -> int:
        return len({self.layer_source(i) for i in range(self.num_layers)})

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_kv_heads

    def param_count(self) -> int:
        """Estimate total parameter count."""
        embed = self.vocab_size * self.hidden_size
        # Per layer: attn (Q, K, V, O) + MLP (gate, up, down) + 2 norms
        q = self.hidden_size * self.num_attention_heads * self.head_dim
        k = self.hidden_size * self.num_kv_heads * self.head_dim
        v = self.hidden_size * self.num_kv_heads * self.head_dim
        o = self.num_attention_heads * self.head_dim * self.hidden_size
        attn = q + k + v + o
        # SwiGLU: gate + up project to intermediate, down projects back
        mlp = 3 * self.hidden_size * self.intermediate_size
        norms = 2 * self.hidden_size  # 2 RMSNorm per layer
        qk_norms = 2 * self.head_dim if self.qk_norm else 0  # Q-norm + K-norm
        per_layer = attn + mlp + norms + qk_norms
        # loop repeats share attn/FFN (and qk-norms, which live in the attention); their pre-norms stay per position
        total = embed + self.num_unique_layers * per_layer + (self.num_layers - self.num_unique_layers) * norms
        if not self.tie_word_embeddings:
            total += self.vocab_size * self.hidden_size
        total += self.hidden_size  # Final norm
        return total


def routing_eps_compat(config: KotodamaModelConfig | None = None) -> bool:
    """The compiled AttnRes epsilon mode. A checkpoint can override the process default in either direction."""
    if getattr(config, "attnres_eps_fp64_compat", None) is not None:
        return config.attnres_eps_fp64_compat
    if not _TRITON_ATTN_RES_AVAILABLE:
        return os.environ.get("KOTODAMA_ATTNRES_EPS_FP64_COMPAT", "0") == "1"
    from .flash_attn_res.ops import phase_1, phase_2

    if phase_1.EPS_FP64_COMPAT != phase_2.EPS_FP64_COMPAT:
        raise ValueError("AttnRes phases disagree on the default routing epsilon mode")
    return bool(phase_1.EPS_FP64_COMPAT)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-5, *, eps_fp64_compat: bool | None = None) -> None:
        super().__init__()
        self.eps = eps
        self.eps_fp64_compat = eps_fp64_compat
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def use_reference_sdp_backends() -> None:
    """The SDPA backends every inference path of this repo runs with: cuDNN's off (the server's choice: its per-shape
    plan selection stalls the eager path), so PyTorch dispatches to its flash / memory-efficient / math kernels. One
    process-wide setting, called by the server and by ``eval.model_loader`` so the two score identically (with cuDNN
    on, about 1% of multiple-choice picks flip)."""
    torch.backends.cuda.enable_cudnn_sdp(False)


def precompute_rope_frequencies(
    head_dim: int,
    max_seq_len: int,
    theta: float = 500000.0,
    device: Optional[torch.device] = None,
    exact: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE sin/cos frequencies (full head_dim, duplicated for rotation pairs).

    ``exact`` computes the angles and their cos/sin in fp64 and returns them in fp32 (the fp32 computation is off by
    ~3e-4 at 4K positions and ~2e-3 at 32K)."""
    dt = torch.float64 if exact else torch.float32
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).to(dt) / head_dim))
    t = torch.arange(max_seq_len, device=device).to(dt)
    freqs = torch.outer(t, freqs)  # (seq_len, head_dim//2)
    cos = torch.cos(freqs).float()
    sin = torch.sin(freqs).float()
    # Full-dim: duplicate for rotation pairs (required for Liger RoPE)
    return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary positional embeddings (SDPA layout).

    x: (batch, n_heads, seq_len, head_dim)
    cos, sin: (seq_len, head_dim) or (batch, seq_len, head_dim) — full head_dim
    """
    half = x.shape[-1] // 2
    x_rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, S, D)
        sin = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos = cos.unsqueeze(1)  # (B, 1, S, D)
        sin = sin.unsqueeze(1)
    return (x * cos + x_rotated * sin).to(x.dtype)


def apply_rope_fa2(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary positional embeddings (FA2/FA4 layout).

    x: (batch, seq_len, n_heads, head_dim)
    cos, sin: (seq_len, head_dim) or (batch, seq_len, head_dim) — full head_dim
    """
    half = x.shape[-1] // 2
    x_rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(2)  # (1, S, 1, D)
        sin = sin.unsqueeze(0).unsqueeze(2)
    else:
        cos = cos.unsqueeze(2)  # (B, S, 1, D)
        sin = sin.unsqueeze(2)
    return (x * cos + x_rotated * sin).to(x.dtype)


def _select_norm_class(config: KotodamaModelConfig, site: str = "hidden") -> type:
    """Select norm class: LigerRMSNorm when use_liger is enabled, else custom RMSNorm.

    ``site`` is "hidden" (block / final norms) or "qk" (QK-norms); liger_rmsnorm_tuned_scope="qk" tunes only the latter.

    NOT used for AttnRes norms — those always use custom RMSNorm because
    _route_static() accesses norm.eps directly, and LigerRMSNorm
    stores it as .variance_epsilon instead.
    """
    if config.use_liger and _LIGER_AVAILABLE:
        if config.liger_rmsnorm_tuned and (config.liger_rmsnorm_tuned_scope == "all" or site == "qk"):
            from . import liger_tuned

            if liger_tuned.AVAILABLE:
                return liger_tuned.LigerRMSNormTuned
            logger.warning("liger_rmsnorm_tuned: liger_kernel internals not importable; using LigerRMSNorm")
        return LigerRMSNorm
    return RMSNorm


@torch.no_grad()
def _compute_routing_alphas(
    committed_stack: Optional[torch.Tensor],
    n_committed: int,
    partial: torch.Tensor,
    qw: torch.Tensor,
    eps: float,
    energy: Optional[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, bool]] = None,
    tv_sink: Optional[list[tuple[Any, float]]] = None,
    site: Any = None,
) -> torch.Tensor:
    """Compute routing softmax weights for one routing point. Returns (n_src, B, T) per-token
    weights (the diagnostics take token means, per-token entropy and the source split).

    ``energy`` = (U, sigma, steps, norm_weight, damped) for an energy-routed site: the weights are then the final ones, and
    ``tv_sink`` (if given) receives (site, token-mean total-variation distance between the final and the one-softmax
    weights, as a per-token (B, T) tensor)."""
    if n_committed == 0:
        return torch.ones(1, *partial.shape[:2], device=partial.device)
    all_src = torch.cat([committed_stack[:n_committed], partial.unsqueeze(0)], dim=0)
    if energy is not None:
        from kotodama.model import energy_route as er
        U, sigma, steps, norm_weight, damped = energy
        _h, a, a0 = er.route_energy(all_src, qw, norm_weight, eps, U, sigma, steps, damped=damped)
        if tv_sink is not None:   # per-token TV (B, T): callers split it by position
            tv_sink.append((site, 0.5 * (a.float() - a0.float()).abs().sum(0)))
        return a.float()
    rsqrt = torch.rsqrt(all_src.pow(2).mean(-1) + eps)
    logits = (all_src * qw).sum(-1) * rsqrt
    return F.softmax(logits.float(), dim=0)


@torch.no_grad()
def _compute_attn_res_diagnostics(
    committed: list[torch.Tensor],
    partial: torch.Tensor,
    final_query: torch.Tensor,
    final_norm_weight: torch.Tensor,
    eps: float,
    intermediate_alphas: Optional[list[tuple[int, str, torch.Tensor]]] = None,
    block_ranges: Optional[list[tuple[int, int]]] = None,
    keep_alpha_means: bool = False,
    energy_final: Optional[tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, bool]] = None,
) -> dict[str, float]:
    """Compute per-block norms, final routing weights, and intermediate routing stats.

    ``keep_alpha_means`` also emits ``attnres/_alpha_mean/layer_{i}/{sublayer}/{s}`` (a site's token-mean weight on
    source s), which a sharded probe needs to recompute routing_entropy over every rank's tokens.

    ``intermediate_alphas`` holds per-token weights (n_src, B, T) per site. With
    ``block_ranges``, every site (and the final aggregation) also gets who-reads-what
    keys from ``kotodama.model.routing_read``: ``attnres/route/layer_{i}/{pre_attn,pre_mlp}/
    from_{emb,prev,older,self}`` (token-mean weight per relative source), ``…/lookback``
    (α-weighted layers back) and ``…/token_entropy`` (mean per-token routing entropy);
    the final aggregation as ``attnres/route/final/…``.

    Note ``avg_alpha/block_b`` averages source index b over ALL sites: index b is
    block b-1's finished output where committed, and a site's own in-progress block
    where it is the partial — so it mixes self-reads with later reads (kept for
    comparability with banked series; the route keys are the clean view)."""
    from kotodama.model import routing_read as rr
    diag: dict[str, float] = {}
    for i, c in enumerate(committed):
        diag[f"attnres/block_norm/{i}"] = c.float().norm(dim=-1).mean().item()
    diag["attnres/partial_norm"] = partial.float().norm(dim=-1).mean().item()

    # Final aggregation alphas
    all_src = committed + [partial]
    src = torch.stack(all_src, dim=0)
    qw = final_query * final_norm_weight
    if energy_final is not None:   # (U, sigma, steps, norm_weight, damped): the final site is energy-routed
        from kotodama.model import energy_route as er
        U, sigma, steps, norm_weight, damped = energy_final
        weights = er.route_energy(src, qw, norm_weight, eps, U, sigma, steps, damped=damped)[1].float()
    else:
        rsqrt = torch.rsqrt(src.pow(2).mean(-1) + eps)
        logits = (src * qw).sum(-1) * rsqrt
        weights = F.softmax(logits, dim=0)
    avg_w = weights.mean(dim=(1, 2))
    for i in range(len(all_src)):
        label = f"block_{i}" if i < len(committed) else "partial"
        diag[f"attnres/final_alpha/{label}"] = avg_w[i].item()
    if block_ranges is not None:
        _route_keys(diag, "attnres/route/final",
                    rr.site_layout(block_ranges, -1, "final", len(all_src)), weights, rr)

    # Intermediate routing: per-layer entropy + per-block average alpha
    if intermediate_alphas:
        n_blocks = len(committed)
        block_alpha_sums = [0.0] * (n_blocks + 1)  # +1 for partial
        block_alpha_counts = [0] * (n_blocks + 1)

        for layer_idx, sublayer, per_token in intermediate_alphas:
            alphas = per_token.float().reshape(per_token.shape[0], -1).mean(1)
            n_src = alphas.shape[0]
            if block_ranges is not None and n_src > 1:
                _route_keys(diag, f"attnres/route/layer_{layer_idx}/{sublayer}",
                            rr.site_layout(block_ranges, layer_idx, sublayer, n_src),
                            per_token, rr)
            entropy = -(alphas * (alphas + 1e-10).log()).sum().item()
            max_entropy = math.log(n_src) if n_src > 1 else 1.0
            diag[f"attnres/routing_entropy/layer_{layer_idx}/{sublayer}"] = entropy / max_entropy
            if keep_alpha_means:
                for s_idx, a in enumerate(alphas.tolist()):
                    diag[f"attnres/_alpha_mean/layer_{layer_idx}/{sublayer}/{s_idx}"] = a

            for s in range(n_src):
                bucket = s if s < n_blocks else n_blocks  # last = partial
                block_alpha_sums[bucket] += alphas[s].item()
                block_alpha_counts[bucket] += 1

        for b in range(n_blocks + 1):
            if block_alpha_counts[b] > 0:
                label = f"block_{b}" if b < n_blocks else "partial"
                diag[f"attnres/avg_alpha/{label}"] = block_alpha_sums[b] / block_alpha_counts[b]

    return diag


def _route_keys(diag: dict[str, float], prefix: str, site: Any, weights: torch.Tensor,
                rr: Any) -> None:
    """Who-reads-what keys for one site (see ``_compute_attn_res_diagnostics``)."""
    for src, v in rr.relative_split(weights, site).items():
        diag[f"{prefix}/from_{src}"] = v
    diag[f"{prefix}/lookback"] = rr.lookback(weights, site)
    diag[f"{prefix}/token_entropy"] = rr.token_entropy(weights)


def _resolve_attn_impl(config: KotodamaModelConfig) -> str:
    """Resolve attention implementation: "auto" picks FA2 if available, else SDPA."""
    impl = config.attn_impl
    if impl == "fa4":
        if not _init_fa4():
            raise ImportError(
                "attn_impl='fa4' requested but flash_attn.cute is not available. "
                "Requires flash-attn with CuTeDSL SM100 support."
            )
        return "fa4"
    if impl == "auto":
        # Don't auto-select FA4 (heavy import, JIT compile overhead)
        return "fa2" if _FA2_AVAILABLE else "sdpa"
    if impl == "fa2" and not _FA2_AVAILABLE:
        raise ImportError(
            "attn_impl='fa2' requested but flash-attn is not installed. "
            "Install with: pip install flash-attn"
        )
    if impl == "flex" and not _FLEX_AVAILABLE:
        raise ImportError(
            "attn_impl='flex' requested but torch.nn.attention.flex_attention "
            "is not available in this torch build."
        )
    return impl


class GQAttention(nn.Module):
    """Grouped-Query Attention with optional QK-norm.

    Supports three attention backends:
      - "sdpa": PyTorch's F.scaled_dot_product_attention (default fallback)
      - "fa2": Flash Attention 2 via flash_attn_func
      - "fa4": Flash Attention 4 CuTeDSL SM100 kernels (lazy import)

    FA2/FA4 use (B, S, nheads, D) layout; SDPA uses (B, nheads, S, D).
    When a custom mask is provided, always falls back to SDPA
    (FA2/FA4 don't accept arbitrary attention masks).
    """

    def __init__(self, config: KotodamaModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = config.num_kv_groups
        self._attn_impl = _resolve_attn_impl(config)
        self._use_liger_rope = config.use_liger and _LIGER_AVAILABLE
        self.tp_group = None  # set by apply_tensor_parallelism

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        # QK-norm: RMSNorm applied to Q and K after projection, before attention
        self.qk_norm = config.qk_norm
        if self.qk_norm:
            NormClass = _select_norm_class(config, site="qk")
            self.q_norm = NormClass(self.head_dim, eps=config.norm_eps)
            self.k_norm = NormClass(self.head_dim, eps=config.norm_eps)

    def varlen_kernel(self, is_cuda: bool) -> Optional[str]:
        """The kernel that runs a packed (cu_seqlens) call with no KV cache and no flex BlockMask: "fa4", "fa2", or
        None, in which case the call runs SDPA under the block-causal mask that KotodamaModel.forward builds."""
        if not is_cuda:
            return None
        if self._attn_impl == "fa4" and _fa4_varlen_op is not None:
            return "fa4"
        if _FA2_VARLEN_AVAILABLE and self._attn_impl in ("fa2", "auto", "flex"):
            return "fa2"
        return None

    def _forward_fa2(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """FA2 path: (B, S, nheads, D) layout, no transposes."""
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rope_cos.ndim == 3:
            # Pre-gathered (B, S, D) tables from model.forward — no per-layer gather
            pos_cos, pos_sin = rope_cos, rope_sin
        elif position_ids is not None:
            pos_cos = rope_cos[position_ids]
            pos_sin = rope_sin[position_ids]
        else:
            pos_cos = rope_cos[:seq_len]
            pos_sin = rope_sin[:seq_len]
        q = apply_rope_fa2(q, pos_cos, pos_sin)
        k = apply_rope_fa2(k, pos_cos, pos_sin)

        # FA2's custom_op doesn't participate in autocast — ensure bf16
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()

        # FA2 handles GQA natively via shape: Q has more heads than K/V
        attn_output = flash_attn_func(q, k, v, causal=True)

        # Output is (B, S, nheads, D) — reshape directly, no transpose
        attn_output = attn_output.contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_output)

    def _forward_fa2_varlen(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """FA2 variable-length path for document-boundary masking.

        Uses flash_attn_varlen_func to prevent attention across document
        boundaries within packed sequences. Each document is treated as an
        independent sequence for attention computation.

        Args:
            x: (B, S, D) input hidden states
            cu_seqlens: (total_docs+1,) int32 cumulative doc lengths (flat across batch)
            max_seqlen: maximum document length in this batch
            position_ids: (B, S) per-token positions (reset at doc boundaries)
        """
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # RoPE with document-local positions
        if rope_cos.ndim == 3:
            # Pre-gathered (B, S, D) tables from model.forward — no per-layer gather
            pos_cos, pos_sin = rope_cos, rope_sin
        else:
            pos_cos = rope_cos[position_ids]  # (B, S, D)
            pos_sin = rope_sin[position_ids]  # (B, S, D)
        q = apply_rope_fa2(q, pos_cos, pos_sin)
        k = apply_rope_fa2(k, pos_cos, pos_sin)

        # Flatten batch for varlen: (B, S, H, D) → (B*S, H, D)
        q = q.reshape(-1, self.num_heads, self.head_dim).bfloat16()
        k = k.reshape(-1, self.num_kv_heads, self.head_dim).bfloat16()
        v = v.reshape(-1, self.num_kv_heads, self.head_dim).bfloat16()

        attn_output = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            causal=True,
        )

        # Reshape back: (B*S, H, D) → (B, S, H*D)
        attn_output = attn_output.reshape(bsz, seq_len, -1)
        return self.o_proj(attn_output)

    def _forward_sdpa(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """SDPA path: (B, nheads, S, D) layout. Returns (output, (cached_k, cached_v))."""
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rope_cos.ndim == 3:
            # Pre-gathered (B, S, D) tables from model.forward — no per-layer gather
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)
        elif position_ids is not None:
            pos_cos = rope_cos[position_ids]
            pos_sin = rope_sin[position_ids]
            q = apply_rope(q, pos_cos, pos_sin)
            k = apply_rope(k, pos_cos, pos_sin)
        elif self._use_liger_rope and rope_cos.dtype == q.dtype:
            pos_offset = past_kv[0].shape[2] if past_kv is not None else 0
            cos = rope_cos[pos_offset:pos_offset + seq_len].unsqueeze(0)
            sin = rope_sin[pos_offset:pos_offset + seq_len].unsqueeze(0)
            q, k = liger_rotary_pos_emb(q, k, cos, sin)
        else:
            pos_offset = past_kv[0].shape[2] if past_kv is not None else 0
            q = apply_rope(q, rope_cos[pos_offset:pos_offset + seq_len], rope_sin[pos_offset:pos_offset + seq_len])
            k = apply_rope(k, rope_cos[pos_offset:pos_offset + seq_len], rope_sin[pos_offset:pos_offset + seq_len])

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
            if mask is None and seq_len > 1:
                # several new tokens after a cache: causal among themselves, each seeing the whole cache (SDPA's
                # is_causal aligns the triangle top-left, so it cannot express the offset)
                total = k.shape[2]
                mask = torch.ones(seq_len, total, dtype=torch.bool, device=q.device).tril_(diagonal=total - seq_len)

        new_kv = (k, v)

        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            is_causal=(past_kv is None and mask is None),
            enable_gqa=True,
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_output), new_kv

    def _forward_fa4(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """FA4 path: (B, S, nheads, D) layout, CuTeDSL SM100 kernels via the
        kotodama::fa4_dense custom op (same kernel + args as the raw
        flash_attn.cute.flash_attn_func(q, k, v, causal=True))."""
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rope_cos.ndim == 3:
            # Pre-gathered (B, S, D) tables from model.forward — no per-layer gather
            pos_cos, pos_sin = rope_cos, rope_sin
        elif position_ids is not None:
            pos_cos = rope_cos[position_ids]
            pos_sin = rope_sin[position_ids]
        else:
            pos_cos = rope_cos[:seq_len]
            pos_sin = rope_sin[:seq_len]
        q = apply_rope_fa2(q, pos_cos, pos_sin)
        k = apply_rope_fa2(k, pos_cos, pos_sin)

        # FA4 doesn't participate in autocast — ensure bf16
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()

        attn_output, _lse = _fa4_dense_op(q, k, v)

        attn_output = attn_output.contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_output)

    def _forward_fa4_varlen(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """FA4 varlen path via the kotodama::fa4_varlen custom op.

        Identical structure to _forward_fa2_varlen; the custom-op wrapper
        makes the CuTe kernels opaque to torch.compile instead of a hard
        incompatibility.
        """
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rope_cos.ndim == 3:
            pos_cos, pos_sin = rope_cos, rope_sin
        else:
            pos_cos = rope_cos[position_ids]
            pos_sin = rope_sin[position_ids]
        q = apply_rope_fa2(q, pos_cos, pos_sin)
        k = apply_rope_fa2(k, pos_cos, pos_sin)

        q = q.reshape(-1, self.num_heads, self.head_dim).bfloat16()
        k = k.reshape(-1, self.num_kv_heads, self.head_dim).bfloat16()
        v = v.reshape(-1, self.num_kv_heads, self.head_dim).bfloat16()

        attn_output, _lse = _fa4_varlen_op(q, k, v, cu_seqlens, max_seqlen)

        attn_output = attn_output.reshape(bsz, seq_len, -1)
        return self.o_proj(attn_output)

    def _forward_flex(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        block_mask,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """FlexAttention path: (B, nheads, S, D) layout, BlockMask doc masking.

        The BlockMask (causal-within-document) is built once per step in the
        train loop and shared by all layers. Inside the compiled model, flex
        lowers to a fused Inductor template — no opaque custom op.
        """
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if rope_cos.ndim == 3:
            # Pre-gathered (B, S, D) tables from model.forward
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)
        elif position_ids is not None:
            q = apply_rope(q, rope_cos[position_ids], rope_sin[position_ids])
            k = apply_rope(k, rope_cos[position_ids], rope_sin[position_ids])
        else:
            q = apply_rope(q, rope_cos[:seq_len], rope_sin[:seq_len])
            k = apply_rope(k, rope_cos[:seq_len], rope_sin[:seq_len])

        attn_output = flex_attention(
            q, k, v, block_mask=block_mask, enable_gqa=True
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_output)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        block_mask=None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if self.tp_group is not None:
            from kotodama.training.tensor_parallel import copy_to_parallel_region, reduce_from_parallel_region
            x = copy_to_parallel_region(x, self.tp_group)

        new_kv: tuple[torch.Tensor, torch.Tensor] | None = None

        if (past_kv is not None or use_cache) and self._attn_impl != "sdpa":
            # KV cache only implemented for SDPA; fall through
            pass

        # Priority: KV cache > flex (BlockMask doc masking) > varlen (doc
        # masking) > FA4/FA2 full-causal > SDPA
        varlen = self.varlen_kernel(x.is_cuda) if cu_seqlens is not None else None
        if past_kv is not None or use_cache:
            out, new_kv = self._forward_sdpa(x, rope_cos, rope_sin, mask, past_kv, position_ids)
        elif block_mask is not None and self._attn_impl == "flex" and x.is_cuda:
            out = self._forward_flex(x, rope_cos, rope_sin, block_mask, position_ids)
        elif varlen == "fa4":
            out = self._forward_fa4_varlen(x, rope_cos, rope_sin, cu_seqlens, max_seqlen, position_ids)
        elif varlen == "fa2":
            out = self._forward_fa2_varlen(x, rope_cos, rope_sin, cu_seqlens, max_seqlen, position_ids)
        elif cu_seqlens is not None:
            # SDPA under the block-causal mask that KotodamaModel.forward builds from cu_seqlens
            out = self._forward_sdpa(x, rope_cos, rope_sin, mask, position_ids=position_ids)
            out = out[0]
        elif self._attn_impl == "fa4" and mask is None and position_ids is None:
            out = self._forward_fa4(x, rope_cos, rope_sin)
        elif self._attn_impl == "fa2" and mask is None and position_ids is None:
            out = self._forward_fa2(x, rope_cos, rope_sin)
        else:
            out = self._forward_sdpa(x, rope_cos, rope_sin, mask, position_ids=position_ids)
            out = out[0]  # discard unused cache

        if self.tp_group is not None:
            out = reduce_from_parallel_region(out, self.tp_group)

        if use_cache:
            return out, new_kv
        return out


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, config: KotodamaModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self._use_liger = config.use_liger and _LIGER_AVAILABLE
        self.tp_group = None  # set by apply_tensor_parallelism

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_group is not None:
            from kotodama.training.tensor_parallel import copy_to_parallel_region, reduce_from_parallel_region
            x = copy_to_parallel_region(x, self.tp_group)

        if self._use_liger:
            out = self.down_proj(
                LigerSiLUMulFunction.apply(self.gate_proj(x), self.up_proj(x))
            )
        else:
            out = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        if self.tp_group is not None:
            out = reduce_from_parallel_region(out, self.tp_group)
        return out


def _external_spec(config: "KotodamaModelConfig", kind: str, layer_idx: int) -> Optional[str]:
    """The ``pkg.module:factory`` that builds this layer's ``kind`` ("ffn" or "attn"), or None for the standard one."""
    spec = getattr(config, f"{kind}_module")
    layers = getattr(config, f"{kind}_module_layers")
    if spec is None or (layers is not None and layer_idx not in layers):
        return None
    return spec


def load_external_module(spec: str, config: "KotodamaModelConfig", layer_idx: int,
                         options: Optional[dict] = None) -> nn.Module:
    """Build one external module from ``"pkg.module:factory"``: ``factory(config, layer_idx, **options)``. The module
    is imported by name, so its package must be on the path (``PYTHONPATH``, or site.env)."""
    mod_name, sep, attr = spec.partition(":")
    if not sep or not mod_name or not attr:
        raise ValueError(f"external module {spec!r}: want 'package.module:factory'")
    try:
        factory = getattr(importlib.import_module(mod_name), attr)
    except (ImportError, AttributeError) as e:
        raise ImportError(f"external module {spec!r} could not be loaded ({e}); is its package on PYTHONPATH?") from e
    module = factory(config, layer_idx, **(options or {}))
    if not isinstance(module, nn.Module):
        raise TypeError(f"external module {spec!r} returned {type(module).__name__}, not an nn.Module")
    return module


def has_external_modules(config: "KotodamaModelConfig") -> bool:
    return config.ffn_module is not None or config.attn_module is not None


def refuse_external_modules(config: "KotodamaModelConfig", path: str) -> None:
    """Raise if the model uses an external FFN or attention: ``path`` reads the standard modules' weights directly."""
    if has_external_modules(config):
        raise NotImplementedError(
            f"{path} reads the standard attention and SwiGLU weights; this model sets "
            f"ffn_module={config.ffn_module!r} / attn_module={config.attn_module!r}, so it runs on the training and "
            f"reference forward only")


class TransformerBlock(nn.Module):
    """Standard pre-norm transformer block, with optional Block AttnRes."""

    def __init__(self, config: KotodamaModelConfig, aliased: bool = False, layer_idx: int = 0) -> None:
        super().__init__()
        NormClass = _select_norm_class(config)
        # aliased: a loop repeat whose attn/ffn KotodamaModel replaces with its core position's before any use, built
        # on the meta device so they take no memory.
        heavy = torch.device("meta") if aliased else contextlib.nullcontext()
        self.attn_norm = NormClass(config.hidden_size, eps=config.norm_eps)
        attn_spec, ffn_spec = _external_spec(config, "attn", layer_idx), _external_spec(config, "ffn", layer_idx)
        with heavy:
            self.attn = (load_external_module(attn_spec, config, layer_idx, config.attn_module_options)
                         if attn_spec else GQAttention(config))
        self.ffn_norm = NormClass(config.hidden_size, eps=config.norm_eps)
        with heavy:
            self.ffn = (load_external_module(ffn_spec, config, layer_idx, config.ffn_module_options)
                        if ffn_spec else SwiGLUFFN(config))

        # Block AttnRes: per-layer pseudo-queries and key norms.
        # Always use custom RMSNorm — _route_static() accesses norm.eps
        # directly, and LigerRMSNorm stores it as .variance_epsilon.
        if config.attn_res:
            self.attn_res_query = nn.Parameter(torch.zeros(config.hidden_size))
            self.attn_res_norm = RMSNorm(config.hidden_size, eps=config.norm_eps,
                                         eps_fp64_compat=config.attnres_eps_fp64_compat)
            self.mlp_res_query = nn.Parameter(torch.zeros(config.hidden_size))
            self.mlp_res_norm = RMSNorm(config.hidden_size, eps=config.norm_eps,
                                        eps_fp64_compat=config.attnres_eps_fp64_compat)
            if config.attn_res_energy_steps > 0:
                # Energy routing: per-site weights of the mixture term (zero = the one-softmax router).
                self.attn_res_energy_sigma = nn.Parameter(torch.zeros(config.attn_res_energy_rank))
                self.mlp_res_energy_sigma = nn.Parameter(torch.zeros(config.attn_res_energy_rank))

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        block_mask=None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if use_cache:
            attn_out, new_kv = self.attn(self.attn_norm(x), rope_cos, rope_sin, mask, past_kv, use_cache=True, position_ids=position_ids)
            x = x + attn_out
        else:
            x = x + self.attn(self.attn_norm(x), rope_cos, rope_sin, mask, position_ids=position_ids, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, block_mask=block_mask)
        x = x + self.ffn(self.ffn_norm(x))
        if use_cache:
            return x, new_kv
        return x

    # The two AttnRes residual sublayers: ``partial + sublayer(norm(h))``, where h is the routed input and partial
    # the block's running sum. Every effective position runs the same code object (looped repeats share attn/ffn),
    # so compiling these two methods (KotodamaModel.compile_regions) traces two small graphs instead of the
    # unrolled depth.
    def attn_sublayer(
        self,
        h: torch.Tensor,
        partial: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        block_mask=None,
    ) -> torch.Tensor:
        return partial + self.attn(
            self.attn_norm(h), rope_cos, rope_sin, mask,
            position_ids=position_ids, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
            block_mask=block_mask)

    def mlp_sublayer(self, h: torch.Tensor, partial: torch.Tensor) -> torch.Tensor:
        return partial + self.ffn(self.ffn_norm(h))

    def routed_layer(
        self,
        committed_stack: torch.Tensor,
        partial: torch.Tensor,
        h_attn: Optional[torch.Tensor],
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        block_mask=None,
        energy_attn: Optional[tuple] = None,
        energy_mlp: Optional[tuple] = None,
        attn_fn: Optional[Callable[..., torch.Tensor]] = None,
        ffn_fn: Optional[Callable[..., torch.Tensor]] = None,
    ) -> torch.Tensor:
        """One AttnRes layer with its routing: the pre-attention route over ``committed_stack`` (or ``h_attn`` as
        given: a boundary layer routes before its block commits), the attention sublayer, the pre-MLP route and the
        MLP sublayer. Same ops as the per-sublayer path; the unit ``compile_regions(scope="layer")`` compiles, one
        graph per (committed-block count, boundary).

        ``attn_fn`` / ``ffn_fn`` replace ``self.attn`` / ``self.ffn`` as the callables applied to the normed input
        (same signatures). A wrapper that must not run the modules' ``__call__`` inside a compiled region (FSDP2's
        hooks on a unit that holds attn + ffn) passes their class forwards bound to the modules.

        ``energy_attn`` / ``energy_mlp`` are the two sites' energy-routing tuples (KotodamaModel._energy_for), None
        without energy routing."""
        attn_fn = self.attn if attn_fn is None else attn_fn
        ffn_fn = self.ffn if ffn_fn is None else ffn_fn
        n = committed_stack.shape[0]
        if h_attn is None:
            h_attn, _ = KotodamaModel._route_p12(committed_stack, n, partial, self.attn_res_query, self.attn_res_norm,
                                                 energy=energy_attn)
        partial = partial + attn_fn(
            self.attn_norm(h_attn), rope_cos, rope_sin, mask,
            position_ids=position_ids, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, block_mask=block_mask)
        h_mlp, _ = KotodamaModel._route_p12(committed_stack, n, partial, self.mlp_res_query, self.mlp_res_norm,
                                            energy=energy_mlp)
        return partial + ffn_fn(self.ffn_norm(h_mlp))


class KotodamaModel(nn.Module):
    """
    kotodama: Llama-family transformer with QK-norm and z-loss.

    Clean implementation designed for:
    - Anamnesis geometric monitoring (hook-friendly architecture)
    - FSDP2 compatibility (no custom autograd)
    - torch.compile compatibility (standard ops only)
    """

    def __init__(self, config: KotodamaModelConfig, init_weights: bool = True) -> None:
        """``init_weights=False`` is for a caller that loads every weight from a checkpoint next: it skips the init
        pass, and the loop repeats build no attn/ffn of their own, so construction holds one copy of the unique
        weights instead of one per effective position. The default draws the initialization exactly as it always
        has (the repeats' discarded modules consume the generator too), so a seed keeps giving the same model."""
        super().__init__()
        self.config = config
        self._use_liger = config.use_liger and _LIGER_AVAILABLE

        if config.use_liger and not _LIGER_AVAILABLE:
            logger.warning(
                "use_liger=True but liger-kernel is not installed. "
                "Falling back to standard kernels."
            )

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(config, aliased=not init_weights and config.layer_source(i) != i,
                                                      layer_idx=i)
                                     for i in range(config.num_layers)])
        # Looped depth: alias the heavy modules of loop repeats to their core position (see KotodamaModelConfig).
        # Everything that walks self.layers (AttnRes, capture, decode, KV caches) sees one block per position;
        # named_parameters()/parameters() dedup the shared weights, so the optimizer steps each once.
        for i in range(config.num_layers):
            src = config.layer_source(i)
            if src != i:
                self.layers[i].attn = self.layers[src].attn
                self.layers[i].ffn = self.layers[src].ffn
        NormClass = _select_norm_class(config)
        self.norm = NormClass(config.hidden_size, eps=config.norm_eps)

        # LM head — tied with embeddings
        if config.tie_word_embeddings:
            self.lm_head = None  # Use embed_tokens.weight
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Fused CE when Liger is available (used when logits already materialized, e.g. eval with labels)
        if self._use_liger:
            self.ce_loss = LigerCrossEntropyLoss(
                ignore_index=-100,
                lse_square_scale=config.z_loss_weight,
                return_z_loss=True,  # always returns CrossEntropyOutput; z_loss=0 when weight=0
            )
        else:
            self.ce_loss = None

        # Fused linear CE: skips logit materialization entirely (training-only)
        if self._use_liger:
            self.fused_linear_ce_loss = EagerFusedLinearCrossEntropyLoss(
                ignore_index=-100,
                lse_square_scale=config.z_loss_weight,
                return_z_loss=True,  # always returns CrossEntropyOutput; z_loss=0 when weight=0
                accum_dtype=torch.float32,  # match autocast mixed-precision accumulation
            )
        else:
            self.fused_linear_ce_loss = None

        # Block AttnRes: final output aggregation query + norm
        # Always use custom RMSNorm for AttnRes norms (see _select_norm_class).
        if config.attn_res:
            self.final_res_query = nn.Parameter(torch.zeros(config.hidden_size))
            self.final_res_norm = RMSNorm(config.hidden_size, eps=config.norm_eps,
                                          eps_fp64_compat=config.attnres_eps_fp64_compat)
            if config.attn_res_energy_steps > 0:
                self.final_res_energy_sigma = nn.Parameter(torch.zeros(config.attn_res_energy_rank))
                # The shared projection U (D x r). Drawn from its own generator, so the global RNG stream (and with it
                # every other weight's init) is the same as without energy routing.
                g = torch.Generator().manual_seed(20261118)
                self.attn_res_energy_U = nn.Parameter(
                    torch.randn(config.hidden_size, config.attn_res_energy_rank, generator=g)
                    / math.sqrt(config.hidden_size))
                # Saved with the weights, so a checkpoint says how many steps it was trained with.
                self.register_buffer("attn_res_energy_steps_buf",
                                     torch.tensor(config.attn_res_energy_steps, dtype=torch.int64))
                if config.attn_res_energy_damped:   # absent otherwise, so undamped state dicts keep their keys
                    self.register_buffer("attn_res_energy_damped_buf", torch.tensor(1, dtype=torch.int64))
            # Precompute block boundaries — explicit list or derived from n_blocks
            self._attn_res_boundary_set = frozenset(resolved_boundaries(
                config.num_layers, config.attn_res_boundaries, config.attn_res_n_blocks))
            # Max sources = number of committed blocks + 1 (partial)
            self._attn_res_max_sources = len(self._attn_res_boundary_set) + 1
            # Precompute validity masks for each routing call:
            # 2 per layer (pre-attention, pre-MLP) + 1 final = 2*num_layers + 1
            # Each mask is (max_sources,) bool — True for active slots.
            masks = torch.zeros(2 * config.num_layers + 1, self._attn_res_max_sources, dtype=torch.bool)
            n_committed = 0
            for i in range(config.num_layers):
                # Pre-attention: n_committed committed + 1 partial
                masks[2 * i, :n_committed + 1] = True
                # Boundary happens between pre-attention and pre-MLP
                if i in self._attn_res_boundary_set:
                    n_committed += 1
                # Pre-MLP: possibly one more committed
                masks[2 * i + 1, :n_committed + 1] = True
            # Final aggregation
            masks[2 * config.num_layers, :n_committed + 1] = True
            self.register_buffer("_attn_res_masks", masks, persistent=False)

            self._attn_res_active_counts = [int(masks[j].sum().item()) for j in range(masks.shape[0])]

            # Precompute block ranges for block-boundary activation checkpointing
            sorted_boundaries = sorted(self._attn_res_boundary_set)
            self._attn_res_block_ranges: list[tuple[int, int]] = []
            for idx, b in enumerate(sorted_boundaries):
                end = sorted_boundaries[idx + 1] if idx + 1 < len(sorted_boundaries) else config.num_layers
                self._attn_res_block_ranges.append((b, end))

            # The first boundary layer's pre-attn routing params are never used:
            # routing is skipped when n_committed == 0 (training path), and in
            # the cached path the single-source softmax is constant 1 regardless
            # of the query. Freezing them lets DDP run without
            # find_unused_parameters=True (per-step graph traversal).
            if config.attn_res_freeze_unused:
                first_boundary_layer = self.layers[sorted_boundaries[0]]
                first_boundary_layer.attn_res_query.requires_grad_(False)
                first_boundary_layer.attn_res_norm.weight.requires_grad_(False)
                if config.attn_res_energy_steps > 0:
                    first_boundary_layer.attn_res_energy_sigma.requires_grad_(False)
            if config.attn_res_gain != "learned":
                for _query, norm in self._attn_res_query_norm_pairs():
                    norm.weight.requires_grad_(False)

        # Precompute RoPE frequencies
        rope_cos, rope_sin = precompute_rope_frequencies(
            config.head_dim, config.max_position_embeddings, config.rope_theta,
            exact=getattr(config, "rope_table_exact", False),
        )
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        # Initialize weights
        if init_weights:
            self._init_weights()
        if config.attn_res and config.attn_res_query_norm:
            self._parametrize_routing_queries()

        # Strands: built after the init above (which would overwrite their own init) and from their own RNG stream,
        # so every other weight is the same as without strands.
        self.strand_cut = False   # True: the links write nothing (the eval-time cut)
        # block_hooks: {block start: fn(committed, partial) -> (committed, partial)}, called at an AttnRes block start
        # before anything reads the stack there: a transform of every committed block and the running partial (e.g.
        # a learned map where one model's layers meet another's). Empty = the plain forward; set, the forward takes
        # the reference routing path (no batched phase 1, no stack-gradient chain) so every read sees the new stack.
        self.block_hooks: dict[int, Any] = {}
        self.strand_delta_off = False   # True: strand batches run without their private deltas (the trunk's prior)
        # who hears whom: None = every strand hears every partner; else a (K, K) 0/1 tensor, hear[reader, source], and a
        # link's write into a reader is kept only where the reader may hear the partner that link reads
        self.strand_hear: Optional[torch.Tensor] = None
        if config.strand_k:
            from kotodama.model import strands as st
            # the CPU generator alone: torch.manual_seed would also reseed every CUDA generator, which fork_rng
            # (devices=[]) does not restore, so building the model would fix every later GPU sample
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(20261123)
                self.strand_links = nn.ModuleDict({
                    str(i): st.StrandLink(config.hidden_size, config.num_attention_heads, config.head_dim,
                                          eps=config.norm_eps, write_init=config.strand_write_init,
                                          mode=config.strand_link_mode,
                                          partners=config.strand_link_partners, k=config.strand_k)
                    for i in sorted(config.strand_link_layers)})
                k0 = config.strand_k - config.strand_k_grown      # strands whose rows live in the base tensors
                e = torch.randn(config.strand_k, config.hidden_size) * 0.02
                self.strand_embed = nn.Parameter(e[:k0].clone())
                if config.strand_k_grown:
                    self.strand_embed_grow = nn.Parameter(e[k0:].clone())
                if config.strand_role_bias:
                    r = torch.randn(len(config.strand_link_layers), config.strand_k, config.hidden_size) * 0.02
                    self.strand_role = nn.Parameter(r[:, :k0].clone())
                    if config.strand_k_grown:
                        self.strand_role_grow = nn.Parameter(r[:, k0:].clone())
                if config.strand_team:
                    self.strand_merge = st.StrandMerge(config.hidden_size, config.strand_k, eps=config.norm_eps)
                band = range(config.strand_band_start, config.strand_merge_layer or config.num_layers)
                self._strand_delta_linears = (
                    st.attach_strand_deltas(nn.ModuleList([self.layers[i] for i in band]), config.strand_k,
                                            config.strand_delta_rank,
                                            [t for t in config.strand_delta_targets.split(",") if t],
                                            grown=config.strand_k_grown)
                    if config.strand_delta_rank else [])
                if config.strand_delta_extra_rank:
                    st.attach_extra_deltas(self._strand_delta_linears, config.strand_delta_extra_rank)
            if config.strand_merge_layer and config.strand_merge_layer not in {s for s, _ in self._attn_res_block_ranges}:
                raise ValueError(f"strand_merge_layer={config.strand_merge_layer} must be an AttnRes block start "
                                 f"({[s for s, _ in self._attn_res_block_ranges]})")
            layers = sorted(config.strand_link_layers)
            self._strand_offsets = dict(zip(layers, st.partner_offsets(len(layers), config.strand_k)))
            self._strand_site_index = {layer: n for n, layer in enumerate(layers)}
            # what each link site reads: its offset (the default wiring) or its partner-table row
            self._strand_src: dict[int, int | tuple[int, ...]] = (
                dict(self._strand_offsets) if config.strand_partners is None else
                {layer: tuple(int(x) for x in config.strand_partners[n]) for n, layer in enumerate(layers)})
        if config.strand_k and config.strand_band_feedback:
            self.band_feedback_fusion = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            nn.init.zeros_(self.band_feedback_fusion.weight)   # every other weight unchanged; zero = no feedback
        self._band_end_state: Optional[torch.Tensor] = None
        if config.latent_feedback:
            self.feedback_fusion = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
            nn.init.zeros_(self.feedback_fusion.weight)   # built after the init above: every other weight unchanged

    def _apply(self, fn, recurse: bool = True):  # type: ignore[override]
        if getattr(self.config, "rope_table_exact", False):
            exact = (self.rope_cos.float().clone(), self.rope_sin.float().clone())  # before fn can round them
            super()._apply(fn, recurse)
            self.rope_cos = exact[0].to(self.rope_cos.device)
            self.rope_sin = exact[1].to(self.rope_sin.device)
            return self
        super()._apply(fn, recurse)
        if getattr(self.config, "rope_fp32", False) and self.rope_cos.dtype != torch.float32:
            self.rope_cos = self.rope_cos.float()
            self.rope_sin = self.rope_sin.float()
        return self

    def _init_weights(self) -> None:
        """Standard Llama initialization. External modules (ffn_module / attn_module) keep their own init: the pass
        skips them, so a model without them draws exactly as before."""
        std = 0.02
        external = {id(sub) for layer in self.layers for m in (layer.attn, layer.ffn)
                    if not isinstance(m, (GQAttention, SwiGLUFFN)) for sub in m.modules()}
        for module in self.modules():
            if id(module) in external:
                continue
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

        # Scale down residual projections (o_proj, down_proj) by 1/sqrt(2*num_layers)
        residual_scale = 1.0 / math.sqrt(2 * self.config.num_layers)
        for layer in self.layers:
            if isinstance(layer.attn, GQAttention):
                nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=std * residual_scale)
            if isinstance(layer.ffn, SwiGLUFFN):
                nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=std * residual_scale)

    def get_lm_head_weight(self) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head.weight
        return self.embed_tokens.weight

    def strand_embed_all(self) -> torch.Tensor:
        """The strand embedding (K, D) over all strands (base rows, then the grown strands' rows)."""
        if getattr(self, "strand_embed_grow", None) is None:
            return self.strand_embed
        return torch.cat([self.strand_embed, self.strand_embed_grow], 0)

    def strand_role_all(self) -> torch.Tensor:
        """The role vectors (sites, K, D) over all strands."""
        if getattr(self, "strand_role_grow", None) is None:
            return self.strand_role
        return torch.cat([self.strand_role, self.strand_role_grow], 1)

    def compile_regions(self, scope: str = "sublayer", **compile_kwargs: Any) -> None:
        """Regional compile: torch.compile per layer piece in place of the whole model.

        ``scope="sublayer"``: each layer's attn_sublayer / mlp_sublayer. One compiled function per sublayer kind is
        bound to every layer, so dynamo traces each once (parameters are graph inputs) and every effective position —
        looped repeats included — reuses it; routing, embedding and the loss head run eagerly between regions.
        ``scope="layer"``: TransformerBlock.routed_layer, the whole layer with both of its routes, so per layer one
        region runs instead of two regions and two eager routes. The committed stack's depth differs per block, so
        each (committed-block count, boundary) pair gets its own compiled copy of the function (a separate code
        object, hence its own dynamo cache): at most 2 x n_blocks graphs, whatever the depth. Not with the batched
        Phase 1 or the stack-gradient chain (those keep the per-sublayer routing).
        With strands, each link step between layers is compiled too (kotodama.model.strands.link_write).
        Same math as whole-model compile up to fusion boundaries. Train mode only: in eval mode the layers run
        eagerly, as eval forwards on the unwrapped module do under whole-model compile (in-loop evals, monitors).
        AttnRes path only (the non-AttnRes path calls TransformerBlock.forward)."""
        if not self.config.attn_res:
            raise ValueError("compile_regions covers the AttnRes forward only; use torch.compile(model)")
        if scope not in COMPILE_REGION_SCOPES:
            raise ValueError(f"compile_regions scope={scope!r}; expected one of {COMPILE_REGION_SCOPES}")
        if scope == "layer":
            if _BATCH_PHASE1 or _STACK_GRAD_CHAIN:
                raise ValueError("compile_regions(scope='layer') routes per sublayer: unset KOTODAMA_BATCH_P1 / "
                                 "the stack-gradient chain, or use scope='sublayer'")
            compiled: dict[tuple[int, bool], Callable] = {}

            def layer_region(n_committed: int, boundary: bool) -> Callable:
                key = (n_committed, boundary)
                if key not in compiled:
                    eager = TransformerBlock.routed_layer
                    name = f"routed_layer_c{n_committed}{'_boundary' if boundary else ''}"
                    clone = types.FunctionType(eager.__code__.replace(co_name=name, co_qualname=name),
                                               eager.__globals__, name, eager.__defaults__, eager.__closure__)
                    compiled[key] = torch.compile(clone, **compile_kwargs)
                return compiled[key]

            self._layer_region = layer_region
            if self.config.strand_k:
                # the strand links run between layers: one compiled link step (state sum, link, add; flex inside)
                from kotodama.model import strands as st
                self._strand_link_fn = torch.compile(st.link_write, **compile_kwargs)
            return
        eager_attn, eager_mlp = TransformerBlock.attn_sublayer, TransformerBlock.mlp_sublayer
        compiled_attn = torch.compile(eager_attn, **compile_kwargs)
        compiled_mlp = torch.compile(eager_mlp, **compile_kwargs)

        def attn_sublayer(blk: TransformerBlock, *args: Any, **kwargs: Any) -> torch.Tensor:
            return (compiled_attn if blk.training else eager_attn)(blk, *args, **kwargs)

        def mlp_sublayer(blk: TransformerBlock, *args: Any, **kwargs: Any) -> torch.Tensor:
            return (compiled_mlp if blk.training else eager_mlp)(blk, *args, **kwargs)

        for lyr in self.layers:
            lyr.attn_sublayer = types.MethodType(attn_sublayer, lyr)
            lyr.mlp_sublayer = types.MethodType(mlp_sublayer, lyr)

    @staticmethod
    def _route_static(
        buf: torch.Tensor,
        query: torch.Tensor,
        norm: nn.Module,
        active_mask: torch.Tensor,
        num_active: int = 0,
        energy: Optional[tuple] = None,
    ) -> torch.Tensor:
        """Compute Block Attention Residual routing with fixed-shape masked softmax.

        ``energy`` = (U, sigma, steps, impl, cache, damped) (KotodamaModel._energy_for) routes the site with energy
        routing (kotodama.model.energy_route) instead.

        All tensor shapes are static (determined by max_sources at init), enabling
        torch.compile to trace a single graph without breaks.

        When Triton is available (CUDA), uses fused Phase 1 kernel from
        flash-attention-residuals. Falls back to PyTorch on CPU.

        Args:
            buf: (max_S, B, T, D) padded source buffer (inactive slots are zero)
            query: (D,) learned pseudo-query
            norm: RMSNorm for keys (per-layer, NOT shared)
            active_mask: (max_S,) bool — True for active slots
            num_active: number of active sources (avoids .sum() on mask at runtime)
        Returns:
            h: (B, T, D) attended mixture of active sources
        """
        qw = query * norm.weight  # (D,)
        eps = norm.eps

        if energy is not None:
            from kotodama.model import energy_route as er
            U, sigma, steps, _impl, _cache, damped = energy     # the padded-buffer path stays on PyTorch
            return er.route_energy(buf, qw, norm.weight, eps, U, sigma, steps, active_mask=active_mask,
                                   damped=damped)[0]

        if buf.is_cuda and _TRITON_ATTN_RES_AVAILABLE:
            from .flash_attn_res.ops.phase_1 import phase_1_batched_attention_triton_op
            out, _lse = phase_1_batched_attention_triton_op(
                buf, qw.unsqueeze(0), eps, num_active=num_active or int(active_mask.sum().item()),
                eps_fp64_compat=getattr(norm, "eps_fp64_compat", None),
            )
            return out[0]

        rsqrt = torch.rsqrt(buf.pow(2).mean(-1) + eps)  # (max_S, B, T)
        logits = (buf * qw).sum(-1) * rsqrt  # (max_S, B, T)
        logits = logits.masked_fill(~active_mask.view(-1, 1, 1), float("-inf"))
        weights = F.softmax(logits, dim=0)  # (max_S, B, T)
        return (weights.unsqueeze(-1) * buf).sum(0)  # (B, T, D)

    def _block_attn_res_from_list(
        self,
        sources: list[torch.Tensor],
        query: torch.Tensor,
        norm: nn.Module,
    ) -> torch.Tensor:
        """Compat shim: wraps _route_static for scripts that pass a variable-length list.

        Not used in the training forward pass (which uses _route_static directly).
        """
        max_s = self._attn_res_max_sources
        zero = torch.zeros_like(sources[0])
        padded = list(sources)
        while len(padded) < max_s:
            padded.append(zero)
        buf = torch.stack(padded, dim=0)
        active_mask = torch.zeros(max_s, dtype=torch.bool, device=buf.device)
        active_mask[:len(sources)] = True
        return self._route_static(buf, query, norm, active_mask)

    @staticmethod
    def _route_p12(
        committed_stack: Optional[torch.Tensor],
        n_committed: int,
        partial: torch.Tensor,
        query: torch.Tensor,
        norm: nn.Module,
        link: Optional[torch.Tensor] = None,
        energy: Optional[tuple] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Route using Phase 1 (inter-block attention) + Phase 2 (online merge).

        ``energy`` = (U, sigma, steps, impl, cache, damped) routes the site with energy routing
        (kotodama.model.energy_route), in PyTorch:
        the fused kernels return only the mixture, not the per-source weights the iteration needs.

        Eliminates _pad_and_stack entirely. Phase 1 attends over committed blocks,
        Phase 2 merges the result with the current partial via online softmax.
        Falls back to PyTorch when Triton is unavailable.

        ``link`` (stack-gradient chain, _STACK_GRAD_CHAIN): the previous route's link on this stack, or the stack
        itself for its first route; the new link is returned. None = the unchained op. Returns (h, link).
        """
        if n_committed == 0:
            return partial, link

        qw = query * norm.weight
        eps = norm.eps

        if energy is not None:
            U, sigma, steps, impl, cache, damped = energy
            if impl != "torch":
                from kotodama.model import energy_fused as ef
                if cache is not None:   # (this site's committed [P | ℓ], the block's committed-gradient accumulator)
                    return ef.route_energy_cached(committed_stack[:n_committed], partial, cache[0], cache[1], qw,
                                                  norm.weight, eps, U, sigma, steps, damped), link
                return ef.route_energy_split_fused(committed_stack[:n_committed], partial, qw, norm.weight, eps,
                                                   U, sigma, steps, damped), link
            from kotodama.model import energy_route as er
            return er.route_energy_split(committed_stack[:n_committed], partial, qw, norm.weight, eps,
                                         U, sigma, steps, damped), link

        if committed_stack is not None and committed_stack.is_cuda and _TRITON_ATTN_RES_AVAILABLE:
            # NOTE: use the module-level op bindings (imported at line ~60).
            # A runtime relative re-import here resolves through sys.modules
            # and breaks when an embedding process has purged/replaced the
            # package in sys.modules (e.g. to import it from another source tree).
            compat = getattr(norm, "eps_fp64_compat", None)
            if link is not None:
                p1_out, p1_lse, link = phase_1_route_chained(committed_stack, qw.unsqueeze(0), eps, link, compat)
            else:
                p1_out, p1_lse = phase_1_batched_attention_triton_op(
                    committed_stack, qw.unsqueeze(0), eps, num_active=n_committed, eps_fp64_compat=compat)
            return phase_2_online_softmax_merge_triton_op(
                partial, qw, p1_out[0], p1_lse[0], eps, compat), link

        # PyTorch fallback
        rsqrt_c = torch.rsqrt(committed_stack.pow(2).mean(-1) + eps)
        logits_c = (committed_stack * qw).sum(-1) * rsqrt_c
        rsqrt_p = torch.rsqrt(partial.pow(2).mean(-1, keepdim=True) + eps)
        logit_p = ((partial * qw).sum(-1, keepdim=True) * rsqrt_p).squeeze(-1)
        all_logits = torch.cat([logits_c, logit_p.unsqueeze(0)], dim=0)
        weights = F.softmax(all_logits, dim=0)
        all_sources = torch.cat([committed_stack, partial.unsqueeze(0)], dim=0)
        return (weights.unsqueeze(-1) * all_sources).sum(0), link

    def _collect_block_queries(
        self,
        block_idx: int,
        block_start: int,
        block_end: int,
    ) -> list[torch.Tensor]:
        """Collect all pre-weighted queries (query * norm.weight) for one block.

        Returns queries in routing order:
          [boundary_pre_mlp, inner_pre_attn, inner_pre_mlp, ..., next_boundary_pre_attn_or_final]
        """
        qws: list[torch.Tensor] = []
        lyr_b = self.layers[block_start]
        qws.append(lyr_b.mlp_res_query * lyr_b.mlp_res_norm.weight)
        for i in range(block_start + 1, block_end):
            lyr = self.layers[i]
            qws.append(lyr.attn_res_query * lyr.attn_res_norm.weight)
            qws.append(lyr.mlp_res_query * lyr.mlp_res_norm.weight)
        if block_idx + 1 < len(self._attn_res_block_ranges):
            nb = self._attn_res_block_ranges[block_idx + 1][0]
            qws.append(self.layers[nb].attn_res_query * self.layers[nb].attn_res_norm.weight)
        else:
            qws.append(self.final_res_query * self.final_res_norm.weight)
        return qws

    @property
    def _energy_on(self) -> bool:
        return self.config.attn_res and self.config.attn_res_energy_steps > 0

    def _energy_for(self, owner: nn.Module, kind: str,
                    cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None) -> Optional[tuple]:
        """(U, sigma, steps, impl, cache, damped) for one routing site (kind: attn | mlp | final), or None without energy
        routing. impl = config.attn_res_energy_impl: the committed/partial split runs fused unless "torch" (and
        supported). cache = (the site's committed [P | ℓ], the block's committed-gradient accumulator) from
        _energy_block_caches, or None."""
        if not self._energy_on:
            return None
        return (self.attn_res_energy_U, getattr(owner, f"{kind}_res_energy_sigma"), self.config.attn_res_energy_steps,
                self.config.attn_res_energy_impl, cache, self.config.attn_res_energy_damped)

    def _energy_block_caches(self, committed_stack: torch.Tensor, block_idx: int, block_start: int,
                             block_end: int) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
        """(committed [P | ℓ], the block's committed-gradient accumulator) for every energy site routed over this
        block's committed stack, from one energy_fused.energy_block_terms call, keyed (layer index, kind); the final
        site is (-1, "final"). The sites are the boundary layer's pre-MLP, both routes of the block's other layers,
        then the next block's boundary pre-attention (or the final route). Empty when the fused kernels don't support
        the shape."""
        from kotodama.model import energy_fused as ef

        U = self.attn_res_energy_U
        if not ef.fused_supported(committed_stack, committed_stack[0], U, self.config.attn_res_energy_steps):
            return {}
        sites: list[tuple[tuple[int, str], nn.Module, str]] = [((block_start, "mlp"), self.layers[block_start], "mlp")]
        for i in range(block_start + 1, block_end):
            sites += [((i, "attn"), self.layers[i], "attn"), ((i, "mlp"), self.layers[i], "mlp")]
        if block_idx + 1 < len(self._attn_res_block_ranges):
            nb = self._attn_res_block_ranges[block_idx + 1][0]
            sites.append(((nb, "attn"), self.layers[nb], "attn"))
        else:
            sites.append(((-1, "final"), self, "final"))
        norms = [getattr(owner, f"{kind}_res_norm") for _key, owner, kind in sites]
        qws = [getattr(owner, f"{kind}_res_query") * nm.weight for (_key, owner, kind), nm in zip(sites, norms)]
        caches, dacc = ef.energy_block_terms(committed_stack, [nm.weight for nm in norms], qws, U, norms[0].eps)
        return {key: (c, dacc) for (key, _owner, _kind), c in zip(sites, caches)}

    def _energy_capture(self, owner: nn.Module, kind: str, site: Any) -> dict[str, Any]:
        """kwargs for _compute_routing_alphas at one site: energy-aware weights, and the TV log when
        ``self._energy_tv`` is a list (set it to [] before an eval forward to collect it)."""
        if not self._energy_on:
            return {}
        U, sigma, steps, _impl, _cache, damped = self._energy_for(owner, kind)
        return {"energy": (U, sigma, steps, getattr(owner, f"{kind}_res_norm").weight, damped),
                "tv_sink": getattr(self, "_energy_tv", None), "site": site}

    def _forward_attn_res(
        self,
        embed: torch.Tensor,
        mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        block_mask=None,
        strand: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        pre_norm: bool = False,
        strand_merge_mid: bool = False,
        band_feedback: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass with Block Attention Residuals using Phase 1 + Phase 2. ``band_feedback`` (B*K, S, D): the
        previous pass's band-end states (strand_band_feedback), fed in at the band's first layer, shifted one position;
        every strand batch also leaves its band-end states, detached, in ``self._band_end_state``. ``pre_norm``: return the final AttnRes
        output before the final norm (latent feedback reads it). ``strand_merge_mid`` (a strand batch with
        ``strand_merge_layer``): merge the K strands at that layer and return (B, S, D); the merge weights are left in
        ``self._last_strand_merge_w``.

        When Triton is available, Phase 1 calls are batched per block — all
        queries sharing the same committed_stack are processed in one kernel
        launch (6 launches instead of 57).  Phase 2 (online sigmoid merge)
        runs per routing call as the partial evolves.

        With AC, attention and MLP are individually checkpointed.  Routing
        stays in the main graph (cheap, small outputs).
        """
        use_ac = self.config.activation_checkpointing and self.training
        rope_cos = self.rope_cos
        rope_sin = self.rope_sin
        if position_ids is not None:
            # Gather per-token RoPE tables ONCE per forward. Attention paths
            # detect the pre-gathered (B, S, D) shape and skip their own gather
            # — otherwise it would run per layer AND again inside every AC
            # region's recompute during backward.
            rope_cos = rope_cos[position_ids]
            rope_sin = rope_sin[position_ids]
        block_ranges = self._attn_res_block_ranges
        hooks = self.block_hooks
        if hooks:
            bad = sorted(set(hooks) - {r[0] for r in self._attn_res_block_ranges})
            if bad:
                raise ValueError(f"block_hooks at {bad}: hooks sit at AttnRes block starts only")
            if self._energy_on and self.training:
                # training caches every block's energy terms ahead of its routes; at eval each route reads the stack
                raise NotImplementedError("block_hooks with energy routing in training")
        compat = self.config.attnres_eps_fp64_compat
        batch_p1 = (_TRITON_ATTN_RES_AVAILABLE and _BATCH_PHASE1 and embed.is_cuda and not self._energy_on
                    and not hooks)
        chain = (_TRITON_ATTN_RES_AVAILABLE and _STACK_GRAD_CHAIN and embed.is_cuda and not batch_p1
                 and not self._energy_on and not hooks)
        stack_link: Optional[torch.Tensor] = None
        # per-block energy terms ("fused_block"): every site's committed [P | ℓ], keyed (layer, kind), for the
        # current committed stack (the next boundary's pre-attention reads the previous block's)
        energy_block = (self._energy_on and self.config.attn_res_energy_impl == "fused_block" and self.training
                        and embed.is_cuda and not torch.compiler.is_compiling())
        ecache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

        committed: list[torch.Tensor] = []
        committed_stack: Optional[torch.Tensor] = None
        partial = embed
        eps = self.config.norm_eps
        capture_routing = not self.training
        intermediate_alphas: list[tuple[int, str, torch.Tensor]] = []

        links = strand is not None and not self.strand_cut
        roles = strand is not None and self.config.strand_role_bias
        strand_masks: dict[Any, Any] = {}   # partner offset (or "all", the joint link) -> flex BlockMask, built once per forward
        band_start = self.config.strand_band_start if strand is not None else 0
        merge_at = self.config.strand_merge_layer if (strand is not None and strand_merge_mid) else 0
        if strand_merge_mid and not merge_at:
            raise ValueError("strand_merge_mid needs a strand batch and strand_merge_layer")
        if merge_at and (batch_p1 or chain):
            raise NotImplementedError("the mid-stack strand merge runs on the _route_p12 path only")

        def band_embed(part: torch.Tensor, stack: Optional[torch.Tensor] = None) -> torch.Tensor:
            # The strand embedding enters at the band's first layer (at the input when the band starts at 0).
            k = self.config.strand_k
            e = self.strand_embed_all().to(part.dtype).repeat(part.shape[0] // k, 1)[:, None, :]
            if self.config.strand_band_embed_scale == "state":
                state = part if stack is None else stack.sum(0) + part
                e = e * state.float().pow(2).mean(-1, keepdim=True).sqrt().detach().to(part.dtype)
            part = part + e
            if band_feedback is not None:
                # position t reads its own strand's band-end state at t-1 (nothing at the first position)
                fed = self.band_feedback_fusion(F.rms_norm(band_feedback, (band_feedback.shape[-1],),
                                                           eps=self.config.norm_eps)).to(part.dtype)
                part = part + torch.cat([torch.zeros_like(fed[:, :1]), fed[:, :-1]], dim=1)
            return part

        def strand_write(i: int, stack: Optional[torch.Tensor], part: torch.Tensor) -> torch.Tensor:
            # The link after layer i reads the residual state (committed blocks + the running partial) and adds its
            # write to the partial, so later routing sees it as part of this block's output.
            from kotodama.model import strands as st
            k, off = self.config.strand_k, self._strand_src[i]
            ticks, valid = strand
            if self.config.strand_link_partners == "all":
                # the joint link reads every partner; hearing masks keys inside it (one block mask for every site)
                link = self.strand_links[str(i)]
                link.hear = self.strand_hear
                bm = None
                if ticks.is_cuda:
                    if "all" not in strand_masks:
                        strand_masks["all"] = st.joint_block_mask(ticks, valid, k, self.strand_hear)
                    bm = strand_masks["all"]
                fn = getattr(self, "_strand_link_fn", None) if self.training else None
                return (fn or st.link_write)(link, stack, part, ticks, valid, k, off, bm)
            bm = None
            if ticks.is_cuda:
                if off not in strand_masks:
                    strand_masks[off] = st.flex_block_mask(ticks, st.partner_rows(ticks, k, off),
                                                           st.partner_rows(valid, k, off))
                bm = strand_masks[off]
            fn = getattr(self, "_strand_link_fn", None) if self.training else None
            new = (fn or st.link_write)(self.strand_links[str(i)], stack, part, ticks, valid, k, off, bm)
            src = [(j + off) % k for j in range(k)] if isinstance(off, int) else list(off)
            if self.strand_hear is None and min(src) >= 0:
                return new
            keep = torch.tensor([float(s_ >= 0) for s_ in src], device=part.device, dtype=part.dtype)
            if self.strand_hear is not None:
                reader = torch.arange(k, device=part.device)
                srcs = torch.tensor([max(s_, 0) for s_ in src], device=part.device)
                keep = keep * self.strand_hear.to(part.device, part.dtype)[reader, srcs]          # (K,)
            keep = keep.repeat(part.shape[0] // k)[:, None, None]
            return part + (new - part) * keep

        def strand_site(i: int, stack: Optional[torch.Tensor], part: torch.Tensor) -> torch.Tensor:
            # After layer i (a link layer): the strand's role vector, then the link's write.
            if roles:
                role = self.strand_role_all()[self._strand_site_index[i]].to(part.dtype)
                part = part + role.repeat(part.shape[0] // self.config.strand_k, 1)[:, None, :]
            return strand_write(i, stack, part) if links else part

        prev_bnd_p1_out: Optional[torch.Tensor] = None
        prev_bnd_p1_lse: Optional[torch.Tensor] = None
        prev_bnd_qw: Optional[torch.Tensor] = None

        p1_outs: Optional[torch.Tensor] = None
        p1_lses: Optional[torch.Tensor] = None
        qws: list[torch.Tensor] = []
        qi = 0

        band_end_at = self.config.strand_merge_layer if (strand is not None and self.config.strand_band_feedback) else 0
        for block_idx, (block_start, block_end) in enumerate(block_ranges):
            if hooks and block_start in hooks:
                committed, partial = hooks[block_start](list(committed), partial)
                committed_stack = torch.stack(committed, dim=0) if committed else None
            if band_end_at and block_start == band_end_at:
                # each strand's own residual state at the band's end (before any merge): what band feedback carries
                self._band_end_state = (torch.stack(committed, 0).sum(0) + partial if committed else partial).detach()
            if merge_at and block_start == merge_at:
                # The diamond's top choke point: one StrandMerge weight per (episode, position, strand), read from
                # the strands' residual sums and applied to every committed block and to the partial, so the
                # remaining layers see one AttnRes state per episode.
                k = self.config.strand_k
                _, w = self.strand_merge(torch.stack(committed, 0).sum(0) + partial if committed else partial)
                self._last_strand_merge_w = w

                def _merge(t: torch.Tensor) -> torch.Tensor:
                    return self.strand_merge.combine(w, t)     # over strand_merge.present (None = all)
                committed = [_merge(c) for c in committed]
                partial = _merge(partial)
                committed_stack = torch.stack(committed, dim=0) if committed else None
                embed = embed.view(-1, k, *embed.shape[1:])[:, 0]     # shape template for later zeros_like
                strand, links, roles = None, False, False
            if band_start and block_start == band_start:
                partial = band_embed(partial, committed_stack)
            n_committed = len(committed)

            # ── Boundary layer pre-attention routing ──────────────────
            # Uses the PREVIOUS block's committed state.
            if n_committed == 0:
                h_attn = partial
            elif batch_p1:
                h_attn = phase_2_online_softmax_merge_triton_op(
                    partial, prev_bnd_qw, prev_bnd_p1_out, prev_bnd_p1_lse, eps, compat)
            else:
                h_attn, stack_link = self._route_p12(
                    committed_stack, n_committed, partial,
                    self.layers[block_start].attn_res_query,
                    self.layers[block_start].attn_res_norm, stack_link,
                    energy=self._energy_for(self.layers[block_start], "attn", ecache.get((block_start, "attn"))))
            if capture_routing and n_committed > 0:
                qw = self.layers[block_start].attn_res_query * self.layers[block_start].attn_res_norm.weight
                intermediate_alphas.append((block_start, "pre_attn",
                    _compute_routing_alphas(committed_stack, n_committed, partial, qw, eps,
                                            **self._energy_capture(self.layers[block_start], "attn",
                                                                   (block_start, "pre_attn")))))

            # ── Commit at boundary ────────────────────────────────────
            committed.append(partial)
            partial = torch.zeros_like(embed)
            committed_stack = torch.stack(committed, dim=0)
            n_committed = len(committed)
            stack_link = committed_stack if chain else None
            if energy_block:
                ecache = self._energy_block_caches(committed_stack, block_idx, block_start, block_end)

            # ── Batch Phase 1 for all queries in this block ───────────
            if batch_p1:
                qws = self._collect_block_queries(block_idx, block_start, block_end)
                query_stack = torch.stack(qws, dim=0)
                nq = len(qws)
                if nq <= _P1_MAX_BATCH:
                    p1_outs, p1_lses = phase_1_batched_attention_triton_op(
                        committed_stack, query_stack, eps, num_active=n_committed, eps_fp64_compat=compat)
                else:
                    p1_out_chunks: list[torch.Tensor] = []
                    p1_lse_chunks: list[torch.Tensor] = []
                    for s in range(0, nq, _P1_MAX_BATCH):
                        chunk_out, chunk_lse = phase_1_batched_attention_triton_op(
                            committed_stack, query_stack[s:s + _P1_MAX_BATCH],
                            eps, num_active=n_committed, eps_fp64_compat=compat)
                        p1_out_chunks.append(chunk_out)
                        p1_lse_chunks.append(chunk_lse)
                    p1_outs = torch.cat(p1_out_chunks, dim=0)
                    p1_lses = torch.cat(p1_lse_chunks, dim=0)
                qi = 0

            # ── Process all layers in this block ──────────────────────
            layer_region = getattr(self, "_layer_region", None) if self.training else None
            for i in range(block_start, block_end):
                lyr = self.layers[i]
                if (links or roles) and i != block_start and (i - 1) in self._strand_offsets:
                    partial = strand_site(i - 1, committed_stack, partial)
                if band_start and i == band_start and i != block_start:
                    partial = band_embed(partial, committed_stack)

                if layer_region is not None:
                    # compile_regions(scope="layer"): the layer and both of its routes in one compiled region.
                    region = layer_region(n_committed, i == block_start)
                    args = (lyr, committed_stack, partial, h_attn if i == block_start else None, rope_cos, rope_sin,
                            mask, position_ids, cu_seqlens, max_seqlen, block_mask)
                    # Energy tuples go by keyword: FSDP2's wrapper passes keywords straight to the region, outside
                    # its pre-forward input cast.
                    kw = {"energy_attn": self._energy_for(lyr, "attn", ecache.get((i, "attn"))),
                          "energy_mlp": self._energy_for(lyr, "mlp", ecache.get((i, "mlp")))}
                    if use_ac:
                        partial = torch_checkpoint(region, *args, **kw, use_reentrant=False, preserve_rng_state=False)
                    else:
                        partial = region(*args, **kw)
                    continue

                # Pre-attention routing (boundary layer already routed above)
                if i != block_start:
                    if batch_p1:
                        h_attn = phase_2_online_softmax_merge_triton_op(
                            partial, qws[qi], p1_outs[qi], p1_lses[qi], eps, compat)
                        qi += 1
                    else:
                        h_attn, stack_link = self._route_p12(
                            committed_stack, n_committed, partial,
                            lyr.attn_res_query, lyr.attn_res_norm, stack_link,
                            energy=self._energy_for(lyr, "attn", ecache.get((i, "attn"))))
                    if capture_routing:
                        qw = lyr.attn_res_query * lyr.attn_res_norm.weight
                        intermediate_alphas.append((i, "pre_attn",
                            _compute_routing_alphas(committed_stack, n_committed, partial, qw, eps,
                                                    **self._energy_capture(lyr, "attn", (i, "pre_attn")))))

                # Attention
                if use_ac:
                    partial = torch_checkpoint(
                        lyr.attn_sublayer, h_attn, partial, rope_cos, rope_sin, mask,
                        position_ids, cu_seqlens, max_seqlen, block_mask,
                        use_reentrant=False, preserve_rng_state=False)
                else:
                    partial = lyr.attn_sublayer(
                        h_attn, partial, rope_cos, rope_sin, mask,
                        position_ids, cu_seqlens, max_seqlen, block_mask)

                # Pre-MLP routing
                if batch_p1:
                    h_mlp = phase_2_online_softmax_merge_triton_op(
                        partial, qws[qi], p1_outs[qi], p1_lses[qi], eps, compat)
                    qi += 1
                else:
                    h_mlp, stack_link = self._route_p12(
                        committed_stack, n_committed, partial,
                        lyr.mlp_res_query, lyr.mlp_res_norm, stack_link,
                        energy=self._energy_for(lyr, "mlp", ecache.get((i, "mlp"))))
                if capture_routing:
                    qw = lyr.mlp_res_query * lyr.mlp_res_norm.weight
                    intermediate_alphas.append((i, "pre_mlp",
                        _compute_routing_alphas(committed_stack, n_committed, partial, qw, eps,
                                                **self._energy_capture(lyr, "mlp", (i, "pre_mlp")))))

                # MLP
                if use_ac:
                    partial = torch_checkpoint(
                        lyr.mlp_sublayer, h_mlp, partial,
                        use_reentrant=False, preserve_rng_state=False)
                else:
                    partial = lyr.mlp_sublayer(h_mlp, partial)

            if (links or roles) and (block_end - 1) in self._strand_offsets:
                partial = strand_site(block_end - 1, committed_stack, partial)

            # ── Carry Phase 1 output for next boundary's pre-attn ────
            if batch_p1:
                prev_bnd_p1_out = p1_outs[qi]
                prev_bnd_p1_lse = p1_lses[qi]
                prev_bnd_qw = qws[qi]

        # ── Final routing ─────────────────────────────────────────────
        if batch_p1:
            h_final = phase_2_online_softmax_merge_triton_op(
                partial, prev_bnd_qw, prev_bnd_p1_out, prev_bnd_p1_lse, eps, compat)
        else:
            h_final, stack_link = self._route_p12(
                committed_stack, len(committed), partial,
                self.final_res_query, self.final_res_norm, stack_link,
                energy=self._energy_for(self, "final", ecache.get((-1, "final"))))

        if not self.training:
            self._last_attn_res_diagnostics = _compute_attn_res_diagnostics(
                committed, partial, self.final_res_query,
                self.final_res_norm.weight, self.config.norm_eps,
                intermediate_alphas=intermediate_alphas,
                block_ranges=block_ranges,
                keep_alpha_means=getattr(self, "_attn_res_diag_keep_alphas", False),
                energy_final=(None if not self._energy_on else
                              (*self._energy_for(self, "final")[:3], self.final_res_norm.weight,
                               self.config.attn_res_energy_damped)),
            )

        return h_final if pre_norm else self.norm(h_final)

    def _forward_feedback(self, embed: torch.Tensor, passes: int, mask: Optional[torch.Tensor],
                          position_ids: Optional[torch.Tensor], cu_seqlens: Optional[torch.Tensor],
                          max_seqlen: Optional[int], block_mask, strand) -> torch.Tensor:
        """Latent feedback over ``passes`` passes: pass 1 reads no feedback; pass p reads pass p-1's top states
        (detached) as embed_t + W rms(top_{t-1}), except at document starts. Only the last pass keeps gradients."""
        keep = None
        if position_ids is not None:
            keep = (position_ids[:, 1:] != 0).unsqueeze(-1)           # no feedback into a document's first token
        x = embed
        top: Optional[torch.Tensor] = None
        for p in range(passes):
            last = p == passes - 1
            if top is not None:
                t = top.detach()
                fed = self.feedback_fusion(F.rms_norm(t, (t.shape[-1],), eps=self.config.norm_eps))
                fed = fed[:, :-1].to(embed.dtype)
                if keep is not None:
                    fed = fed * keep
                x = torch.cat([embed[:, :1], embed[:, 1:] + fed], dim=1)
            with torch.set_grad_enabled(torch.is_grad_enabled() and last):
                top = self._forward_attn_res(x, mask, position_ids, cu_seqlens, max_seqlen, block_mask,
                                             strand=strand, pre_norm=True)
        return self.norm(top)

    def _forward_attn_res_cached(
        self,
        embed: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        past_kv: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """AttnRes forward with KV cache support for autoregressive decoding."""
        committed: list[torch.Tensor] = []
        partial = embed
        boundary_set = self._attn_res_boundary_set
        max_s = self._attn_res_max_sources
        masks = self._attn_res_masks
        active_counts = self._attn_res_active_counts
        rope_cos = self.rope_cos
        rope_sin = self.rope_sin
        zero = torch.zeros_like(embed)
        new_kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []

        def _pad_and_stack(committed: list[torch.Tensor], partial: torch.Tensor) -> torch.Tensor:
            sources = committed + [partial]
            while len(sources) < max_s:
                sources.append(zero)
            return torch.stack(sources, dim=0)

        for i, layer in enumerate(self.layers):
            buf = _pad_and_stack(committed, partial)
            h = self._route_static(buf, layer.attn_res_query, layer.attn_res_norm, masks[2 * i], int(active_counts[2 * i]),
                                   energy=self._energy_for(layer, "attn"))

            if i in boundary_set:
                committed.append(partial.clone())
                partial = zero.clone()

            layer_past = past_kv[i] if past_kv is not None else None
            attn_out, layer_kv = layer.attn(layer.attn_norm(h), rope_cos, rope_sin, mask, layer_past, use_cache=True, position_ids=position_ids)
            new_kv_list.append(layer_kv)
            partial = partial + attn_out

            buf = _pad_and_stack(committed, partial)
            h = self._route_static(buf, layer.mlp_res_query, layer.mlp_res_norm, masks[2 * i + 1], int(active_counts[2 * i + 1]),
                                   energy=self._energy_for(layer, "mlp"))

            mlp_out = layer.ffn(layer.ffn_norm(h))
            partial = partial + mlp_out

        buf = _pad_and_stack(committed, partial)
        x = self._route_static(buf, self.final_res_query, self.final_res_norm, masks[2 * self.config.num_layers], int(active_counts[2 * self.config.num_layers]),
                               energy=self._energy_for(self, "final"))
        return self.norm(x), new_kv_list

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        past_kv: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        block_mask=None,
        return_hidden: bool = False,
        strand_ticks: Optional[torch.Tensor] = None,
        strand_valid: Optional[torch.Tensor] = None,
        feedback_passes: int = 1,
        strand_merge_mid: bool = False,
    ) -> dict[str, torch.Tensor]:
        """``return_hidden``: return ``{"hidden": norm(h)}`` (B, S, D) and skip the LM head and loss — for callers
        that apply the head to a subset of positions (post-training log-probs at completion tokens only).

        ``strand_ticks`` (B*K, S) long: a strand batch (kotodama.model.strands; rows b*K + k), with ``strand_valid``
        (B*K, S) bool marking real tokens (default all). Without it the model runs as one plain strand.

        ``feedback_passes``: with ``latent_feedback``, the number of passes (1 = no feedback); earlier passes run
        without gradients.

        ``strand_merge_mid``: in a strand batch with ``strand_merge_layer`` (the diamond), merge the strands at that
        layer; outputs are then per episode (B, S, ...), labels are strand 0's rows, and ``merge_w`` (B, S, K) is
        returned."""
        x = self.embed_tokens(input_ids)
        strand = None
        if strand_ticks is not None:
            k = self.config.strand_k
            if not k:
                raise ValueError("strand_ticks given but the model has no strands (strand_k=0)")
            if use_cache or cu_seqlens is not None or not self.config.attn_res:
                raise ValueError("a strand batch runs the uncached AttnRes forward without varlen packing")
            if x.shape[0] % k:
                raise ValueError(f"strand batch of {x.shape[0]} rows is not a multiple of K={k}")
            if strand_valid is None:
                strand_valid = torch.ones_like(strand_ticks, dtype=torch.bool)
            if not self.config.strand_band_start:
                x = x + self.strand_embed_all().to(x.dtype).repeat(x.shape[0] // k, 1)[:, None, :]
            strand = (strand_ticks, strand_valid)
        if strand_merge_mid and strand is None:
            raise ValueError("strand_merge_mid needs a strand batch")
        deltas = getattr(self, "_strand_delta_linears", [])
        for lin in deltas:
            lin.strand_active = strand is not None and not self.strand_delta_off
        new_kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []

        # Packed documents on SDPA: a layer with no varlen kernel (attn_impl "sdpa", any layer on CPU, or no FA2
        # importable) keeps each document to itself through a block-causal mask built from cu_seqlens. Without FA2
        # every layer reads the mask; otherwise the varlen layers keep cu_seqlens and ignore the mask.
        if cu_seqlens is not None and (not _FA2_VARLEN_AVAILABLE or self._sdpa_reads_packed(input_ids.is_cuda)):
            from kotodama.data.dataset import build_block_causal_mask
            bsz, seq_len = input_ids.shape
            mask = build_block_causal_mask(cu_seqlens, bsz, seq_len, input_ids.device)
            if not _FA2_VARLEN_AVAILABLE:
                cu_seqlens = None  # layers will use the mask instead
                max_seqlen = None

        if self.block_hooks and (use_cache or not self.config.attn_res):
            raise NotImplementedError("block_hooks run on the uncached AttnRes forward only")
        if self.config.attn_res:
            if use_cache:
                x, new_kv_list = self._forward_attn_res_cached(x, mask, past_kv, position_ids)
            else:
                band_fb = self.config.strand_band_feedback
                if feedback_passes < 1 or (feedback_passes > 1 and not (self.config.latent_feedback or band_fb)):
                    raise ValueError(f"feedback_passes={feedback_passes} needs >= 1, and latent_feedback or "
                                     f"strand_band_feedback for > 1")
                if feedback_passes == 1 or (band_fb and strand is None):
                    # one pass (band feedback lives inside the strand band: a plain batch has none)
                    x = self._forward_attn_res(x, mask, position_ids, cu_seqlens, max_seqlen, block_mask, strand=strand,
                                               strand_merge_mid=strand_merge_mid)
                    self._band_end_state = None
                elif band_fb:
                    if self.config.latent_feedback:
                        raise NotImplementedError("latent_feedback and strand_band_feedback together")
                    fb_state: Optional[torch.Tensor] = None
                    for p_ in range(feedback_passes):
                        last = p_ == feedback_passes - 1
                        self._band_end_state = None
                        with torch.set_grad_enabled(torch.is_grad_enabled() and last):
                            out_ = self._forward_attn_res(x, mask, position_ids, cu_seqlens, max_seqlen, block_mask,
                                                          strand=strand, strand_merge_mid=strand_merge_mid,
                                                          band_feedback=fb_state)
                        fb_state = self._band_end_state
                    self._band_end_state = None       # no tensor of this forward stays on the module
                    x = out_
                else:
                    if strand_merge_mid:
                        raise NotImplementedError("strand_merge_mid with latent feedback")
                    x = self._forward_feedback(x, feedback_passes, mask, position_ids, cu_seqlens, max_seqlen,
                                               block_mask, strand)
        else:
            rope_cos = self.rope_cos
            rope_sin = self.rope_sin
            if position_ids is not None and not use_cache:
                # Gather per-token RoPE tables once (see _forward_attn_res note)
                rope_cos = rope_cos[position_ids]
                rope_sin = rope_sin[position_ids]
            for i, layer in enumerate(self.layers):
                layer_past = past_kv[i] if past_kv is not None else None
                if self.config.activation_checkpointing and self.training:
                    # Positional args match TransformerBlock.forward — earlier
                    # version dropped position_ids/cu_seqlens here, silently
                    # disabling doc masking under non-AttnRes AC.
                    x = torch_checkpoint(
                        layer, x, rope_cos, rope_sin, mask,
                        None, False, position_ids, cu_seqlens, max_seqlen,
                        block_mask,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                elif use_cache:
                    x, layer_kv = layer(x, rope_cos, rope_sin, mask, layer_past, use_cache=True, position_ids=position_ids)
                    new_kv_list.append(layer_kv)
                else:
                    x = layer(x, rope_cos, rope_sin, mask, position_ids=position_ids, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, block_mask=block_mask)
            x = self.norm(x)

        output: dict[str, Any] = {}
        if strand_merge_mid:
            # handed over and dropped: a reference kept on the module would hold this forward's graph (and, after a
            # backward to a parameter subset, its saved activations) into the next step
            output["merge_w"], self._last_strand_merge_w = self._last_strand_merge_w, None
            if labels is not None:
                labels = labels.view(-1, self.config.strand_k, labels.shape[-1])[:, 0]
        if use_cache:
            output["past_kv"] = new_kv_list
        if return_hidden:
            output["hidden"] = x
            return output

        if labels is not None:
            if self.fused_linear_ce_loss is not None and self.training:
                # Fused path: skip logit materialization entirely
                # MUST use .contiguous() — slices from [:-1] / [1:] are non-contiguous
                shift_hidden = x[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                ce_out = self.fused_linear_ce_loss(
                    self.get_lm_head_weight(),                        # (V, D) — weight first!
                    shift_hidden.reshape(-1, shift_hidden.size(-1)),  # (B*(S-1), D)
                    shift_labels.reshape(-1),                         # (B*(S-1),)
                )
                output["loss"] = ce_out.loss
                output["z_loss"] = ce_out.z_loss
                # logits intentionally not populated — no consumers during training
            else:
                # Materialize logits for non-fused CE or evaluation with labels
                logits = F.linear(x, self.get_lm_head_weight())
                output["logits"] = logits

                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()

                if self.ce_loss is not None:
                    ce_out = self.ce_loss(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                    )
                    output["loss"] = ce_out.loss
                    output["z_loss"] = ce_out.z_loss
                else:
                    loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )

                    if self.config.z_loss_weight > 0:
                        # fp32, over the positions cross_entropy scores (label != -100), as Liger's CE takes it
                        log_z = torch.logsumexp(shift_logits.float(), dim=-1)
                        scored = shift_labels != -100
                        z_sq = torch.where(scored, log_z, 0.0).square().sum()
                        z_loss = self.config.z_loss_weight * z_sq / scored.sum().clamp_min(1)
                        loss = loss + z_loss
                        output["z_loss"] = z_loss

                    output["loss"] = loss
        else:
            # Inference: materialize logits
            logits = F.linear(x, self.get_lm_head_weight())
            output["logits"] = logits

        return output

    def _sdpa_reads_packed(self, is_cuda: bool) -> bool:
        """Whether some standard attention runs a packed (cu_seqlens) batch on SDPA, which needs the block-causal
        mask, rather than on a varlen kernel. External attention modules handle cu_seqlens themselves."""
        return any(isinstance(layer.attn, GQAttention) and layer.attn.varlen_kernel(is_cuda) is None
                   for layer in self.layers)

    def _attn_res_query_norm_pairs(self) -> list[tuple[nn.Parameter, nn.Module]]:
        """Every AttnRes routing site's (query, res_norm): two per layer plus the final aggregation."""
        if not self.config.attn_res:
            return []
        pairs: list[tuple[nn.Parameter, nn.Module]] = []
        for layer in self.layers:
            pairs.append((layer.attn_res_query, layer.attn_res_norm))
            pairs.append((layer.mlp_res_query, layer.mlp_res_norm))
        pairs.append((self.final_res_query, self.final_res_norm))
        return pairs

    def _routing_sites(self) -> list[tuple[nn.Module, str]]:
        """(module, attribute) of every AttnRes routing query: two per layer plus the final aggregation."""
        sites: list[tuple[nn.Module, str]] = []
        for layer in self.layers:
            sites += [(layer, "attn_res_query"), (layer, "mlp_res_query")]
        sites.append((self, "final_res_query"))
        return sites

    def _parametrize_routing_queries(self) -> None:
        """Register UnitRoutingQuery on every routing query. Directions are drawn from a generator seeded off
        torch.initial_seed(), so the global RNG (and with it every other weight's init) is the same as without the
        option. A frozen query (the first boundary's pre-attn site) keeps its temperature frozen too. Every layer
        then shares one parametrized class (_shared_parametrized_class)."""
        gen = torch.Generator().manual_seed(torch.initial_seed() + 0x5EED)
        for module, attr in self._routing_sites():
            q = getattr(module, attr)
            with torch.no_grad():
                d = torch.randn(q.shape, generator=gen, dtype=torch.float32)
                q.copy_((d / d.norm()).to(q.dtype))
            frozen = not q.requires_grad
            parametrize.register_parametrization(module, attr, UnitRoutingQuery(self.config.attn_res_query_temp_gain))
            if frozen:
                module.parametrizations[attr][0].temperature.requires_grad_(False)
        for module in {id(m): m for m, _ in self._routing_sites()}.values():
            module.__class__ = _shared_parametrized_class(module)

    def routing_temperatures(self) -> list[nn.Parameter]:
        """The UnitRoutingQuery temperatures (empty unless attn_res_query_norm)."""
        if not (self.config.attn_res and self.config.attn_res_query_norm):
            return []
        return [module.parametrizations[attr][0].temperature for module, attr in self._routing_sites()]

    @torch.no_grad()
    def fold_attn_res_gains(self) -> int:
        """Move each routing site's res_norm gain into its query: q <- q * g (rounded once, into q's dtype — the same
        product every route computes), g <- 1. Every forward is unchanged (routing only reads q * g); idempotent.
        Returns how many sites had a gain != 1."""
        changed = 0
        for query, norm in self._attn_res_query_norm_pairs():
            w = norm.weight
            if not bool((w == 1).all()):
                changed += 1
                if self.config.attn_res_query_norm:
                    raise ValueError("fold_attn_res_gains: a gain != 1 cannot fold into a unit-norm routing query")
            if not self.config.attn_res_query_norm:
                query.copy_(query * w)
            w.fill_(1.0)
        return changed

    def reinit_mlps(self) -> None:
        """Reinitialize all MLP weights. Used after NCA pre-pre-training."""
        std = 0.02
        residual_scale = 1.0 / math.sqrt(2 * self.config.num_layers)
        for layer in self.layers:
            nn.init.normal_(layer.ffn.gate_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.ffn.up_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=std * residual_scale)

    def reset_routing(self, layers: Iterable[int], final: bool = False) -> list[str]:
        """Return the listed layers' AttnRes routing params to their fresh-init values.

        Per layer: both routing points (pre-attn ``attn_res_*`` and pre-MLP
        ``mlp_res_*``) — query -> zeros (uniform weighting), key-norm gain -> ones.
        ``final`` does the same for the final readout (``final_res_*``). Used at
        the NCA -> language handoff to drop an NCA-era routing imprint while
        keeping the trained circuits. Returns the reset parameter names.
        """
        if not self.config.attn_res:
            raise ValueError("reset_routing: model has no AttnRes routing (attn_res=False)")
        idx = sorted(set(int(i) for i in layers))
        bad = [i for i in idx if not 0 <= i < self.config.num_layers]
        if bad:
            raise ValueError(f"reset_routing: layer index out of range 0..{self.config.num_layers - 1}: {bad}")
        reset: list[str] = []
        with torch.no_grad():
            for i in idx:
                layer = self.layers[i]
                for site in ("attn", "mlp"):
                    self._reset_query(layer, f"{site}_res_query")
                    getattr(layer, f"{site}_res_norm").weight.fill_(1.0)
                    reset += [f"layers.{i}.{site}_res_query", f"layers.{i}.{site}_res_norm.weight"]
            if final:
                self._reset_query(self, "final_res_query")
                self.final_res_norm.weight.fill_(1.0)
                reset += ["final_res_query", "final_res_norm.weight"]
        return reset

    def _reset_query(self, module: nn.Module, attr: str) -> None:
        """Uniform routing at one site: a zero query, or (unit-norm queries) a zero temperature."""
        if self.config.attn_res_query_norm:
            module.parametrizations[attr][0].temperature.zero_()
        else:
            getattr(module, attr).zero_()

    def reinit_embeddings(self, new_vocab_size: Optional[int] = None) -> None:
        """Reinitialize embedding layer. Used when switching from NCA to language vocab."""
        device, dtype = self.embed_tokens.weight.device, self.embed_tokens.weight.dtype
        if new_vocab_size is not None and new_vocab_size != self.config.vocab_size:
            self.config.vocab_size = new_vocab_size
            self.embed_tokens = nn.Embedding(new_vocab_size, self.config.hidden_size, device=device, dtype=dtype)
            if self.lm_head is not None:
                self.lm_head = nn.Linear(
                    self.config.hidden_size, new_vocab_size, bias=False, device=device,
                    dtype=self.lm_head.weight.dtype,
                )
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)


# Former names, kept so existing importers keep working.
LuxiaBaseModel = KotodamaModel
LuxiaModelConfig = KotodamaModelConfig
