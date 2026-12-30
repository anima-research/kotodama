"""Unified model loading for evaluation and analysis.

One loader for every eval entry point (lm-eval, Uncheatable, induction, NCA gates, post-training): a ``.pt`` /
``.pt.zst`` path, a ``kotodama.ckpt`` registry name, a published-weights directory or ``hf:REPO[@REVISION]``. It also
decides the AttnRes geometry, so callers do not restate boundaries:

  1. The checkpoint record and the caller's explicit settings must agree. Either can state the geometry.
  2. ``attn_res`` not stated: read from the weights (AttnRes query keys present or not);
  3. AttnRes on with no boundaries stated: the published weights' ``config.json``, else the preset's trained
     boundaries (``kotodama.presets.DEFAULT_BOUNDARIES``), else the legacy 7 equal blocks, with a warning.

Published weights whose ``config.json`` names a different shape than ``config_section`` are refused.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import yaml

from kotodama import ckpt, presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig, use_reference_sdp_backends

logger = logging.getLogger(__name__)


def load_model_config(
    config_path: Path | str | None = None,
    section: str = "proxy",
) -> dict[str, Any]:
    """Model architecture kwargs for KotodamaModelConfig.

    With no ``config_path``, ``section`` names a shape in ``kotodama.presets``
    (aliases like "model" -> "3b" accepted). A YAML path is still honoured for
    one-off shapes that are not presets.

    Raises:
        FileNotFoundError: If a given config file doesn't exist.
        KeyError: If the section / preset is unknown.
    """
    if config_path is None:
        return presets.shape(section)
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Model config not found: {config_path}")

    with open(config_path) as f:
        full_config = yaml.safe_load(f)

    if section not in full_config:
        available = list(full_config.keys())
        raise KeyError(
            f"Section '{section}' not found in {config_path}. "
            f"Available: {available}"
        )

    return dict(full_config[section])


def attn_res_geometry(stated: dict[str, Any] | None, state: dict[str, Any], published: dict[str, Any],
                      preset: str | None, *, record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Recorded and explicit settings agree. Missing fields come from the weights, published config and preset."""
    out = dict(stated or {})
    route = ckpt.match_routing(record or {}, stated)
    if route:
        out.update(route)
        if not any("attn_res_query" in k for k in state):
            raise ValueError("AttnRes model_record requires routing queries in the weights")
        if ("parametrizations.final_res_query.original" in state) != route["attn_res_query_norm"]:
            raise ValueError("attn_res_query_norm disagrees with the weights")
        energy = "attn_res_energy_U" in state
        if energy != bool(route["attn_res_energy_steps"]):
            raise ValueError("attn_res_energy_steps disagrees with the weights")
        if energy:
            if "attn_res_energy_steps_buf" not in state:
                raise ValueError("Missing attn_res_energy_steps_buf in the weights")
            observed = {"attn_res_energy_steps": int(state["attn_res_energy_steps_buf"]),
                        "attn_res_energy_rank": int(state["attn_res_energy_U"].shape[1]),
                        "attn_res_energy_damped": "attn_res_energy_damped_buf" in state}
            ckpt.match_routing(route, observed)
    if "attn_res" not in out:
        out["attn_res"] = any("attn_res_query" in k for k in state)
    if "attn_res_energy_U" in state and "attn_res_energy_steps" not in out:
        # An energy-routed checkpoint describes itself: steps from its saved buffer, rank from U's width.
        out["attn_res_energy_steps"] = int(state["attn_res_energy_steps_buf"])
        out["attn_res_energy_rank"] = int(state["attn_res_energy_U"].shape[1])
    if "attn_res_energy_U" in state and "attn_res_energy_damped" not in out:
        # the damped step is marked by its buffer, whether or not the caller stated the steps
        out["attn_res_energy_damped"] = "attn_res_energy_damped_buf" in state
    if out["attn_res"] and "attn_res_boundaries" not in out and "attn_res_n_blocks" not in out:
        bounds = published.get("attn_res_boundaries")
        source = "the published config"
        if bounds is None and preset is not None:
            bounds, source = presets.DEFAULT_BOUNDARIES.get(preset), f"preset {preset!r}"
        if bounds is not None:
            out["attn_res_boundaries"] = list(bounds)
            logger.info("AttnRes boundaries from %s: %s", source, list(bounds))
        else:
            out["attn_res_n_blocks"] = 7
            logger.warning("AttnRes on with no boundaries stated, published or preset: 7 equal blocks. "
                           "Pass the boundaries the model was trained with.")
    logger.info("AttnRes config: %s", out)
    return out


def load_model(
    checkpoint_path: Path | str,
    config_path: Path | str | None = None,
    config_section: str = "proxy",
    attn_res_config: dict[str, Any] | None = None,
    device: str = "cuda:0",
    meta: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> KotodamaModel:
    """Load a model from a checkpoint file.

    Handles:
    - torch.compile ``_orig_mod.`` prefix stripping
    - DDP ``module.`` prefix stripping
    - AttnRes configuration (explicit or auto-detected)
    - State dict wrapped in {"model": ...} or bare

    AttnRes geometry comes from :func:`attn_res_geometry` (recorded and stated fields, weights, published config,
    preset's trained boundaries).

    Args:
        checkpoint_path: A .pt/.pt.zst path, a kotodama.ckpt registry name, a published-weights directory or
            ``hf:REPO[@REVISION]``.
        config_path: Optional model YAML; default = kotodama.presets.
        config_section: Preset name (3b, proxy, ...) or YAML section.
        attn_res_config: AttnRes fields the caller states (attn_res, attn_res_n_blocks, attn_res_boundaries);
            any field left out is decided by :func:`attn_res_geometry`.
        device: Target device for the model.
        meta: If given, filled with the checkpoint's bookkeeping (``step``,
            ``tokens_consumed``, and ``average`` for averaged weights).
        overrides: Extra KotodamaModelConfig fields applied last, independent of
            the AttnRes handling (e.g. ``{"rope_fp32": True}`` for the ladder arms).

    Returns:
        Model in eval mode on the specified device.

    Raises:
        FileNotFoundError: If checkpoint or config doesn't exist.
        ValueError: Published weights of a different shape than ``config_section``.
    """
    published: dict[str, Any] = {}
    if ckpt.is_hf_ref(checkpoint_path) or ckpt.is_hf_layout(checkpoint_path):
        name = str(checkpoint_path)
        state = ckpt.load(checkpoint_path)
        published = dict(state.get("config") or {})
    else:
        checkpoint_path = ckpt.decompress_cached(ckpt.resolve(checkpoint_path))
        name = checkpoint_path.name
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    shape = published.get("model_size")
    if shape and config_path is None and presets.resolve(shape) != presets.resolve(config_section):
        raise ValueError(f"{name} holds a {shape!r} model; pass config_section={shape!r} "
                         f"(--config-section {shape}), not {config_section!r}")

    # Load model architecture config
    cfg = load_model_config(config_path, config_section)
    cleaned = ckpt.model_state(state)
    if meta is not None:
        wrapped = isinstance(state, dict) and "model" in state
        meta["step"] = state.get("step") if wrapped else None
        meta["tokens_consumed"] = state.get("tokens_consumed") if wrapped else None
        if wrapped and "average" in state:
            meta["average"] = state["average"]
        else:
            meta.pop("average", None)

    rec = ckpt.checked_model_record(state)
    # Preset vocab sizes are defaults. Explicit encoders must agree even on weights
    # that use the implicit default. A verified local file can replace a stale path.
    for stated in (cfg if config_path else None, attn_res_config):
        if stated and ("tokenizer" in stated or "tokenizer_sha256" in stated):
            ckpt.match_tokenizer(rec, stated)
            if rec.get("tokenizer") and stated.get("tokenizer"):
                rec = {**rec, "tokenizer": stated["tokenizer"]}
    ckpt.match_tokenizer(rec, overrides or {})
    route = ckpt.match_routing(rec, cfg)
    ckpt.match_routing(rec, overrides)
    cfg.update(attn_res_geometry(attn_res_config, cleaned, published,
                                 config_section if config_path is None else None, record=rec))
    # a checkpoint records what a preset cannot supply (training.checkpoint.model_record: pluggable modules, numerics
    # switches such as rope_fp32); applied before the model is built, as the server does
    if rec:
        cfg.update(rec)
        # Callers can pass explicit rotation settings alongside the boundary spec.
        if attn_res_config:
            cfg.update({key: attn_res_config[key] for key in ckpt.RECORDED_NUMERICS_FIELDS if key in attn_res_config})
        logger.info("Checkpoint record: %s", rec)

    if overrides:
        cfg.update(overrides)
        logger.info("Model config overrides: %s", overrides)

    # Build model — filter out YAML keys that aren't KotodamaModelConfig fields
    import dataclasses
    valid_fields = {f.name for f in dataclasses.fields(KotodamaModelConfig)}
    cfg = {k: v for k, v in cfg.items() if k in valid_fields}
    if str(device).startswith("cuda"):
        use_reference_sdp_backends()  # the server's SDPA backends, so eval tools and the server score alike
    model = KotodamaModel(KotodamaModelConfig(**cfg), init_weights=False)  # the checkpoint supplies the weights
    missing, unexpected = model.load_state_dict(cleaned, strict=False)

    if route and (missing or unexpected):
        raise ValueError(f"Parameters disagree with the recorded model: missing {missing[:6]}, "
                         f"unexpected {unexpected[:6]}")

    # Report key mismatches (filter out expected AttnRes key mismatches)
    energy_mismatch = [k for k in list(missing) + list(unexpected) if "res_energy" in k]
    if energy_mismatch:   # a router whose energy weights are dropped or invented is a different model: refuse
        raise ValueError(f"energy-routing keys do not match the model built: {energy_mismatch[:6]}")
    missing_queries = [k for k in missing if "res_query" in k]
    if missing_queries:   # routing built without its trained queries runs at their zero init: uniform over blocks
        logger.warning("AttnRes is on but the checkpoint holds no routing queries (%d missing, e.g. %s): "
                       "routing runs at its zero init. A checkpoint trained without AttnRes needs attn_res off.",
                       len(missing_queries), missing_queries[0])
    real_missing = [k for k in missing if "attn_res" not in k]
    if real_missing:
        logger.warning("Missing keys in checkpoint: %s", real_missing[:10])
    if unexpected:
        logger.warning("Unexpected keys in checkpoint: %s", unexpected[:10])

    model.eval()
    model.to(device)
    if "cuda" in str(device):
        model.bfloat16()

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(
        "Loaded model: %s (%.1fM params, device=%s, attn_res=%s)",
        name,
        param_count / 1e6,
        device,
        cfg.get("attn_res", False),
    )

    return model
