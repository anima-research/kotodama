"""Checkpoint files: load, inspect, strip, and resolve by name.

A kotodama checkpoint is a ``torch.save`` dict: ``{"model": state_dict, "step",
"tokens_consumed"}`` plus ``"optimizer"``/``"scheduler"`` for resumable training
checkpoints. The hybrid trainer uses separate ``muon_optimizer`` and
``adamw_optimizer`` entries. Files may be zstd-compressed (``.pt.zst``). The pickles contain
only torch/collections objects, so they load independent of package layout.

Published weights use the Hugging Face layout instead: a directory with
``model.safetensors`` (each tensor stored once), ``aliases.json`` (looped-depth
repeats → the core tensors they share; ``sd[alias] = sd[source]``) and
``config.json`` (shape, loop spec, AttnRes boundaries, step, tokens). ``load``
accepts such a directory, or ``hf:REPO[@REVISION]`` to fetch one from the Hub
(e.g. ``hf:LuxiaSL/kotodama-tsumugi-1b``), and returns the same dict shape.

Names: ``resolve("kotodama-3b-base-final")`` looks the name up in the registry
YAMLs — ``configs/checkpoints.yaml`` in the repo, plus every file listed in
``$KOTODAMA_CKPT_REGISTRY`` (colon-separated; a site's private models). Relative
paths resolve against ``$KOTODAMA_DATA_ROOT``.

``save_hf_layout`` writes that layout from a state dict: every tensor the model shares between keys (the loop
repeats) is stored once and named in ``aliases.json``, and the written directory is read back and compared
before it returns.

CLI:
  python -m kotodama.ckpt info   <name-or-path>
  python -m kotodama.ckpt average <out> <earliest> <next> [<later> ...]
  python -m kotodama.ckpt strip  <name-or-path> <out> [--bf16]    (<out> ending .zst is compressed)
  python -m kotodama.ckpt export <name-or-path> <out-dir> [--model_size <preset>] [--rope_fp32] [--name <name>]
  python -m kotodama.ckpt list

``export`` writes the published layout; ``huggingface-cli upload <repo> <out-dir>`` publishes it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import yaml

logger = logging.getLogger(__name__)

_REPO_REGISTRY = Path(__file__).resolve().parents[2] / "configs" / "checkpoints.yaml"


# ── registry ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Entry:
    name: str
    path: Path
    size: str = "3b"
    boundaries: str | None = "dd3b"
    hf: str | None = None
    note: str = ""


def data_root() -> Path:
    return Path(os.environ.get("KOTODAMA_DATA_ROOT", Path.cwd() / "data"))


def registry_files() -> list[Path]:
    files = [_REPO_REGISTRY]
    extra = os.environ.get("KOTODAMA_CKPT_REGISTRY", "")
    files += [Path(p) for p in extra.split(":") if p]
    return files


def registry() -> dict[str, Entry]:
    out: dict[str, Entry] = {}
    for f in registry_files():
        if not f.exists():
            if f != _REPO_REGISTRY:
                logger.warning("checkpoint registry %s not found", f)
            continue
        raw = yaml.safe_load(f.read_text()) or {}
        for name, d in raw.items():
            p = Path(d["path"])
            out[name] = Entry(
                name=name,
                path=p if p.is_absolute() else data_root() / p,
                size=d.get("size", "3b"),
                boundaries=d.get("boundaries", "dd3b"),
                hf=d.get("hf"),
                note=d.get("note", ""),
            )
    return out


def resolve(name_or_path: str | Path) -> Path:
    """A registry name or a filesystem path -> an existing checkpoint path."""
    p = Path(name_or_path)
    if p.exists():
        return p
    reg = registry()
    if str(name_or_path) in reg:
        path = reg[str(name_or_path)].path
        if not path.exists():
            raise FileNotFoundError(f"{name_or_path}: registry path {path} does not exist")
        return path
    raise FileNotFoundError(
        f"{name_or_path!r} is neither a file nor a registry name "
        f"(registries: {', '.join(map(str, registry_files()))})"
    )


# ── loading ───────────────────────────────────────────────────────────────────


HF_PREFIX = "hf:"
TOKENIZER_FILE = "tokenizer.json"
HF_FILES = ("model.safetensors", "aliases.json", "config.json", TOKENIZER_FILE)
ROUTING_EPS_FIELD = "attnres_eps_fp64_compat"
RECORDED_NUMERICS_FIELDS = ("rope_fp32", "rope_table_exact", ROUTING_EPS_FIELD)


def recorded_positions(values: dict[str, Any]) -> dict[str, int | float]:
    """Read the rotary table length and frequency base independently of the table precision."""
    out: dict[str, int | float] = {}
    if "max_position_embeddings" in values:
        size = values["max_position_embeddings"]
        if type(size) is not int or size <= 0:
            raise ValueError("max_position_embeddings must be a positive integer")
        out["max_position_embeddings"] = size
    if "rope_theta" in values:
        theta = values["rope_theta"]
        if type(theta) not in (int, float) or not math.isfinite(theta) or theta <= 0:
            raise ValueError("rope_theta must be finite and positive")
        out["rope_theta"] = theta
    return out


def recorded_numerics(values: dict[str, Any]) -> dict[str, bool]:
    """Read numerical switches. An explicit false epsilon mode also overrides a process default."""
    result: dict[str, bool] = {}
    for key in RECORDED_NUMERICS_FIELDS:
        if key in values:
            if not isinstance(values[key], bool):
                raise ValueError(f"{key} must be a boolean")
            if values[key] or key == ROUTING_EPS_FIELD:
                result[key] = values[key]
    return result


def recorded_routing(values: dict[str, Any]) -> dict[str, Any]:
    """Read the active routing fields of an AttnRes model record or a resolved model config.

    Repeated layers can have the same parameter names at every position despite different tying.
    Inactive settings (such as the rank of a disabled energy projection) do not constrain a load.
    """
    from kotodama.presets import resolved_boundaries

    if "attn_res" not in values and "attn_res_boundaries" not in values:
        return {}
    if values.get("attn_res") is not True:
        raise ValueError("An AttnRes model record needs attn_res=True")
    required = ["attn_res", "num_layers", "attn_res_boundaries", "loop_start",
                "attn_res_energy_steps", "attn_res_query_norm"]
    for key in ("attn_res_query_norm", "attn_res_energy_damped"):
        if key in values and type(values[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if values.get("loop_start") is not None:
        required.extend(("loop_len", "loop_times"))
    if values.get("attn_res_energy_steps"):
        required.extend(("attn_res_energy_rank", "attn_res_energy_damped"))
    if values.get("attn_res_query_norm"):
        required.extend(("attn_res_query_temp_gain", "attn_res_gain"))
    missing = [k for k in required if k not in values]
    if missing:
        raise ValueError(f"Missing model_record fields: {', '.join(missing)}")
    out = {k: values[k] for k in required}
    for key in ("loop_start", "loop_len", "loop_times", "attn_res_energy_steps", "attn_res_energy_rank"):
        if key == "loop_start" and out[key] is None:
            continue
        if key in out and (type(out[key]) is not int or out[key] < 0):
            raise ValueError(f"Invalid {key} in model_record")
    gain = out.get("attn_res_query_temp_gain", 1.)
    if type(gain) not in (float, int) or not math.isfinite(gain):
        raise ValueError("Invalid attn_res_query_temp_gain in model_record")
    out["attn_res_boundaries"] = resolved_boundaries(
        out["num_layers"], out["attn_res_boundaries"], values.get("attn_res_n_blocks", 0))
    return out


def match_routing(record: dict[str, Any], stated: dict[str, Any] | None) -> dict[str, Any]:
    """Check explicitly supplied fields against a record, accepting equivalent block specifications."""
    from kotodama.presets import resolved_boundaries

    route = recorded_routing(record)
    if (stated and ROUTING_EPS_FIELD in record and ROUTING_EPS_FIELD in stated and
            stated[ROUTING_EPS_FIELD] is not record[ROUTING_EPS_FIELD]):
        raise ValueError(f"Checkpoint {ROUTING_EPS_FIELD} disagrees with the requested routing mode")
    if not route or not stated:
        return route
    opts = dict(stated)
    if opts.get("attn_res_boundaries") is not None or "attn_res_n_blocks" in opts:
        opts["attn_res_boundaries"] = resolved_boundaries(
            route["num_layers"], opts.get("attn_res_boundaries"), opts.get("attn_res_n_blocks", 0))
    for key, value in route.items():
        if key in opts and opts[key] != value:
            raise ValueError(f"Checkpoint {key}={value!r} disagrees with requested {key}={opts[key]!r}")
    return route


def recorded_tokenizer(values: dict[str, Any]) -> dict[str, Any]:
    """A non-default vocabulary needs its name and size. File digests survive relocation."""
    name, size = values.get("tokenizer"), values.get("vocab_size")
    digest = values.get("tokenizer_sha256")
    if name is None and digest is None:
        return {}
    if not isinstance(name, str) or not name or type(size) is not int or size < 1:
        raise ValueError("Recorded tokenizer needs a name and positive vocabulary size")
    result = {"tokenizer": name, "vocab_size": size}
    if digest is not None:
        if not (name.endswith(".json") and isinstance(digest, str) and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest)):
            raise ValueError("Invalid tokenizer file digest")
        result["tokenizer_sha256"] = digest
    return result


def match_tokenizer(record: dict[str, Any], stated: dict[str, Any]) -> None:
    """Compare explicit vocabulary settings. A local file may move, but its recorded bytes must agree."""
    from kotodama import presets

    saved = recorded_tokenizer(record)
    source = saved.get("tokenizer", presets.TOKENIZER_NAME)
    name = stated.get("tokenizer", source) or presets.TOKENIZER_NAME
    digest = saved.get("tokenizer_sha256")
    if stated.get("tokenizer_sha256", digest) != digest:
        raise ValueError("Import needs a matching tokenizer file digest")
    if digest is not None:
        if not isinstance(name, str) or not name.endswith(".json"):
            raise ValueError("A file-trained model needs its recorded tokenizer")
        presets.tokenizer_file(name, digest)
    elif source != name:
        raise ValueError("Import needs a matching tokenizer")
    if saved and stated.get("vocab_size", saved["vocab_size"]) != saved["vocab_size"]:
        raise ValueError("Import needs a matching tokenizer vocabulary size")


def checked_model_record(state: dict[str, Any]) -> dict[str, Any]:
    """Require a loader that understands every field of the checkpoint's model record.

    Top-level bookkeeping and extra YAML keys are allowed. Silently discarding a field from the
    model record itself can change the network even when all parameter names and shapes match.
    """
    rec = state.get("model_record", {})
    if not isinstance(rec, dict):
        raise ValueError("A checkpoint's model_record must be a dictionary")
    if rec:
        unknown = rec.keys() - _model_config_kwargs(rec).keys()
        if unknown:
            names = ", ".join(sorted(map(str, unknown)))
            raise ValueError(f"Unsupported model_record fields: {names}. Load with a compatible Kotodama version.")
        recorded_numerics(rec)  # the numerical switches must be booleans
        recorded_tokenizer(rec)
        recorded_positions(rec)
    return rec


def is_hf_ref(path: str | Path) -> bool:
    """``hf:REPO[@REVISION]`` — published weights on the Hugging Face Hub."""
    return str(path).startswith(HF_PREFIX)


def is_hf_layout(path: str | Path) -> bool:
    """A local directory holding published weights (``model.safetensors`` + ``aliases.json``)."""
    p = Path(path)
    return p.is_dir() and (p / "model.safetensors").exists()


def fetch_hf(ref: str) -> Path:
    """Download ``hf:REPO[@REVISION]``'s weight files into the Hugging Face cache; returns the snapshot dir."""
    from huggingface_hub import snapshot_download

    spec = str(ref)[len(HF_PREFIX):]
    repo, _, revision = spec.partition("@")
    if not repo:
        raise ValueError(f"empty Hugging Face repo in {ref!r} (want hf:OWNER/NAME[@REVISION])")
    return Path(snapshot_download(repo, revision=revision or None, allow_patterns=list(HF_FILES)))


def load_hf_layout(path: str | Path) -> dict[str, Any]:
    """Published weights → ``{"model", "step", "tokens_consumed", "config"}``, looped repeats re-tied."""
    import json

    from safetensors.torch import load_file

    p = Path(path)
    sd: dict[str, torch.Tensor] = load_file(str(p / "model.safetensors"))
    aliases_path = p / "aliases.json"
    aliases: dict[str, str] = json.loads(aliases_path.read_text()) if aliases_path.exists() else {}
    missing = sorted({src for src in aliases.values() if src not in sd})
    if missing:
        raise KeyError(f"{p}: aliases.json points at {len(missing)} tensors not in model.safetensors "
                       f"(first: {missing[0]})")
    for alias, src in aliases.items():
        sd[alias] = sd[src]
    cfg_path = p / "config.json"
    cfg: dict[str, Any] = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    result = {"model": sd, "step": cfg.get("step"), "tokens_consumed": cfg.get("tokens_consumed"), "config": cfg}
    from kotodama import presets

    # A config also contains release metadata. Only recognized forward fields enter the record.
    switches = {k: v for k, v in cfg.items() if k != ROUTING_EPS_FIELD or v is not None}
    rec: dict[str, Any] = dict(recorded_numerics(switches))
    rec.update(recorded_positions(cfg))
    if "routing_record_version" in cfg:
        if type(cfg["routing_record_version"]) is not int or cfg["routing_record_version"] != 1:
            raise ValueError("Unsupported routing_record_version")
        routing = recorded_routing(cfg)
        if not routing:
            raise ValueError("Missing published AttnRes routing record")
        rec.update(routing)
    if cfg.get("tokenizer") not in (None, presets.TOKENIZER_NAME) or cfg.get("tokenizer_sha256") is not None:
        vocab = recorded_tokenizer(cfg)
        name = vocab["tokenizer"]
        embedding = sd.get("embed_tokens.weight")
        if embedding is not None and embedding.shape[0] != vocab["vocab_size"]:
            raise ValueError("Published embedding size differs from its tokenizer vocabulary")
        if name == TOKENIZER_FILE:
            if "tokenizer_sha256" not in vocab:
                raise ValueError("Published tokenizer file needs a digest")
            vocab["tokenizer"] = str((p / TOKENIZER_FILE).absolute())
            _tokenizer_bytes(vocab["tokenizer"], vocab)
        elif not _is_tokenizer_id(name):
            raise ValueError("A published tokenizer should be a Hub ID or a bundled tokenizer.json")
        rec.update(vocab)
    if rec:
        result["model_record"] = rec
    return result


def load(path: str | Path, *, mmap_weights: bool = False) -> dict[str, Any]:
    """Load a checkpoint dict. ``.zst`` streams through a temp file so the
    compressed bytes, decompressed bytes, and tensors are never all in RAM.
    Published weights (a directory, or ``hf:REPO[@REVISION]``) load through
    :func:`load_hf_layout`. For native weight files, ``mmap_weights`` maps storages on demand
    with the restricted weight loader. This lets a reader inspect metadata before touching a large model."""
    if is_hf_ref(path):
        return load_hf_layout(fetch_hf(str(path)))
    if is_hf_layout(path):
        return load_hf_layout(path)
    path = resolve(path)
    if path.suffix != ".zst":
        return torch.load(path, map_location="cpu", weights_only=mmap_weights, mmap=mmap_weights)

    import zstandard as zstd

    tmp_dir = os.environ.get("TMPDIR") or tempfile.gettempdir()
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False, dir=tmp_dir) as temp_file:
            temp_path = Path(temp_file.name)
            with path.open("rb") as source, zstd.ZstdDecompressor().stream_reader(source) as reader:
                shutil.copyfileobj(reader, temp_file, length=16 * 1024 * 1024)
        return torch.load(temp_path, map_location="cpu", weights_only=mmap_weights, mmap=mmap_weights)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def decompress_cached(path: str | Path) -> Path:
    """Decompress a ``.zst`` checkpoint ONCE to a shared temp location and return
    the plain path (parallel processes on one checkpoint reuse it). Plain paths
    are returned unchanged."""
    path = resolve(path)
    if path.suffix != ".zst":
        return path
    tmp_dir = Path(os.environ.get("TMPDIR") or tempfile.gettempdir()) / "kotodama_checkpoints"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Key on the SOURCE (absolute path + size + mtime), not the basename: every
    # ladder arm ends in step_00014304.pt.zst, and a basename key would silently
    # serve one run's weights for another's.
    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:12]
    out = tmp_dir / f"{key}_{path.stem}"
    if out.exists():
        return out
    # Process-unique partial + atomic rename: racing shards never read a half file.
    partial = out.with_name(f"{out.name}.partial.{os.getpid()}")
    logger.info("Decompressing %s -> %s", path.name, out)
    try:
        subprocess.run(["zstd", "-d", str(path), "-o", str(partial), "-f"],
                       check=True, capture_output=True)
        os.replace(partial, out)
    finally:
        partial.unlink(missing_ok=True)
    return out


def model_state(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The model state dict with torch.compile / DDP prefixes removed."""
    state = ckpt.get("model", ckpt)
    return {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in state.items()}


# ── inspection / conversion ───────────────────────────────────────────────────


def info(path: str | Path) -> dict[str, Any]:
    path = resolve(path)
    ckpt = load(path)
    state = model_state(ckpt)
    tensors = [v for v in state.values() if isinstance(v, torch.Tensor)]
    return {
        "path": str(path),
        "file_gb": round(path.stat().st_size / 2**30, 2),
        "keys": sorted(k for k in ckpt if k != "model") if "model" in ckpt else [],
        "step": ckpt.get("step"),
        **({"average": ckpt["average"]} if "average" in ckpt else {}),
        "tokens_consumed": ckpt.get("tokens_consumed"),
        "params_b": round(sum(t.numel() for t in tensors) / 1e9, 4),
        "dtypes": sorted({str(t.dtype) for t in tensors}),
        "attn_res": any("attn_res" in k for k in state),
        "has_optimizer": any(key in ckpt for key in ("optimizer", "muon_optimizer", "adamw_optimizer")),
    }


def strip(src: str | Path, dst: str | Path, *, bf16: bool = False) -> Path:
    """Write a model-only checkpoint (drops optimizer/scheduler). ``dst`` ending
    in ``.zst`` is compressed with zstd and the intermediate removed."""
    src, dst = resolve(src), Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ckpt = load(src)
    state = model_state(ckpt)
    if bf16:
        state = {k: v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                 for k, v in state.items()}
    out = {"model": state, "step": ckpt.get("step"), "tokens_consumed": ckpt.get("tokens_consumed")}
    if "model_record" in ckpt:
        out["model_record"] = ckpt["model_record"]
    if "average" in ckpt:
        out["average"] = ckpt["average"]
    return _write_model_only(out, dst)


def _write_model_only(out: dict[str, Any], dst: Path) -> Path:
    """Publish atomically without replacing any existing file."""
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # The plain sibling of a compressed destination can be the source itself.
    # A same-filesystem link publishes the complete file without replacing a concurrent writer.
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".strip-") as temp:
        plain = Path(temp) / "model.pt"
        torch.save(out, plain)
        ready = plain
        if dst.suffix == ".zst":
            if shutil.which("zstd") is None:
                raise RuntimeError("zstd not on PATH")
            ready = plain.with_suffix(".pt.zst")
            subprocess.run(["zstd", "-T1" if "average" in out else "-T0", "-q", str(plain), "-o", str(ready)], check=True)
        os.link(ready, dst)
    return dst


# A segment starts at an update and the number of input tokens consumed before that update.
TrainingLineage = tuple[tuple[str, int, int], ...]


def _hex(value: Any, length: int) -> bool:
    return isinstance(value, str) and len(value) == length and all(c in "0123456789abcdef" for c in value)


def training_lineage(payload: dict[str, Any]) -> TrainingLineage:
    """A full restart extends the history at the loaded step. Sibling histories diverge after their shared prefix."""
    data = payload.get("training_lineage")
    step, tokens = payload.get("step"), payload.get("tokens_consumed")
    if not isinstance(data, tuple) or not data or type(step) is not int or type(tokens) is not int:
        raise ValueError("Missing or invalid checkpoint lineage")
    seen: set[str] = set()
    previous_step = previous_tokens = -1
    for segment in data:
        if not isinstance(segment, tuple) or len(segment) != 3:
            raise ValueError("Malformed checkpoint lineage segment")
        key, start, consumed = segment
        if (not _hex(key, 32) or key in seen or type(start) is not int or type(consumed) is not int
                or not previous_step < start <= step or not previous_tokens < consumed < tokens
                or (start == 0 and consumed != 0)):
            raise ValueError("Invalid step or token order in checkpoint lineage")
        seen.add(key)
        previous_step, previous_tokens = start, consumed
    return data


def config_digest(config: Any) -> str:
    """Pin effective model settings independently of the tokenizer file's location."""
    cfg = asdict(config)
    if cfg.get("tokenizer_sha256"):
        cfg.pop("tokenizer")  # a file path may change without changing the encoder
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()


def snapshot_metadata(model: torch.nn.Module, phase: str) -> dict[str, Any]:
    return {"version": 1, "phase": phase, "config_sha256": config_digest(model.config),
            "aliases": parameter_aliases(model)}


def _check_snapshot(payload: dict[str, Any]) -> tuple[dict[str, Any], TrainingLineage, dict[str, Any]]:
    required = {"model", "step", "tokens_consumed", "snapshot", "training_lineage"}
    if not required <= payload.keys() <= required | {"model_record"}:
        raise ValueError("Use original scheduled weight snapshots with training lineage, without optimizer state")
    meta = payload["snapshot"]
    if (not isinstance(meta, dict) or set(meta) != {"version", "phase", "config_sha256", "aliases"}
            or type(meta["version"]) is not int or meta["version"] != 1 or not _hex(meta["config_sha256"], 64)
            or meta["phase"] not in ("warmup", "plateau", "decay") or not isinstance(meta["aliases"], dict)):
        raise ValueError("Invalid snapshot metadata")
    rec = dict(checked_model_record(payload))
    recorded_routing(rec)
    if rec.get("tokenizer_sha256"):
        rec["tokenizer"] = TOKENIZER_FILE  # compare the digest, verify the last usable path at publication
    elif str(rec.get("tokenizer", "")).endswith(".json"):
        raise ValueError("A file tokenizer needs a digest for averaging")
    return meta, training_lineage(payload), rec


@torch.no_grad()
def average(snapshots: list[str | Path], dst: str | Path) -> Path:
    """Uniform fp32 mean of one trajectory's scheduled snapshots in one learning-rate phase.

    Inputs are read in increasing update order, one weight file at a time. A restart's first step
    bounds which parent weights can precede it. Each tied parameter has one accumulator. Buffers with
    discrete values must be identical. The output has the input dtypes and is for evaluation.
    """
    if len(snapshots) < 2:
        raise ValueError("A mean needs at least two weight snapshots")
    dest = Path(dst)
    if dest.exists():
        raise FileExistsError(dest)
    # A power of two keeps low-precision additions in fp32 range without rounding normal inputs.
    divisor = float(1 << (len(snapshots) - 1).bit_length())
    acc: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    steps: list[int] = []
    counts: list[int] = []
    previous: TrainingLineage = ()
    meta: dict[str, Any] = {}
    baseline: dict[str, Any] = {}
    final_record: dict[str, Any] = {}

    def consume(path: Path) -> None:
        nonlocal previous, meta, baseline, final_record
        payload = load(path, mmap_weights=True)
        incoming, history, rec = _check_snapshot(payload)
        step, tokens = payload["step"], payload["tokens_consumed"]
        if steps:
            if step <= steps[-1] or tokens <= counts[-1]:
                raise ValueError("Supply snapshots in increasing step and token order")
            if history[:len(previous)] != previous:
                raise ValueError("Snapshots have different training lineage")
            if len(history) > len(previous):
                _, start, consumed = history[len(previous)]
                if (steps[-1] >= start or counts[-1] > consumed
                        or (steps[-1] + 1 == start) != (counts[-1] == consumed)):
                    raise ValueError("A snapshot lies past the branch point in the training lineage")
            if incoming != meta or rec != baseline:
                raise ValueError("Snapshot configuration, phase, ties, routing or tokenizer differs")
        else:
            meta, baseline = incoming, rec
        state = payload["model"]
        if not isinstance(state, dict) or not state or any(not isinstance(t, torch.Tensor) for t in state.values()):
            raise ValueError("A weight snapshot needs a nonempty tensor mapping")
        if steps and state.keys() != dtypes.keys():
            raise ValueError("Snapshot tensor names differ")
        aliases = meta["aliases"]
        for alias, source in aliases.items():
            if (alias not in state or source not in state or source in aliases
                    or state[alias].dtype != state[source].dtype or not torch.equal(state[alias], state[source])):
                raise ValueError(f"Invalid or unequal tied weights at {alias}")
        for name, tensor in state.items():
            if tensor.dtype != dtypes.setdefault(name, tensor.dtype):
                raise ValueError(f"Snapshot dtype differs at {name}")
            if name in aliases:
                continue
            if tensor.is_complex() or (tensor.is_floating_point() and
                                      tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
                raise ValueError(f"Unsupported averaging dtype at {name}")
            if name in acc and tensor.shape != acc[name].shape:
                raise ValueError(f"Snapshot tensor shape differs at {name}")
            if tensor.is_floating_point():
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"Non-finite snapshot parameter {name}")
                if tensor.dtype != torch.float32:
                    if not steps:
                        acc[name] = tensor.float().div_(divisor)
                    else:
                        acc[name].add_(tensor, alpha=1.0 / divisor)
                elif not steps:
                    acc[name] = tensor.clone()
                else:
                    # Interpolation preserves identical fp32 weights exactly. At opposite finite
                    # extremes the subtraction can overflow, so fall back to the weighted sum.
                    weight = 1.0 / (len(steps) + 1)
                    mean = torch.lerp(acc[name], tensor, weight)
                    if not torch.isfinite(mean).all():
                        mean = acc[name].mul_(1.0 - weight).add_(tensor, alpha=weight)
                    acc[name] = mean
            elif not steps:
                acc[name] = tensor.clone()
            elif not torch.equal(acc[name], tensor):
                raise ValueError(f"Discrete snapshot buffer differs at {name}")
        previous = history
        final_record = dict(payload.get("model_record", {}))
        steps.append(step)
        counts.append(tokens)

    for src in snapshots:
        consume(resolve(src))
    match_tokenizer(final_record, {})
    for key, tensor in acc.items():
        if dtypes[key] in (torch.bfloat16, torch.float16):
            acc[key] = tensor.mul_(divisor / len(steps)).to(dtypes[key])
        if tensor.is_floating_point() and not torch.isfinite(acc[key]).all():
            raise ValueError(f"Non-finite average at {key}")
    weights = {k: acc[meta["aliases"].get(k, k)] for k in dtypes}
    out: dict[str, Any] = {"model": weights, "step": steps[-1], "tokens_consumed": counts[-1],
                           "average": {"method": f"mean of {len(steps)}", "steps": steps, "tokens": counts,
                                       "phase": meta["phase"], "training_lineage": previous,
                                       "config_sha256": meta["config_sha256"]}}
    if final_record:
        out["model_record"] = final_record
    return _write_model_only(out, dest)


# ── the published layout (writer) ─────────────────────────────────────────────


def _model_config_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    from kotodama.model.llama import KotodamaModelConfig
    names = {f.name for f in fields(KotodamaModelConfig)}
    return {k: v for k, v in config.items() if k in names}


def tied_keys(config: dict[str, Any]) -> dict[str, str]:
    """``{alias key: source key}`` for every state-dict key that the model built from ``config`` shares with another
    key: the attention and FFN weights of loop repeats, which are their core position's. The model is built on CPU without its init (the repeats' modules on the meta device), so this costs one
    copy of the unique weights."""
    from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
    model = KotodamaModel(KotodamaModelConfig(**_model_config_kwargs(config)), init_weights=False)
    return parameter_aliases(model)


def parameter_aliases(model: torch.nn.Module) -> dict[str, str]:
    """Map tied parameter names to the first position using each parameter."""
    first: dict[int, str] = {}
    aliases: dict[str, str] = {}
    for key, param in model.named_parameters(remove_duplicate=False):
        if id(param) in first:
            aliases[key] = first[id(param)]
        else:
            first[id(param)] = key
    return aliases


def _is_tokenizer_id(name: str) -> bool:
    """A Hub identifier, as distinct from a machine-specific file name."""
    import re

    return bool(re.fullmatch(r"[\w-][\w.-]*(?:/[\w-][\w.-]*)?", name)) and not name.endswith(".json")


def _tokenizer_bytes(name: str, config: dict[str, Any]) -> tuple[bytes, str]:
    from tokenizers import Tokenizer

    from kotodama import presets

    data, digest = presets.tokenizer_file(name, config.get("tokenizer_sha256"))
    n = Tokenizer.from_str(data.decode("utf-8")).get_vocab_size()
    if config.get("vocab_size") != n:
        raise ValueError(f"tokenizer vocabulary size {n} differs from the model's {config.get('vocab_size')}")
    return data, digest


def save_hf_layout(state: dict[str, torch.Tensor], out_dir: str | Path, config: dict[str, Any], *,
                   dtype: torch.dtype | None = torch.bfloat16) -> dict[str, str]:
    """Write ``state`` as published weights in ``out_dir`` (module docstring); returns the aliases.

    ``config`` is written as ``config.json``; its ``KotodamaModelConfig`` fields decide the ties (:func:`tied_keys`),
    and any other key (``model_size``, ``step``, ``tokens_consumed``, ``name``, ``tokenizer``) is kept as metadata.
    Floating tensors are cast to ``dtype`` (None keeps each tensor's own). Refuses a non-empty ``out_dir``, a tied
    pair whose tensors differ (the checkpoint is not the model ``config`` describes), and a round trip that does not
    read back every key with its exact values.
    """
    import json

    from safetensors.torch import save_file

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    aliases = {k: src for k, src in tied_keys(config).items() if k in state and src in state}
    differ = [k for k, src in aliases.items() if not torch.equal(state[k], state[src])]
    if differ:
        raise ValueError(f"{len(differ)} tied keys differ from their source in the state dict (first: {differ[0]} vs "
                         f"{aliases[differ[0]]}); the checkpoint does not match this config")

    def cast(t: torch.Tensor) -> torch.Tensor:
        t = t.detach().to("cpu")
        return (t.to(dtype) if dtype is not None and t.is_floating_point() else t).contiguous()

    unique = {k: cast(v) for k, v in state.items() if k not in aliases}
    vocabulary = recorded_tokenizer(config)
    tokenizer_data = None
    if vocabulary:
        name = vocabulary["tokenizer"]
        embedding = state.get("embed_tokens.weight")
        if embedding is not None and embedding.shape[0] != vocabulary["vocab_size"]:
            raise ValueError("Embedding size differs from the declared tokenizer vocabulary")
        if name.endswith(".json"):
            if not config.get("tokenizer_sha256"):
                logger.warning("Recording the supplied tokenizer file at export because no training digest is available")
            tokenizer_data, digest = _tokenizer_bytes(name, config)
            config = {**config, "tokenizer": TOKENIZER_FILE, "tokenizer_sha256": digest}
        elif not _is_tokenizer_id(name):
            raise ValueError("Pass a tokenizer.json file or a Hugging Face tokenizer ID for export")
    out.mkdir(parents=True, exist_ok=True)
    if tokenizer_data is not None:
        (out / TOKENIZER_FILE).write_bytes(tokenizer_data)
    save_file(unique, str(out / "model.safetensors"))
    (out / "aliases.json").write_text(json.dumps(dict(sorted(aliases.items())), indent=0))
    (out / "config.json").write_text(json.dumps(config, indent=1, default=list))

    back = load_hf_layout(out)["model"]
    if set(back) != set(state):
        raise RuntimeError(f"{out}: the round trip holds {len(back)} keys, the state dict {len(state)}")
    bad = [k for k, v in state.items() if not torch.equal(back[k], cast(v))]
    if bad:
        raise RuntimeError(f"{out}: {len(bad)} tensors read back differently (first: {bad[0]})")
    return aliases


def export_config(ckpt: dict[str, Any], model_size: str | None, *, rope_fp32: bool = False,
                  name: str | None = None) -> dict[str, Any]:
    """The ``config.json`` for a checkpoint: its own saved ``config`` when it carries one, else the ``model_size``
    preset's shape with the AttnRes geometry ``kotodama.eval.model_loader`` decides from the weights. Every
    ``KotodamaModelConfig`` field is written, plus ``model_size``, ``tokenizer``, ``step``, ``tokens_consumed`` and
    ``name``."""
    from kotodama import presets
    from kotodama.eval.model_loader import attn_res_geometry
    from kotodama.model.llama import KotodamaModelConfig

    state = model_state(ckpt)
    rec = checked_model_record(ckpt)
    saved = ckpt.get("config")
    if isinstance(saved, dict) and saved:
        model_cfg = _model_config_kwargs(saved)
        size = model_size or saved.get("model_size")
        if match_routing(rec, model_cfg):
            model_cfg.update(attn_res_geometry(None, state, saved, None, record=rec))
    elif model_size:
        preset = presets.resolve(model_size)
        model_cfg = presets.shape(preset)
        match_routing(rec, model_cfg)
        model_cfg.update(attn_res_geometry(None, state, {}, preset, record=rec))
        size = preset
    else:
        raise ValueError("the checkpoint carries no config: pass --model_size <preset>")
    model_cfg.update(recorded_positions(rec))
    model_cfg.update(recorded_numerics(rec))
    model_cfg.update(recorded_tokenizer(rec))
    if rope_fp32:
        model_cfg["rope_fp32"] = True
    out: dict[str, Any] = asdict(KotodamaModelConfig(**model_cfg))
    if out[ROUTING_EPS_FIELD] is None:
        del out[ROUTING_EPS_FIELD]
    if recorded_routing(rec):
        out["routing_record_version"] = 1
    embedding = state.get("embed_tokens.weight")
    if embedding is not None and embedding.shape[0] != out["vocab_size"]:
        raise ValueError(f"Model has {embedding.shape[0]} embedding rows but the vocabulary has {out['vocab_size']}")
    if out["tokenizer_sha256"] is None:
        del out["tokenizer_sha256"]
    out.update(model_size=size, tokenizer=out.get("tokenizer") or presets.TOKENIZER_NAME, step=ckpt.get("step"),
               tokens_consumed=ckpt.get("tokens_consumed"))
    if name:
        out["name"] = name
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kotodama.ckpt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_info = sub.add_parser("info", help="step, params, dtypes, optimizer presence")
    p_info.add_argument("ckpt")
    p_strip = sub.add_parser("strip", help="model-only copy (optionally bf16, zstd)")
    p_strip.add_argument("ckpt")
    p_strip.add_argument("out")
    p_strip.add_argument("--bf16", action="store_true")
    p_avg = sub.add_parser("average", help="mean of successive weights from one training phase, in step order")
    p_avg.add_argument("out", type=Path)
    p_avg.add_argument("snapshots", nargs="+", type=Path)
    p_export = sub.add_parser("export", help="the published layout (model.safetensors + aliases.json + config.json)")
    p_export.add_argument("ckpt")
    p_export.add_argument("out")
    p_export.add_argument("--model_size", default=None, help="preset shape, for a checkpoint that carries no config")
    p_export.add_argument("--rope_fp32", action="store_true", help="the run trained with fp32 RoPE")
    p_export.add_argument("--name", default=None, help="a name recorded in config.json")
    p_export.add_argument("--keep_dtype", action="store_true", help="keep each tensor's dtype (default: bf16)")
    sub.add_parser("list", help="registry names")
    args = ap.parse_args(argv)

    if args.cmd == "info":
        for k, v in info(args.ckpt).items():
            print(f"{k:16s} {v}")
    elif args.cmd == "strip":
        print(strip(args.ckpt, args.out, bf16=args.bf16))
    elif args.cmd == "average":
        print(average(args.snapshots, args.out))
    elif args.cmd == "export":
        ckpt = load(args.ckpt)
        config = export_config(ckpt, args.model_size, rope_fp32=args.rope_fp32, name=args.name)
        aliases = save_hf_layout(model_state(ckpt), args.out, config,
                                 dtype=None if args.keep_dtype else torch.bfloat16)
        print(f"{args.out}: {len(model_state(ckpt)) - len(aliases)} tensors stored, {len(aliases)} aliases, "
              f"read back exact")
    elif args.cmd == "list":
        for name, e in sorted(registry().items()):
            mark = "" if e.path.exists() else "  (missing here)"
            print(f"{name:40s} {e.size:6s} {e.path}{mark}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
