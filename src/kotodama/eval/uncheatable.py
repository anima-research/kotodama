"""Uncheatable Eval: bits-per-byte on fresh web text, per domain.

A port of the Uncheatable Eval runner (Jellyfish042/uncheatable_eval,
``Evaluator.eval_hf_model``) that produced the shipped 3B's "Uncheatable BPB
0.852 mean over 15 domains" on the 2026-04 release. The math is kept verbatim
so numbers stay comparable with those logs:

- each document uses the tokenizer recorded by the checkpoint with no special tokens;
- the token list is cut into chunks of ``chunk_size`` (4000) tokens and every
  chunk is scored as ``[BOS] + chunk`` (``bos_mode=add_default_bos``; the
  SmolLM2 BOS is ``<|endoftext|>``), so each document token is predicted
  exactly once and the context restarts at each chunk;
- per chunk, ``F.cross_entropy(logits[:-1].to(bfloat16), ids[1:])`` and the
  per-token losses are summed in bf16 (``loss_precision="bf16"``, the
  original's rounding, kept for parity — ``"fp32"`` is the exact variant);
- per domain, ``bpb = (mean_doc_nll / mean_doc_utf8_bytes) / ln 2``, i.e.
  total nats over total UTF-8 bytes of the documents, in bits;
- the headline is the unweighted mean of the per-domain BPBs.

Trimmed mode (``--max-docs-per-domain`` / ``--max-tokens-per-domain``) keeps
whole documents in data order — the first N, and/or documents until the token
budget is reached (the document that crosses it is included) — so bytes and
scored tokens always match exactly and a sweep over checkpoints sees the same
text at every step.

Data (``--data-dir``, default ``$KOTODAMA_UNCHEATABLE_DATA``, else the HF
dataset id): a directory of ``<domain>.jsonl`` (``{"content": ...}`` per line)
or ``<domain>.json`` (list of strings) files; a ``.parquet`` file or a
directory containing them (the HF snapshot: ``category`` + ``content``
columns, grouped in row order); or a Hugging Face dataset id, fetched through
the HF cache.

Usage::

    tools/run_py.sh -m kotodama.eval.uncheatable \\
        --checkpoint kotodama-3b-base-final --out uncheatable.json
    # formation sweep, trimmed, one checkpoint of a 1b arm:
    tools/run_py.sh -m kotodama.eval.uncheatable --checkpoint <run>/step_00004000.pt \\
        --config-section 1b --attn-res-boundaries dd3b --rope-fp32 \\
        --max-docs-per-domain 64 --out bpb_step4000.json

The JSON posts to the scheduler telemetry with ``scripts/eval/hm_backfill.py --uncheatable``
as ``uncheatable/{domain}`` + ``uncheatable/mean``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn.functional as F

from kotodama.presets import parse_boundaries  # the shared spec parser (also this module's public name)

logger = logging.getLogger(__name__)

SCHEMA = "kotodama.uncheatable/v1"
DEFAULT_DATASET = "Jellyfish042/UncheatableEval-2026-04"
DATA_ENV = "KOTODAMA_UNCHEATABLE_DATA"
CHUNK_SIZE = 4000  # the original runner's default; do not change for parity
LOSS_PRECISIONS = ("bf16", "fp32")

LogitsFn = Callable[[torch.Tensor], torch.Tensor]  # (1, T) ids -> (T, V) logits
EncodeFn = Callable[[str], list[int]]


# ── Data ──────────────────────────────────────────────────────────────────────

def domain_tokenizer(config: Any) -> tuple[str, Any]:
    """Resolve the checkpoint's encoder and the token that opens a domain chunk."""
    from kotodama import presets

    tok_name = presets.tokenizer_for(config)   # the tokenizer the checkpoint trained with
    tok = presets.load_tokenizer(tok_name)
    if tok.bos_token_id is None and tok.eos_token == "<|endoftext|>":
        tok.bos_token = tok.eos_token   # a trained BPE: <|endoftext|> opens each chunk, as it does for SmolLM2
    if tok.bos_token_id is None:
        raise SystemExit(f"{tok_name} has no BOS token")
    if len(tok) > config.vocab_size:
        raise SystemExit(f"tokenizer size {len(tok)} > model vocab {config.vocab_size}")
    return tok_name, tok



def _read_json_domain(path: Path) -> list[str]:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line)["content"] for line in f if line.strip()]
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not all(isinstance(t, str) for t in data):
        raise ValueError(f"{path}: expected a JSON list of strings")
    return data


def _read_parquet(paths: Sequence[Path]) -> dict[str, list[str]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover - pyarrow ships with datasets
        raise ImportError("reading the Uncheatable parquet needs pyarrow") from e
    out: dict[str, list[str]] = {}
    for p in sorted(paths):
        table = pq.read_table(p, columns=["category", "content"])
        for cat, text in zip(table.column("category").to_pylist(),
                             table.column("content").to_pylist()):
            out.setdefault(str(cat), []).append(text)
    return out


def load_domains(source: str | Path) -> dict[str, list[str]]:
    """Domain name -> documents (data order). See the module doc for layouts."""
    p = Path(source).expanduser()
    if p.is_file():
        if p.suffix == ".parquet":
            return _read_parquet([p])
        if p.suffix in (".json", ".jsonl"):
            return {p.stem: _read_json_domain(p)}
        raise ValueError(f"{p}: unsupported data file (want .parquet/.json/.jsonl)")
    if p.is_dir():
        files = sorted(f for f in p.iterdir()
                       if f.is_file() and f.suffix in (".json", ".jsonl"))
        if files:
            stems = [f.stem for f in files]
            dup = {s for s in stems if stems.count(s) > 1}
            if dup:
                raise ValueError(f"{p}: both .json and .jsonl for {sorted(dup)}")
            return {f.stem: _read_json_domain(f) for f in files}
        parquets = sorted(p.rglob("*.parquet"))
        if parquets:
            return _read_parquet(parquets)
        raise FileNotFoundError(f"{p}: no <domain>.json[l] files and no .parquet inside")
    if str(source).count("/") == 1 and not str(source).startswith((".", "/", "~")):
        from huggingface_hub import snapshot_download
        logger.info("resolving %s through the Hugging Face cache", source)
        local = snapshot_download(repo_id=str(source), repo_type="dataset")
        return load_domains(local)
    raise FileNotFoundError(f"{source!r}: not a path and not an HF dataset id")


# ── Selection (trimmed mode) ──────────────────────────────────────────────────

def select_docs(token_counts: Sequence[int], max_docs: int | None = None,
                max_tokens: int | None = None) -> int:
    """How many leading documents to keep.

    Whole documents only, in data order: at most ``max_docs``, and stop once
    the kept documents hold ``>= max_tokens`` tokens (the crossing document is
    kept, so the budget is always met when the domain has that many tokens).
    """
    n = len(token_counts)
    if max_docs is not None:
        if max_docs < 1:
            raise ValueError("max_docs must be >= 1")
        n = min(n, max_docs)
    if max_tokens is not None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        total = 0
        for i in range(n):
            total += token_counts[i]
            if total >= max_tokens:
                return i + 1
    return n


# ── BPB math (verbatim from Evaluator.eval_hf_model) ──────────────────────────

def chunk_nll(logits: torch.Tensor, ids: torch.Tensor,
              loss_precision: str = "bf16") -> float:
    """Summed next-token NLL (nats) of ``ids[1:]`` given ``logits`` (T, V).

    ``bf16`` is the original ``calculate_log_sum``: logits cast to bf16, the
    per-token losses and their sum stay bf16. ``fp32`` computes in fp32 and
    sums in fp64.
    """
    loss = token_losses(logits, ids, loss_precision)
    return (loss.double() if loss_precision == "fp32" else loss).sum().item()


def token_losses(logits: torch.Tensor, ids: torch.Tensor, loss_precision: str) -> torch.Tensor:
    """A loss for each real target after the first input position."""
    if loss_precision not in LOSS_PRECISIONS:
        raise ValueError(f"loss_precision must be one of {LOSS_PRECISIONS}")
    dt = torch.bfloat16 if loss_precision == "bf16" else torch.float32
    return F.cross_entropy(logits[:-1].to(dt), ids[1:], reduction="none")


def forward_chunk(logits_fn: LogitsFn, ids: torch.Tensor, pad_id: int, pad_to: int | None) -> torch.Tensor:
    """Return logits for real positions using the selected right-padding policy."""
    if pad_to is None or pad_to <= ids.numel():
        return logits_fn(ids.unsqueeze(0))
    padded = torch.cat([ids, ids.new_full((pad_to - ids.numel(),), pad_id)])
    return logits_fn(padded.unsqueeze(0))[:ids.numel()]


def doc_nll(logits_fn: LogitsFn, ids: Sequence[int], bos_id: int,
            chunk_size: int = CHUNK_SIZE, loss_precision: str = "bf16",
            device: str | torch.device = "cpu", pad_to: int | None = None) -> float:
    """NLL of one document: ``[BOS] + chunk`` per ``chunk_size`` tokens.

    ``pad_to`` right-pads every chunk to one fixed length before the forward and
    scores only the real positions. Attention is causal and AttnRes routing mixes
    depth at a fixed position, so padding after a position cannot change its
    logits; a single static shape keeps shape-specialized kernels (the Triton
    AttnRes routing kernels) from recompiling for every document length.
    """
    if len(ids) <= 1:
        # The original asserts this; an empty/1-token doc would skew bytes.
        raise ValueError(f"document too short ({len(ids)} tokens)")
    if chunk_size <= 2:
        raise ValueError("chunk_size must be > 2")
    total = 0.0
    for begin in range(0, len(ids), chunk_size):
        chunk = torch.tensor([bos_id, *ids[begin:begin + chunk_size]],
                             dtype=torch.long, device=device)
        logits = forward_chunk(logits_fn, chunk, bos_id, pad_to)
        total += chunk_nll(logits, chunk, loss_precision)
    return total


def bpb_from_sums(nll_per_doc: Sequence[float], bytes_per_doc: Sequence[int]) -> float:
    """The original's reduction: (mean nll / mean bytes) / ln 2."""
    n = len(nll_per_doc)
    mean_nll = sum(nll_per_doc) / n
    mean_bytes = sum(bytes_per_doc) / n
    return (mean_nll / mean_bytes) * (1 / math.log(2))


@dataclass
class DomainResult:
    bpb: float
    bpc: float
    nll_mean: float          # mean summed NLL per document (nats); = the
    n_docs: int              # original log's "neg_log_prob_sum"
    n_docs_total: int
    n_tokens: int
    n_bytes: int
    n_chars: int
    trimmed: bool
    seconds: float = 0.0


def eval_domain(logits_fn: LogitsFn, encode: EncodeFn, texts: Sequence[str],
                bos_id: int, chunk_size: int = CHUNK_SIZE,
                loss_precision: str = "bf16", max_docs: int | None = None,
                max_tokens: int | None = None,
                device: str | torch.device = "cpu",
                progress: Callable[[Iterable[Any]], Iterable[Any]] | None = None,
                pad_to: int | None = None,
                documents: list[dict] | None = None,
                ) -> DomainResult:
    t0 = time.time()
    token_ids = [encode(t) for t in texts]
    n = select_docs([len(x) for x in token_ids], max_docs, max_tokens)
    it: Iterable[int] = range(n)
    if progress is not None:
        it = progress(it)
    nlls: list[float] = []
    for i in it:
        nlls.append(doc_nll(logits_fn, token_ids[i], bos_id, chunk_size,
                            loss_precision, device, pad_to))
    return domain_summary(texts, token_ids, nlls, t0, documents)


def token_digest(ids: Sequence[int]) -> str:
    """Identify the full document encoding before splitting it into independent chunks."""
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def domain_summary(texts: Sequence[str], token_ids: Sequence[Sequence[int]], nlls: Sequence[float],
                   t0: float, documents: list[dict] | None = None) -> DomainResult:
    """Reduce the scored prefix once for all backends and optionally retain per-document evidence."""
    n = len(nlls)
    if not n or not n <= len(token_ids) == len(texts):
        raise ValueError("A domain needs a nonempty prefix of scored documents")
    kept = texts[:n]
    n_bytes = [len(t.encode("utf-8")) for t in kept]
    n_chars = [len(t) for t in kept]
    if documents is not None:
        for i, text in enumerate(kept):
            if not math.isfinite(nlls[i]) or nlls[i] < 0 or not n_bytes[i] or not token_ids[i]:
                raise ValueError(f"Invalid document size or loss at index {i}")
            documents.append({
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "tokens_sha256": token_digest(token_ids[i]),
                "bytes": n_bytes[i], "tokens": len(token_ids[i]), "nll": float(nlls[i]),
            })
    mean_nll = sum(nlls) / n
    return DomainResult(
        bpb=bpb_from_sums(nlls, n_bytes),
        bpc=(mean_nll / (sum(n_chars) / n)) * (1 / math.log(2)),
        nll_mean=mean_nll,
        n_docs=n, n_docs_total=len(texts),
        n_tokens=sum(len(token_ids[i]) for i in range(n)),
        n_bytes=sum(n_bytes), n_chars=sum(n_chars),
        trimmed=n < len(texts),
        seconds=round(time.time() - t0, 2),
    )


@dataclass
class Settings:
    checkpoint: str
    config_section: str
    attn_res: bool
    attn_res_boundaries: list[int] | None
    rope_fp32: bool
    tokenizer: str
    bos_mode: str
    bos_id: int
    chunk_size: int
    loss_precision: str
    max_docs_per_domain: int | None
    max_tokens_per_domain: int | None
    data_source: str
    device: str
    extra: dict[str, Any] = field(default_factory=dict)
    # Pad every chunk to chunk_size + 1 (one static shape; identical NLL, see doc_nll).
    static_shapes: bool = True


def add_document_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--document-scores", action="store_true",
                        help="Record each scored document's text and token hashes, counts and summed NLL in nats")


def document_record(domains: dict[str, list[dict]]) -> dict[str, Any]:
    """Identify ordered UTF-8 documents and their likelihoods without keeping their contents."""
    raw = json.dumps(domains, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {"version": 1, "domains": domains, "sha256": hashlib.sha256(raw).hexdigest()}


def evaluate(logits_fn: LogitsFn, encode: EncodeFn,
             domains: dict[str, list[str]], settings: Settings,
             step: int | None = None, tokens: int | None = None,
             progress: Callable[[Iterable[Any]], Iterable[Any]] | None = None,
             document_scores: bool = False,
             ) -> dict[str, Any]:
    """Score every domain and optionally include the per-document sums behind each result."""
    if not domains:
        raise ValueError("no domains to evaluate")
    per: dict[str, dict[str, Any]] = {}
    items: dict[str, list[dict]] = {}
    for name, texts in domains.items():
        r = eval_domain(logits_fn, encode, texts, settings.bos_id,
                        settings.chunk_size, settings.loss_precision,
                        settings.max_docs_per_domain,
                        settings.max_tokens_per_domain,
                        settings.device, progress,
                        settings.chunk_size + 1 if settings.static_shapes else None,
                        items.setdefault(name, []) if document_scores else None)
        per[name] = asdict(r)
        logger.info("%-24s bpb %.6f  (%d/%d docs, %d tok, %.1fs)", name, r.bpb,
                    r.n_docs, r.n_docs_total, r.n_tokens, r.seconds)
    bpbs = [d["bpb"] for d in per.values()]
    return {
        "schema": SCHEMA,
        "checkpoint": settings.checkpoint,
        "step": step,
        "tokens": tokens,
        "mean_bpb": sum(bpbs) / len(bpbs),
        "n_domains": len(per),
        "trimmed": any(d["trimmed"] for d in per.values()),
        "domains": per,
        "settings": asdict(settings),
        **({"document_scores": document_record(items)} if document_scores else {}),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def _published_size(checkpoint: str) -> str | None:
    """``model_size`` from a published checkpoint's ``config.json`` (a published-weights directory or
    ``hf:REPO[@REVISION]``), else None. Only the config file is fetched, never the weights."""
    from kotodama import ckpt
    if ckpt.is_hf_layout(checkpoint):
        cfg_path = Path(checkpoint) / "config.json"
        return json.loads(cfg_path.read_text()).get("model_size") if cfg_path.exists() else None
    if ckpt.is_hf_ref(checkpoint):
        from huggingface_hub import hf_hub_download
        repo, _, revision = str(checkpoint)[len(ckpt.HF_PREFIX):].partition("@")
        try:
            path = hf_hub_download(repo, "config.json", revision=revision or None)
        except Exception:  # no config.json published: the caller's or the default shape applies
            return None
        return json.loads(Path(path).read_text()).get("model_size")
    return None


def resolve_arch(checkpoint: str, config_section: str | None,
                 boundaries: str | None) -> tuple[str, dict[str, Any]]:
    """Shape + the AttnRes fields to state to the loader.

    Shape: ``config_section``, else the registry entry's size, else a published checkpoint's ``model_size``, else
    3b. AttnRes: ``boundaries`` when given (``none`` states no AttnRes), else the registry entry's boundaries, else
    nothing is stated. :func:`kotodama.eval.model_loader.attn_res_geometry` checks those settings against the
    checkpoint record and fills missing fields from the weights, the published config and the preset."""
    from kotodama import ckpt, presets
    entry = None
    if not (Path(checkpoint).exists() or ckpt.is_hf_ref(checkpoint)):
        entry = ckpt.registry().get(checkpoint)
    section = config_section or (entry.size if entry else None) or _published_size(checkpoint) or "3b"
    section = presets.resolve(section)
    if boundaries is not None:
        bounds = parse_boundaries(boundaries)
        return section, ({"attn_res": True, "attn_res_boundaries": bounds} if bounds is not None
                         else {"attn_res": False})
    if entry is not None and entry.boundaries:
        return section, {"attn_res": True, "attn_res_boundaries": parse_boundaries(entry.boundaries)}
    return section, {}


def _step_from_name(path: str) -> int | None:
    import re
    m = re.search(r"step[_-]?0*(\d+)", Path(path).name)
    return int(m.group(1)) if m else None


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Uncheatable Eval BPB per domain")
    from kotodama.eval.document_start import add_body, add_body_flag

    add_document_flag(ap)
    add_body_flag(ap)
    ap.add_argument("--checkpoint", required=True,
                    help="path or kotodama.ckpt registry name")
    ap.add_argument("--config-section", default=None,
                    help="presets shape (3b, 1b, proxy, ...); default: the registry entry's size, "
                         "else a published checkpoint's model_size, else 3b")
    ap.add_argument("--attn-res-boundaries", default=None,
                    help="presets name (dd3b, ddv1), comma list, or 'none'; default: the registry "
                         "entry's, else the checkpoint's own (weights, then published config), "
                         "else the shape's trained boundaries")
    ap.add_argument("--rope-fp32", action="store_true",
                    help="model config rope_fp32=True (the ladder arms)")
    ap.add_argument("--data-dir", default=os.environ.get(DATA_ENV, DEFAULT_DATASET),
                    help=f"domain files / parquet / HF dataset id "
                         f"(default ${DATA_ENV}, else {DEFAULT_DATASET})")
    ap.add_argument("--domains", default=None,
                    help="comma-separated subset (default: all found)")
    ap.add_argument("--max-docs-per-domain", type=int, default=None)
    ap.add_argument("--max-tokens-per-domain", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--no-static-shapes", dest="static_shapes", action="store_false",
                    help="forward each chunk at its own length instead of padding to "
                         "chunk_size + 1 (recompiles shape-specialized kernels per length)")
    ap.add_argument("--loss-precision", choices=LOSS_PRECISIONS, default="bf16",
                    help="bf16 = the original runner's rounding (parity); "
                         "fp32 = exact")
    ap.add_argument("--attn-impl", default=None,
                    help="model attn_impl (default: auto on cuda, sdpa on cpu)")
    ap.add_argument("--step", type=int, default=None,
                    help="override the checkpoint's step (for hm_backfill)")
    ap.add_argument("--tokens", type=int, default=None,
                    help="override the checkpoint's tokens_consumed")
    ap.add_argument("--device", default=None,
                    help="default: cuda if available else cpu")
    ap.add_argument("--out", required=True, help="result JSON path")
    args = ap.parse_args(argv)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    section, geometry = resolve_arch(args.checkpoint, args.config_section,
                                     args.attn_res_boundaries)

    domains = load_domains(args.data_dir)
    if args.domains:
        want = [d.strip() for d in args.domains.split(",") if d.strip()]
        missing = [d for d in want if d not in domains]
        if missing:
            raise SystemExit(f"unknown domains {missing}; have {sorted(domains)}")
        domains = {d: domains[d] for d in want}
    logger.info("data: %d domains, %d docs from %s", len(domains),
                sum(len(v) for v in domains.values()), args.data_dir)


    from kotodama.eval.model_loader import load_model

    model_cfg: dict[str, Any] = dict(geometry)   # nothing stated: the loader decides (weights, config, preset)
    if args.rope_fp32:
        model_cfg["rope_fp32"] = True
    attn_impl = args.attn_impl or ("sdpa" if "cuda" not in device else None)
    if attn_impl:
        model_cfg["attn_impl"] = attn_impl
    meta: dict[str, Any] = {}
    model = load_model(args.checkpoint, config_section=section,
                       attn_res_config=model_cfg, device=device, meta=meta)
    if args.chunk_size + 1 > model.config.max_position_embeddings:
        raise SystemExit(f"chunk_size {args.chunk_size} + BOS exceeds "
                         f"max_position_embeddings {model.config.max_position_embeddings}")

    tok_name, tok = domain_tokenizer(model.config)

    def encode(text: str) -> list[int]:
        return tok(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def logits_fn(ids: torch.Tensor) -> torch.Tensor:
        return model(input_ids=ids)["logits"][0]

    step = args.step if args.step is not None else meta.get("step")
    if step is None:
        step = _step_from_name(str(args.checkpoint))
    tokens = args.tokens if args.tokens is not None else meta.get("tokens_consumed")

    settings = Settings(
        checkpoint=str(args.checkpoint), config_section=section,
        attn_res=bool(model.config.attn_res),
        attn_res_boundaries=(list(model.config.attn_res_boundaries)
                             if model.config.attn_res and model.config.attn_res_boundaries else None),
        rope_fp32=model.config.rope_fp32, tokenizer=tok_name,
        bos_mode="add_default_bos", bos_id=int(tok.bos_token_id),
        chunk_size=args.chunk_size, loss_precision=args.loss_precision,
        max_docs_per_domain=args.max_docs_per_domain,
        max_tokens_per_domain=args.max_tokens_per_domain,
        static_shapes=args.static_shapes,
        data_source=str(args.data_dir), device=device,
        extra={"attn_impl": model.config.attn_impl,
               "rope_table_exact": model.config.rope_table_exact,
               "dtype": str(next(model.parameters()).dtype),
               "n_params": sum(p.numel() for p in model.parameters())},
    )
    try:
        from tqdm import tqdm
        progress = lambda it: tqdm(it, leave=False)  # noqa: E731
    except ImportError:
        progress = None

    result = evaluate(logits_fn, encode, domains, settings, step=step,
                      tokens=tokens, progress=progress, document_scores=args.document_scores or bool(args.body_reference))
    if args.body_reference:
        add_body(result, logits_fn, tok, domains, settings, args.body_reference)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    width = max(len(d) for d in result["domains"])
    for name, d in result["domains"].items():
        print(f"{name:<{width}}  {d['bpb']:.6f}  ({d['n_docs']}/{d['n_docs_total']} docs)")
    print(f"{'MEAN':<{width}}  {result['mean_bpb']:.6f}  over {result['n_domains']} "
          f"domains{' (trimmed)' if result['trimmed'] else ''}  -> {out}")


if __name__ == "__main__":
    main()
