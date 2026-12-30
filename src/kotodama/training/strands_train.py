"""The strands trainer: one run over several episode sources, each with a *kind* that sets what the gradient may change.

| kind  | episodes                                           | forward             | gradient goes to            |
|-------|----------------------------------------------------|---------------------|-----------------------------|
| own   | different text per strand (dealt prose, threads,   | links live          | everything trainable        |
|       | rotated dealings); partner replacement at          |                     |                             |
|       | --replace_p                                        |                     |                             |
| team  | the same plain window in all strands (generated    | links live, merge   | everything trainable        |
|       | from --team_data)                                  |                     |                             |
| diet  | strand k reads its own register                    | links CUT           | private deltas only         |
|       | (kotodama.data.strands.diets)                      |                     |                             |
| aware | a fact's opening shared; a non-owner answers       | links live          | links only                  |
| front | the same diet-k window in all strands              | links live, merge   | the merge only              |
| calib | marked value tokens in non-owner rows              | links CUT           | private deltas only         |

``diet`` is gradient routing: strand k's diet reaches delta k alone (delta k acts only on strand k's rows, and the
links are cut so no partner reads it), and the trunk never learns from any diet. ``calib`` trains a self to know
what is not its own: at each marked token, KL(teacher || student) over the vocabulary, where the teacher is the same
strand with its private delta off (the shared trunk's prior). A step draws one kind (by the summed weights of its
sources, the same draw on every rank), plus the plain half unless the trunk is frozen.

Modes:
- ``--init scratch``: a fresh model and optimizers. ``--init PATH``: continue a checkpoint.
- ``--freeze_trunk``: no plain half; only strand parameters train.
- ``--linear``: the data-matched one-stream control. No strand machinery; every source's text as ordinary sequences
  (each source's ``linear_dir`` when given, else its strands split into one sequence each).
- ``--grow_partners`` / ``--grow_join`` / ``--grown_links`` / ``--grown_selves`` / ``--grown_merge``: the phases of
  adding a self to a trained model (``kotodama.model.strands.grow_strands``); each trains one part and holds every
  other part exactly as loaded.

Sources spec (JSON list): ``{"name", "dir", "kind", "weight", ["linear_dir"], ["heldout_dir"], ["route"],
["start_pct"], ["slots"]}``. ``kind: team`` takes no dir (windows come from --team_data). ``route`` overrides where
the kind's gradient goes (``DEFAULT_ROUTE``): ``all``, ``all-deltas`` (a plain backward whose gradient into the
private deltas is discarded) or a ``+`` list of ``ROUTE_PARTS``. ``start_pct``: the source is drawn only from this
fraction of training on. ``slots``: a source built for fewer strands than the model; its rows go to these strands
and the others are blank. Episode shards are the format of ``kotodama.training.strands_episodes``.

Launch through ``tools/run_strands_train.sh`` (torchrun over ``NPROC`` GPUs):

  tools/run_strands_train.sh --init scratch --sources SPEC.json --plain_data PLAIN.bin --team_data PROSE.bin \\
      --out OUT --total_steps 5000 --delta_rank 64 --team
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import kotodama
from kotodama import ckpt as kckpt, presets
from kotodama.data.dataset import TokenizedDataset, collate_packed
from kotodama.eval.strands_probes import (HFX_SOURCE_KEYS, hfx_loop_source_sums, hfx_loop_sums, hfx_loop_sums_by_q,
                                          hfx_scene_info, hfx_source_reads, score_rows)
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training import train as ktrain
from kotodama.training.muon import HybridScheduler, MasterAdamW, StrandDeltaMuon, build_hybrid_optimizer
from kotodama.training.strands_episodes import (Episode, collate_episodes, iter_episodes, load_episode_shards,
                                                place_rows, to_linear, window_episodes)

KINDS = ("own", "team", "diet", "aware", "front", "calib")
ROUTED = ("diet", "aware", "front", "calib")
# where each kind's gradient goes unless a source says otherwise ("route": "links+embed", ...); "all" = plain backward
DEFAULT_ROUTE = {"own": "all", "team": "all", "diet": "deltas", "aware": "links", "front": "merge", "calib": "deltas"}
ROUTE_PARTS = ("links", "merge", "deltas", "embed")
# a grown self's private tensors: its slice of the delta, and of the extra delta when one is attached
GROW_DELTAS = (".strand_delta.A_grow", ".strand_delta.B_grow", ".strand_delta_extra.A_grow", ".strand_delta_extra.B_grow")


def parse(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a strands model over several episode sources.")
    p.add_argument("--init", required=True, help="'scratch' or a checkpoint (.pt / .pt.zst)")
    p.add_argument("--config", default="configs/strand-250m.yaml",
                   help="the trunk's train.py config (model shape and optimizer flags); a relative path that does "
                        "not exist from the working directory is read from the repository root")
    p.add_argument("--sources", required=True, help="JSON spec of episode sources (see module docstring)")
    p.add_argument("--plain_data", default=None, help="plain token stream for the plain half (not with --freeze_trunk)")
    p.add_argument("--team_data", default=None, help="token stream for generated same-text team windows")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--links", default="8,12,16,20,24,28")
    p.add_argument("--strand_len", type=int, default=2048)
    p.add_argument("--episodes", type=int, default=16, help="episodes per strand micro-batch per rank")
    p.add_argument("--plain_mb", type=int, default=32, help="plain sequences (x4096) per step per rank")
    p.add_argument("--plain_micro", type=int, default=0,
                   help="plain sequences per accumulated micro-batch (0 = all of --plain_mb in one forward)")
    p.add_argument("--total_steps", type=int, required=True)
    p.add_argument("--resume", default="", help="a resume.pt / stable_step_*.pt full state: model, all four optimizers, "
                   "step and token counts; the run continues from its step (data seeds shift by that step, so "
                   "no episode stream replays)")
    p.add_argument("--resume_every", type=int, default=0,
                   help="write the full state to <out>/resume.pt every N steps (atomic; 0 = never)")
    p.add_argument("--stable_save", action="store_true",
                   help="also write the full state as <out>/stable_step_N.pt at the last stable-LR step, so a decay "
                        "or a held-LR branch can start from it")
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--decay_pct", type=float, default=0.2)
    p.add_argument("--routed_start_pct", type=float, default=0.1,
                   help="diet/aware/front episodes start after this share of steps (a trunk to build on first)")
    p.add_argument("--freeze_trunk", action="store_true")
    p.add_argument("--train_layers", default="",
                   help="'A-B': with the plain half on, the trunk trains only layers A..B (the rest frozen)")
    p.add_argument("--trunk_lr_mult", type=float, default=1.0, help="scales the trunk's Muon and AdamW learning rates")
    p.add_argument("--hear", default="", help="who hears whom, 'reader:source,...' (e.g. host: 0:1,0:2,0:3); "
                   "default every strand hears every partner (model.strand_hear)")
    p.add_argument("--merge_present", default="",
                   help="merge these strands alone in team/front episodes (strand_merge.present; e.g. 4,5,6: three "
                        "grown selves, the others absent)")
    p.add_argument("--grow_join", action="store_true",
                   help="continue a grown checkpoint (--init has strand_k_grown) as one of K strands: besides the "
                        "new strand's own tensors, train its slices of shared strand tensors (its src_k row at every "
                        "link site, its merge input columns and output row) under a gradient mask that keeps every "
                        "old slice exactly as loaded; the merge runs over all K. Use with --hear to open the mask.")
    p.add_argument("--grown_links", action="store_true",
                   help="continue a grown checkpoint (--init has strand_k_grown) training only the shared link weights "
                        "(every strand_links parameter, alpha at --alpha_lr); every private delta, row, the merge and "
                        "the trunk stay frozen. The integration step after --grow_join: the links can now store and "
                        "route the new strand's content for the old readers.")
    p.add_argument("--grown_selves", default="",
                   help="continue a grown checkpoint training only these selves' private deltas (comma list of strand "
                        "indices; both delta ranks, wherever folding put them): every other delta row is held exactly "
                        "(gradient masked, and restored after each optimizer step); links, merge, rows and the trunk "
                        "frozen")
    p.add_argument("--keep_best_heldout", default="",
                   help="an eval key (e.g. eval/<source>/cut): save best_heldout.pt whenever it reaches a new "
                        "low (one file, overwritten)")
    p.add_argument("--grown_merge", action="store_true",
                   help="continue a grown checkpoint training the merge alone (front episodes, route merge); links, "
                        "deltas, rows and the trunk stay frozen and guarded. With --merge_present for a merge over a "
                        "subset of the selves")
    p.add_argument("--grow_partners", default="",
                   help="add one strand to the --init strand checkpoint (kotodama strands.grow_strands): its source "
                        "strand at each link site, comma-separated (e.g. 0,1,2,3,0,1); --k is the grown K. Only the new "
                        "strand's own tensors train (delta, embedding and role rows); the old strands keep their "
                        "partners, so none of them hears it, and the merge runs over the old strands. Needs "
                        "--freeze_trunk")
    p.add_argument("--feedback", action="store_true",
                   help="latent feedback (kotodama latent_feedback): each step draws 1 or 2 passes from --pass_mix for "
                        "the plain half and every strand episode; pass 2 feeds each strand its own pass-1 top state "
                        "into its input. Merged group episodes (team/front with the mid merge) run one pass.")
    p.add_argument("--band_feedback", action="store_true",
                   help="latent feedback inside the band (kotodama strand_band_feedback): each step draws 1 or 2 passes "
                        "from --pass_mix for strand episodes, group episodes included; pass 2 feeds each strand its own "
                        "pass-1 band-end state at the band's first layer. The plain half runs one pass.")
    p.add_argument("--pass_mix", default="0.31,0.69", help="probabilities of 1, 2, ... passes per step (--feedback)")
    p.add_argument("--extra_delta_rank", type=int, default=0,
                   help="add a second per-strand delta of this rank beside each trained one (B = 0; kotodama "
                        "strand_delta_extra_rank); only the extra deltas train, the checkpoint's deltas stay frozen")
    p.add_argument("--fresh_deltas", action="store_true",
                   help="init from a strand checkpoint but drop its deltas (fresh ones at their own init: B = 0)")
    p.add_argument("--linear", action="store_true", help="the data-matched one-stream control")
    p.add_argument("--team", action="store_true", help="build the merge (needed for team/front kinds)")
    p.add_argument("--link_off", action="store_true", help="the links-cut twin: links never write, never train; "
                   "aware sources are dropped (they would train nothing)")
    p.add_argument("--own_weight", type=float, default=0.1, help="members' own loss weight in team episodes")
    p.add_argument("--replace_p", type=float, default=0.0, help="per own-episode chance one partner is a stranger")
    p.add_argument("--aware_mult", type=int, default=16, help="aware episodes per micro-batch, as a multiple of --episodes")
    p.add_argument("--strand_embed_scope", default="all", choices=["all"],
                   help="the strand embedding acts on every token ('all', the only scope the model has); accepted so "
                        "that launch lines naming it keep parsing")
    p.add_argument("--link_partners", default="one", choices=["one", "all"],
                   help="'all' = the joint link (kotodama strand_link_partners): each self reads every partner in one "
                        "softmax; passed only when not 'one'")
    p.add_argument("--band_start", type=int, default=0, help="the diamond: strands differ from this layer on")
    p.add_argument("--band_embed_scale", default="abs", choices=["abs", "state"],
                   help="the diamond's band-start strand embedding: as is, or scaled to the residual state's RMS")
    p.add_argument("--merge_layer", type=int, default=0,
                   help="the diamond: merge the strands at this block start in team/front episodes (0 = merge at top)")
    p.add_argument("--delta_rank", type=int, default=0)
    p.add_argument("--delta_targets", default="o,gate,up,down")
    p.add_argument("--delta_lr", type=float, default=0.004)
    p.add_argument("--delta_wd", type=float, default=-1.0)
    p.add_argument("--link_lr", type=float, default=3e-4)
    p.add_argument("--alpha_lr", type=float, default=3e-3)
    p.add_argument("--floor", type=float, default=0.05)
    p.add_argument("--floor_pct", type=float, default=0.25)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_episodes", type=int, default=64, help="per own source, all ranks together")
    p.add_argument("--inloop_hfx", default="", help="crossing-gauge rows (kotodama.eval.strands_probes schema): R-bind "
                   "= s(cross0) - s(resample0), links live, logged at every eval as eval/hfx_loop/rbind")
    p.add_argument("--save_every_pct", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--max_bad_steps", type=int, default=20, help="non-finite steps skipped before the run aborts")
    p.add_argument("--plain_seed", type=int, default=4317)
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args(argv)


# ── setup helpers (pure: no process group, no GPU) ──────────────────────────────────────────────────────────────────
def repo_root() -> Path:
    """The checkout that holds this package (``src/kotodama`` -> the directory above ``src``)."""
    return Path(kotodama.__file__).resolve().parents[2]


def resolve_config(path: str) -> Path:
    """``path`` as given when it exists from the working directory (or is absolute), else under the repository root.
    Raises FileNotFoundError when neither exists."""
    p = Path(path)
    if p.exists():
        return p
    q = repo_root() / p
    if p.is_absolute() or not q.exists():
        raise FileNotFoundError(f"--config {path}: not found from {Path.cwd()} or under {repo_root()}")
    return q


def code_version(root: Optional[Path] = None) -> str:
    """The commit of the checkout this package runs from (``git rev-parse HEAD``), or "unknown" when the tree has no
    git metadata (a synced copy) or git is unavailable."""
    root = repo_root() if root is None else root
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                           check=False)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    v = r.stdout.strip()
    return v if r.returncode == 0 and v else "unknown"


def validate_sources(spec: list[dict[str, Any]], *, link_off: bool, team: bool, linear: bool, delta_rank: int,
                     ) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Check a sources spec and fill its defaults; returns (spec, {kind: route}).

    With ``link_off`` the aware sources are dropped (they would train nothing). Each source gets ``route``
    (``DEFAULT_ROUTE`` of its kind) and ``start_pct`` (0.0) when it names none; the dicts are updated in place.
    Raises ValueError for an unknown kind, a team/front source without ``team`` (or ``linear``), a diet source
    without ``delta_rank`` (or ``linear``), a malformed route, or two sources of one kind with different routes
    (a step routes by kind).
    """
    if link_off:
        spec = [s for s in spec if s["kind"] != "aware"]
    for s in spec:
        if s["kind"] not in KINDS:
            raise ValueError(f"source {s['name']}: unknown kind {s['kind']}")
        if s["kind"] in ("team", "front") and not (team or linear):
            raise ValueError(f"source {s['name']}: kind {s['kind']} needs --team")
        if s["kind"] == "diet" and not (delta_rank or linear):
            raise ValueError(f"source {s['name']}: kind diet needs --delta_rank (it routes to the deltas)")
        s.setdefault("route", DEFAULT_ROUTE[s["kind"]])
        # "all-deltas": a plain backward whose gradient into the private deltas is discarded (own/team text trains
        # everything but the selves' memory)
        if s["route"] not in ("all", "all-deltas") and not set(s["route"].split("+")) <= set(ROUTE_PARTS):
            raise ValueError(f"source {s['name']}: route {s['route']!r}; 'all', 'all-deltas' or a '+' list of {ROUTE_PARTS}")
        s.setdefault("start_pct", 0.0)       # the source is drawn only from this fraction of training on
    routes = {s["kind"]: s["route"] for s in spec}
    for k_ in KINDS:
        if len({s["route"] for s in spec if s["kind"] == k_}) > 1:
            raise ValueError(f"sources of kind {k_} must share one route (a step routes by kind)")
    return spec, routes


def strand_config_overrides(a: argparse.Namespace) -> dict[str, Any]:
    """The strand fields a run sets on the trunk's model config (empty for ``--linear``). Raises ValueError for
    ``--extra_delta_rank`` without ``--delta_rank`` and a strand checkpoint to extend."""
    if a.linear:
        return {}
    extra: dict[str, Any] = {"strand_k": a.k, "strand_link_layers": [int(x) for x in a.links.split(",")]}
    if a.team:
        extra["strand_team"] = True
    if a.link_partners != "one":
        extra["strand_link_partners"] = a.link_partners
    if a.band_start or a.merge_layer:
        extra.update(strand_band_start=a.band_start, strand_merge_layer=a.merge_layer,
                     strand_band_embed_scale=a.band_embed_scale)
    if a.delta_rank:
        extra.update(strand_delta_rank=a.delta_rank, strand_delta_targets=a.delta_targets)
    if a.extra_delta_rank:
        if not a.delta_rank or a.init == "scratch" or a.fresh_deltas:
            raise ValueError("--extra_delta_rank needs --delta_rank and a strand checkpoint (not --fresh_deltas)")
        extra["strand_delta_extra_rank"] = a.extra_delta_rank
    return extra


def apply_config_overrides(cfg: KotodamaModelConfig, extra: dict[str, Any]) -> KotodamaModelConfig:
    """``dataclasses.replace(cfg, **extra)``, refusing a field the model config does not have."""
    unknown = sorted(set(extra) - {f.name for f in dataclasses.fields(cfg)})
    if unknown:
        raise ValueError(f"the model config has no field(s) {unknown}: this kotodama model does not support them")
    return dataclasses.replace(cfg, **extra)


def parse_pass_mix(spec: str, required: bool) -> list[float]:
    """--pass_mix as probabilities of 1, 2, ... passes. When ``required`` (--feedback), raises ValueError unless they
    are non-negative and sum to 1."""
    pass_mix = [float(x) for x in spec.split(",")]
    if required and (abs(sum(pass_mix) - 1.0) > 1e-6 or min(pass_mix) < 0):
        raise ValueError(f"--pass_mix {spec} must be probabilities summing to 1")
    return pass_mix


def hear_mask(spec: str, k: int) -> torch.Tensor:
    """--hear 'reader:source,...' -> a (K, K) reader x source mask with ones at the named pairs."""
    hear = torch.zeros(k, k)
    for pair in spec.split(","):
        r_, s_ = (int(x) for x in pair.split(":"))
        if not (0 <= r_ < k and 0 <= s_ < k):
            raise ValueError(f"--hear {spec}: pair {pair} names a strand outside [0, {k})")
        hear[r_, s_] = 1.0
    return hear


def parse_merge_present(spec: str, k: int, has_merge: bool) -> list[int]:
    """--merge_present -> the sorted strand indices merged in team/front episodes. Raises ValueError without a merge
    or for repeated or out-of-range strands."""
    pres = sorted(int(x) for x in spec.split(","))
    if not has_merge or not all(0 <= x < k for x in pres) or len(set(pres)) != len(pres):
        raise ValueError(f"--merge_present {spec}: needs a merge and distinct strands in [0, {k})")
    return pres


def save_steps(total_steps: int, save_every_pct: float) -> set[int]:
    """The steps (1-based counts of steps done) at which weights are saved: every ``save_every_pct`` of the run,
    excluding the end (the final save covers it)."""
    return {max(1, int(round(total_steps * save_every_pct * i))) for i in range(1, int(1 / save_every_pct))}


def live_sources(by_kind: dict[str, list[dict]], kind: str, step: int, total_steps: int) -> list[dict]:
    """The sources of ``kind`` drawn at ``step`` (each from its ``start_pct`` of training on)."""
    return [s for s in by_kind[kind] if step >= int(s["start_pct"] * total_steps)]


def kind_weight(by_kind: dict[str, list[dict]], kind: str, step: int, total_steps: int) -> float:
    """The summed weight of the sources of ``kind`` that are live at ``step``."""
    return sum(s["weight"] for s in live_sources(by_kind, kind, step, total_steps))


def draw_kind(by_kind: dict[str, list[dict]], step: int, *, total_steps: int, routed_from: int, linear: bool,
              seed: int) -> str:
    """This step's kind, drawn by live weight from ``default_rng([seed, step, 3])`` so every rank agrees.

    Routed kinds are left out before ``routed_from`` (except in the linear control); when every live source is
    routed, there is no warm-up phase and they are drawn from the start.
    """
    def w_of(k: str) -> float:
        return kind_weight(by_kind, k, step, total_steps)

    ks = [k for k in KINDS if w_of(k) > 0 and (k not in ROUTED or step >= routed_from or linear)]
    if not ks:      # every source is routed: no warm-up phase
        ks = [k for k in KINDS if w_of(k) > 0]
    w = np.asarray([w_of(k) for k in ks], dtype=np.float64)
    return ks[int(np.random.default_rng([seed, step, 3]).choice(len(ks), p=w / w.sum()))]


def episodes_per_step(kind: str, episodes: int, aware_mult: int, k: int, linear: bool) -> int:
    """Episodes one step takes of ``kind``. Aware episodes are a dozen tokens, so a step takes ``aware_mult`` times
    more of them. In the linear control a strand episode's text becomes about one sequence (own, team, front,
    aware) or K (diet), so a diet step takes K times more to match by text."""
    return episodes * (aware_mult if kind == "aware" else 1) * (k if (linear and kind == "diet") else 1)


def take_episodes(srcs: list[dict], iters: dict[str, Iterator[Any]], n: int, rng: np.random.Generator) -> list[Any]:
    """``n`` episodes, each from a source drawn by weight from ``rng``."""
    w = np.asarray([s["weight"] for s in srcs], dtype=np.float64)
    eps = []
    for _ in range(n):
        s = srcs[int(rng.choice(len(srcs), p=w / w.sum()))]
        eps.append(next(iters[s["name"]]))
    return eps


def replace_partners(eps: list[Episode], replace_p: float, k: int, rng: np.random.Generator
                     ) -> tuple[list[Episode], int]:
    """With chance replace_p per episode, partner r (1..K-1) becomes strand r of another episode in the batch.
    Returns (episodes, the number replaced)."""
    if replace_p <= 0 or len(eps) < 2:
        return eps, 0
    out_, n = [list(e) for e in eps], 0
    for e in range(len(eps)):
        if rng.random() < replace_p:
            r = int(rng.integers(1, k))
            other = (e + int(rng.integers(1, len(eps)))) % len(eps)
            out_[e][r] = eps[other][r]
            n += 1
    return out_, n


def check_episode_tokenizer(config: dict[str, Any], state: dict[str, Any] | None = None) -> None:
    """Strand episodes and their plain-stream partners use the preset language vocabulary."""
    sources = [config]
    if state is not None:
        sources.extend([state.get("config") or {}, kckpt.checked_model_record(state)])
    for source in sources:
        if source.get("tokenizer") not in (None, presets.TOKENIZER_NAME) or source.get("tokenizer_sha256") is not None:
            raise ValueError(f"Strand episode inputs require the {presets.TOKENIZER_NAME} tokenizer")


def trunk_args(config: Path) -> argparse.Namespace:
    """``train.py``'s flags as the trunk config sets them (the model shape and the optimizer settings)."""
    saved = sys.argv
    sys.argv = ["train.py", "--config", str(config)]
    try:
        return ktrain.parse_args()
    finally:
        sys.argv = saved


def main() -> None:
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    a = parse()
    config_path = resolve_config(a.config)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    main_rank = rank == 0
    torch.manual_seed(a.seed)                      # same init on every rank (then broadcast anyway)
    out = Path(a.out)
    a.lane_commit = code_version()
    spec, routes = validate_sources(json.loads(Path(a.sources).read_text()), link_off=a.link_off, team=a.team,
                                    linear=a.linear, delta_rank=a.delta_rank)
    if a.freeze_trunk and a.linear:
        raise ValueError("--freeze_trunk and --linear are exclusive")
    if not a.freeze_trunk and not a.plain_data:
        raise ValueError("--plain_data is required unless --freeze_trunk")
    if a.train_layers and a.freeze_trunk:
        raise ValueError("--train_layers needs the trunk unfrozen (drop --freeze_trunk)")
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps({**vars(a), "sources_spec": spec}, indent=1))

    def log(msg: str) -> None:
        if main_rank:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # ── model ──
    targs = trunk_args(config_path)
    cfg = ktrain.build_model_config(targs)
    check_episode_tokenizer(vars(cfg))
    cfg = apply_config_overrides(cfg, strand_config_overrides(a))
    if a.feedback and a.band_feedback:
        raise ValueError("--feedback and --band_feedback are two forms of one arm; pick one")
    if a.feedback:
        cfg = dataclasses.replace(cfg, latent_feedback=True)
    if a.band_feedback:
        cfg = dataclasses.replace(cfg, strand_band_feedback=True)
    pass_mix = parse_pass_mix(a.pass_mix, required=a.feedback)
    fb = {"passes": 1}            # this step's pass count, read by every forward below
    scratch = a.init == "scratch"
    grow = bool(a.grow_partners)
    if grow and (scratch or a.linear or not a.freeze_trunk or a.fresh_deltas):
        raise ValueError("--grow_partners needs a strand checkpoint as --init and --freeze_trunk (not --linear, "
                         "not --fresh_deltas)")
    if sum([a.grown_links, a.grow_join, a.grown_merge, bool(a.grown_selves)]) > 1:
        raise ValueError("--grown_links, --grow_join, --grown_merge and --grown_selves are separate phases; pick one")
    if a.grown_selves and (grow or scratch or a.linear or not a.freeze_trunk or a.fresh_deltas):
        raise ValueError("--grown_selves needs a grown strand checkpoint as --init and --freeze_trunk")
    if a.grown_merge and (grow or scratch or a.linear or not a.freeze_trunk or a.fresh_deltas):
        raise ValueError("--grown_merge needs a grown strand checkpoint as --init and --freeze_trunk")
    if a.grown_links and (grow or scratch or a.linear or not a.freeze_trunk or a.fresh_deltas):
        raise ValueError("--grown_links needs a grown strand checkpoint as --init and --freeze_trunk")
    if a.grow_join and (grow or scratch or a.linear or not a.freeze_trunk or a.fresh_deltas):
        raise ValueError("--grow_join needs a grown strand checkpoint as --init and --freeze_trunk (not with "
                         "--grow_partners, --linear or --fresh_deltas)")
    if a.grow_join or a.grown_links or a.grown_merge or a.grown_selves:
        _jc = kckpt.load(a.init)["config"]
        if not _jc.get("strand_k_grown"):
            raise ValueError(f"--grow_join: {a.init} has no grown strands (strand_k_grown)")
        if int(_jc["strand_k"]) != a.k:
            raise ValueError(f"--grow_join: the checkpoint has K={_jc['strand_k']}; --k {a.k}")
        cfg = dataclasses.replace(cfg, **{k_: v for k_, v in _jc.items() if k_.startswith("strand_")})
        del _jc
    grown_state = None
    if grow:
        from kotodama.model import strands as kst
        st0 = kckpt.load(a.init)
        check_episode_tokenizer(vars(cfg), st0)
        partners = [[int(x)] for x in a.grow_partners.split(",")]
        gcfg, grown_state = kst.grow_strands(st0["config"], st0["model"], partners, n_new=1)
        if gcfg["strand_k"] != a.k or list(gcfg["strand_link_layers"]) != list(cfg.strand_link_layers):
            raise ValueError(f"--grow_partners: the grown model has K={gcfg['strand_k']}, links "
                             f"{gcfg['strand_link_layers']}; --k {a.k}, --links {a.links}")
        cfg = dataclasses.replace(cfg, **{k_: v for k_, v in gcfg.items() if k_.startswith("strand_")})
        if a.extra_delta_rank:
            # the new self's private part at rank delta_rank + extra: its slice of the extra delta trains beside its
            # slice of the first; the old selves' extra slices stay at B = 0, frozen (their maps are unchanged)
            cfg = dataclasses.replace(cfg, strand_delta_extra_rank=a.extra_delta_rank)
        log(f"grow: {a.init} K={gcfg['strand_k'] - 1} -> {gcfg['strand_k']}; partner table {gcfg['strand_partners']}"
            + (f"; the new self at rank {cfg.strand_delta_rank} + {a.extra_delta_rank}" if a.extra_delta_rank else ""))
        del st0
    model = KotodamaModel(cfg, init_weights=scratch).to(device=dev, dtype=torch.bfloat16)
    state = None
    if grow:
        if a.extra_delta_rank:
            missing, unexpected = model.load_state_dict(grown_state, strict=False)
            bad = [m for m in missing if ".strand_delta_extra." not in m]
            if bad or unexpected:
                raise RuntimeError(f"grow + extra rank: missing {bad[:8]}, unexpected {list(unexpected)[:8]}")
        else:
            model.load_state_dict(grown_state)      # strict: every tensor of the grown model has its place
        del grown_state
        if getattr(model, "strand_merge", None) is not None:
            model.strand_merge.present = list(range(a.k - 1))
    elif not scratch:
        state = kckpt.load(a.init)
        check_episode_tokenizer(vars(cfg), state)
        if a.fresh_deltas:
            dropped = [k_ for k_ in state["model"] if ".strand_delta." in k_]
            for k_ in dropped:
                del state["model"][k_]
            log(f"--fresh_deltas: dropped {len(dropped)} delta tensors from the checkpoint")
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        strand_like = ("strand_links.", "strand_merge.", "strand_embed", "strand_role")
        bad = [m for m in missing if not (m.startswith(strand_like) or ".strand_delta." in m
                                          or ".strand_delta_extra." in m or (a.feedback and m == "feedback_fusion.weight")
                                          or (a.band_feedback and m == "band_feedback_fusion.weight"))]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {bad[:8]}, unexpected {list(unexpected)[:8]}")
        log(f"init from {a.init}: step {state.get('step')}; new params {len(missing)}")
    else:
        log("init: scratch")

    def is_strand_param(n: str) -> bool:
        return (n.startswith(("strand_links.", "strand_merge.", "strand_embed", "strand_role")) or ".strand_delta." in n
                or ".strand_delta_extra." in n)

    if a.hear and not a.linear:
        hear = hear_mask(a.hear, a.k)
        model.strand_hear = hear.to(dev)
        log(f"hearing mask (reader x source):\n{hear.int().tolist()}")
    if a.merge_present:
        pres = parse_merge_present(a.merge_present, a.k, getattr(model, "strand_merge", None) is not None)
        model.strand_merge.present = pres
        log(f"merge over strands {pres} alone (strand_merge.present)")
    named = dict(model.named_parameters())
    for n, p in named.items():
        p.requires_grad_(not is_strand_param(n))
    muon_opt, adamw_opt = build_hybrid_optimizer(
        model, muon_lr=targs.muon_lr * a.trunk_lr_mult, muon_momentum=targs.muon_momentum, muon_weight_decay=targs.muon_weight_decay,
        muon_ns_iterations=targs.muon_ns_iterations, muon_ns_coefficients=targs.muon_ns_coefficients,
        muon_distributed=getattr(targs, "muon_distributed", False), adamw_lr=targs.adamw_lr * a.trunk_lr_mult,
        adamw_betas=(targs.adamw_beta1, targs.adamw_beta2), adamw_weight_decay=targs.adamw_weight_decay,
        adamw_no_decay_norms=getattr(targs, "adamw_no_decay_norms", False),
        muon_fp32_master=getattr(targs, "muon_fp32_master", False))
    if state is not None and "muon_optimizer" in state and not a.freeze_trunk:
        muon_opt.load_state_dict(state["muon_optimizer"])
        adamw_opt.load_state_dict(state["adamw_optimizer"])
    del state
    if a.freeze_trunk:
        for n, p in named.items():
            if not is_strand_param(n):
                p.requires_grad_(False)
    if a.train_layers:
        lo, hi = (int(x) for x in a.train_layers.split("-"))
        band = tuple(f"layers.{i}." for i in range(lo, hi + 1))
        n_band = 0
        for n, p in named.items():
            if not is_strand_param(n) and not n.startswith(band):
                p.requires_grad_(False)
            elif not is_strand_param(n):
                n_band += p.numel()
        log(f"train_layers {lo}-{hi}: {n_band / 1e6:.1f}M trunk parameters train (lr x{a.trunk_lr_mult}), the rest frozen")
    link_params = [p for n, p in named.items() if n.startswith("strand_links.")]
    merge_params = [p for n, p in named.items() if n.startswith("strand_merge.")]
    delta_params = [p for n, p in named.items() if ".strand_delta." in n]
    if a.extra_delta_rank:
        # the checkpoint's deltas stay as trained; the extra deltas are what the delta route trains
        for p_ in delta_params:
            p_.requires_grad_(False)
        delta_params = [p for n, p in named.items() if ".strand_delta_extra." in n]
        log(f"extra deltas: {len(delta_params)} tensors train; the checkpoint's deltas are frozen")
    groups: list[dict[str, Any]] = []
    join_guard: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []   # (name, param, keep mask, old copy)
    restore_rows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []   # (param, frozen mask, value) put back each step
    # The links' r_ema buffers (the write scale) update in every training-mode forward, from every row. In the grow
    # modes they belong to the old strands' links, so they are held at their loaded values: otherwise the new
    # strand's rows would move the old strands' write scale.
    frozen_bufs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    if grow or a.grow_join or a.grown_links or a.grown_merge or a.grown_selves:
        frozen_bufs = [(n, b, b.detach().clone()) for n, b in model.named_buffers() if n.endswith(".r_ema")]
        log(f"holding {len(frozen_bufs)} link r_ema buffers at their loaded values")
    if a.grown_links:
        for p_ in named.values():
            p_.requires_grad_(False)
        delta_params, merge_params = [], []
        alpha = [l.alpha for l in model.strand_links.values()]
        rest = [p for n, p in model.strand_links.named_parameters() if not n.endswith("alpha")]
        link_params = alpha + rest
        for p_ in link_params:
            p_.requires_grad_(True)
        groups += [{"params": rest, "lr": a.link_lr, "weight_decay": 0.0},
                   {"params": alpha, "lr": a.alpha_lr, "weight_decay": 0.0}]
        # every private tensor must come out as it went in (deltas, rows, merge): checked at each eval
        for n, p_ in named.items():
            if ".strand_delta." in n or n.startswith(("strand_embed", "strand_role", "strand_merge.")):
                full = torch.ones_like(p_, dtype=torch.bool)
                join_guard.append((n, p_, full, p_.detach()[full].clone()))   # the check compares the masked view
        log(f"grown_links: K={a.k}; training {len(rest)} link tensors and {len(alpha)} alphas; "
            f"{len(join_guard)} private tensors frozen and guarded")
    elif a.grown_selves:
        selves = sorted({int(x) for x in a.grown_selves.split(",")})
        k_base = a.k - int(cfg.strand_k_grown or 0)
        if not all(0 <= j < a.k for j in selves):
            raise ValueError(f"--grown_selves {a.grown_selves}: strands in [0, {a.k})")
        for p_ in named.values():
            p_.requires_grad_(False)
        delta_params, link_params, merge_params = [], [], []
        for n, p_ in named.items():
            if not (".strand_delta." in n or ".strand_delta_extra." in n):
                continue
            grown_t = n.endswith(("A_grow", "B_grow"))
            rows_here = [j - k_base for j in selves if j >= k_base] if grown_t else [j for j in selves if j < k_base]
            if ".strand_delta_extra." in n:
                # the extra delta exists for every strand, B at zero; a self whose extra B never trained keeps its
                # capacity: its extra rows stay frozen and have no effect
                b_ = named[n.rsplit(".", 1)[0] + (".B_grow" if grown_t else ".B")]
                rows_here = [r for r in rows_here if bool(b_[r].any())]
            frozen = torch.ones_like(p_, dtype=torch.bool)
            for r in rows_here:
                frozen[r] = False
            if not rows_here:
                join_guard.append((n, p_, frozen, p_.detach()[frozen].clone()))
                continue
            keep = (~frozen).to(p_.dtype)
            p_.requires_grad_(True)
            p_.register_hook(lambda g, m=keep: g * m)
            delta_params.append(p_)
            if frozen.any():
                join_guard.append((n, p_, frozen, p_.detach()[frozen].clone()))
                restore_rows.append((p_, frozen, p_.detach()[frozen].clone()))
        log(f"grown_selves {selves}: training their rows of {len(delta_params)} delta tensors; {len(restore_rows)} "
            f"tensors' other rows restored after every step; links, merge, rows and trunk frozen")
    elif a.grown_merge:
        # the merge alone (--merge_present picks who is merged); links, deltas, rows and trunk frozen
        for p_ in named.values():
            p_.requires_grad_(False)
        delta_params, link_params = [], []
        merge_params = [p for n, p in named.items() if n.startswith("strand_merge.")]
        # A grown self starts with zero merge input columns and a zero output row. With only grown selves present,
        # the merge's hidden layer is then zero and no gradient reaches it (grad_norm 0: a dead start). Such selves
        # start from the old selves' mean columns and row (identical starts: each self's logit gradient still
        # follows its own row's state, so they part).
        pres = list(model.strand_merge.present) if model.strand_merge.present is not None else list(range(a.k))
        up_w, down_w = model.strand_merge.up.weight, model.strand_merge.down.weight
        d_ = up_w.shape[1] // a.k
        old_ = [j for j in range(a.k) if j not in pres]
        with torch.no_grad():
            for j in pres:
                cols = up_w[:, j * d_:(j + 1) * d_]
                if old_ and not cols.any() and not down_w[j].any():
                    cols.copy_(torch.stack([up_w[:, i * d_:(i + 1) * d_] for i in old_]).mean(0))
                    down_w[j].copy_(down_w[old_].mean(0))
                    log(f"grown_merge: strand {j}'s merge slices were zero; started from the mean of strands {old_}")
        for p_ in merge_params:
            p_.requires_grad_(True)
        groups.append({"params": merge_params, "lr": a.link_lr, "weight_decay": 0.0})
        for n, p_ in named.items():
            if (".strand_delta" in n or n.startswith(("strand_embed", "strand_role", "strand_links."))):
                full = torch.ones_like(p_, dtype=torch.bool)
                join_guard.append((n, p_, full, p_.detach()[full].clone()))
        log(f"grown_merge: K={a.k}; training {len(merge_params)} merge tensors; {len(join_guard)} tensors frozen and "
            "guarded")
    elif a.grow_join:
        for p_ in named.values():
            p_.requires_grad_(False)
        k_new = int(cfg.strand_k_grown)
        k_old = a.k - k_new
        delta_params = [p for n, p in named.items() if n.endswith(GROW_DELTAS)]
        rows_ = [p for n, p in named.items() if n in ("strand_embed_grow", "strand_role_grow")]
        link_params, merge_params = [], []
        for n, p_ in named.items():
            frozen = torch.ones_like(p_, dtype=torch.bool)
            if n.endswith(".src_k"):                       # (K, D): row j = source j's key vector
                frozen[k_old:] = False
                link_params.append(p_)
            elif n == "strand_merge.up.weight":            # (mlp, K * D): strand j's input columns
                d_ = p_.shape[1] // a.k
                frozen[:, k_old * d_:] = False
                merge_params.append(p_)
            elif n == "strand_merge.down.weight":          # (K, mlp): strand j's logit row
                frozen[k_old:] = False
                merge_params.append(p_)
            else:
                continue
            keep = (~frozen).to(p_.dtype)
            p_.requires_grad_(True)                        # a hook needs a tensor that requires grad
            p_.register_hook(lambda g, m=keep: g * m)
            join_guard.append((n, p_, frozen, p_.detach()[frozen].clone()))
        for p_ in rows_ + link_params + merge_params:
            p_.requires_grad_(True)
        groups += [{"params": rows_, "lr": a.link_lr, "weight_decay": 0.0},
                   {"params": link_params + merge_params, "lr": a.link_lr, "weight_decay": 0.0}]
        log(f"grow_join: K={a.k} ({k_old} old + {k_new} new); training the new strand's {len(rows_)} row and "
            f"{len(delta_params)} delta tensors, and its slices of {len(link_params)} src_k and "
            f"{len(merge_params)} merge tensors (old slices masked)")
    elif grow:
        # only the new strand's own tensors: everything else stays as it was (frozen trunk, links, merge, old selves)
        for p_ in named.values():
            p_.requires_grad_(False)
        delta_params = [p for n, p in named.items() if n.endswith(GROW_DELTAS)]
        rows_ = [p for n, p in named.items() if n in ("strand_embed_grow", "strand_role_grow")]
        for p_ in rows_:
            p_.requires_grad_(True)
        groups.append({"params": rows_, "lr": a.link_lr, "weight_decay": 0.0})
        link_params, merge_params = [], []
        if a.link_off:
            model.strand_cut = True
        log(f"grow: training {len(rows_)} row tensors and {len(delta_params)} delta tensors of the new strand")
    elif not a.linear:
        model.strand_embed.requires_grad_(True)
        groups.append({"params": [model.strand_embed], "lr": a.link_lr, "weight_decay": 0.0})
        alpha = [l.alpha for l in model.strand_links.values()]
        rest = [p for n, p in model.strand_links.named_parameters() if not n.endswith("alpha")]
        if a.link_off:
            model.strand_cut = True
        else:
            for p in link_params:
                p.requires_grad_(True)
            groups += [{"params": rest, "lr": a.link_lr, "weight_decay": 0.0},
                       {"params": alpha, "lr": a.alpha_lr, "weight_decay": 0.0}]
        if merge_params:
            for p in merge_params:
                p.requires_grad_(True)
            groups.append({"params": merge_params, "lr": a.link_lr, "weight_decay": 0.0})
    strand_opt = MasterAdamW(groups, lr=a.link_lr, betas=(0.9, 0.98), weight_decay=0.0) if groups else None
    # Deltas that no source's route reaches stay out of the optimizer and are guarded. Otherwise the gradient sync
    # fills their missing grads with zeros, and StrandDeltaMuon's weight decay shrinks them on every step of a run
    # that never trains them, which erodes what the selves had stored.
    if delta_params and not any(r == "all" or "deltas" in r.split("+") for r in routes.values()):
        for n, p_ in named.items():
            if ".strand_delta" in n:
                p_.requires_grad_(False)
                full = torch.ones_like(p_, dtype=torch.bool)
                join_guard.append((n, p_, full, p_.detach()[full].clone()))
        log(f"no route reaches the deltas: {len(delta_params)} delta tensors frozen and guarded (no weight decay)")
        delta_params = []
    delta_opt = None
    if delta_params:
        for p in delta_params:
            p.requires_grad_(True)
        delta_opt = StrandDeltaMuon(delta_params, lr=a.delta_lr, joint=False,
                                    weight_decay=targs.muon_weight_decay if a.delta_wd < 0 else a.delta_wd,
                                    ns_coefficients=getattr(targs, "muon_ns_coefficients", None))
    for opt in (strand_opt, delta_opt):
        if opt is not None:
            for g in opt.param_groups:
                g["base_lr"] = g["lr"]
    resume_step, resume_tok = 0, (0.0, 0.0)
    if a.resume:
        rs = torch.load(a.resume, map_location="cpu", weights_only=False)
        check_episode_tokenizer(vars(cfg), rs)
        model.load_state_dict(rs["model"], strict=True)
        for nm_, opt_ in (("muon_optimizer", muon_opt), ("adamw_optimizer", adamw_opt),
                          ("strand_optimizer", strand_opt), ("delta_optimizer", delta_opt)):
            if opt_ is None:
                continue
            if rs.get(nm_) is None:
                raise SystemExit(f"--resume {a.resume}: no {nm_} in the state (not a full-state save?)")
            opt_.load_state_dict(rs[nm_])
        resume_step = int(rs["step"])
        resume_tok = (float(rs.get("strand_tokens", 0.0)), float(rs.get("plain_tokens", 0.0)))
        if rs.get("args", {}).get("total_steps") not in (None, a.total_steps):
            log(f"resume: the saved run had total_steps {rs['args']['total_steps']}, this one {a.total_steps} "
                "(a branch: the LR schedule follows this run's flags from the resumed step)")
        log(f"resume from {a.resume}: step {resume_step}")
        del rs
    from torch import _dynamo
    _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)
    model.compile_regions(scope="layer")
    train_params = [p for p in model.parameters() if p.requires_grad]
    for p in model.parameters():
        dist.broadcast(p.data, 0)
    n_trunk = sum(p.numel() for n, p in named.items() if not is_strand_param(n))
    log(f"params: trunk {n_trunk / 1e6:.1f}M (trains: {not a.freeze_trunk}); links {sum(p.numel() for p in link_params) / 1e6:.2f}M; "
        f"merge {sum(p.numel() for p in merge_params) / 1e6:.2f}M; deltas {sum(p.numel() for p in delta_params) / 1e6:.1f}M")

    def allreduce_grads(bucket_bytes: int = 256 << 20) -> None:
        bucket: list[torch.Tensor] = []
        size = 0

        def flush() -> None:
            nonlocal bucket, size
            if bucket:
                flat = torch.cat([g.reshape(-1).float() for g in bucket])
                dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                o = 0
                for g in bucket:
                    g.copy_(flat[o:o + g.numel()].view_as(g)); o += g.numel()
            bucket, size = [], 0

        for p in train_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            bucket.append(p.grad); size += p.grad.numel() * 4
            if size >= bucket_bytes:
                flush()
        flush()

    # ── in-loop crossing gauge (prompt rows; the scoring of kotodama.eval.strands_probes) ──
    hfx_rows: list[dict] = []
    hfx_tok = None
    hfx_cache: dict[str, int] = {}
    hfx_scenes: dict = {}
    if a.inloop_hfx and not a.linear:
        hfx_tok = presets.load_tokenizer(presets.tokenizer_for(cfg))
        all_rows = [json.loads(x) for x in Path(a.inloop_hfx).read_text().splitlines() if x.strip()]
        if not all_rows:
            raise ValueError(f"--inloop_hfx {a.inloop_hfx}: no rows")
        hfx_rows = all_rows[rank::world]
        hfx_scenes = hfx_scene_info(all_rows)   # whole battery: a strided shard splits each scene's two rows
        log(f"in-loop hfx gauge: {len(all_rows)} rows ({len(hfx_rows)} on this rank) from {a.inloop_hfx}")

    # ── data ──
    L = 4096 if a.linear else a.strand_len
    iters: dict[str, Iterator[Any]] = {}
    held: dict[str, list[Path]] = {}
    held_slots: dict[str, list[int] | None] = {}
    for i, s in enumerate(spec):
        if s["kind"] == "team":
            if not a.team_data:
                raise ValueError("a team source needs --team_data")
            it = window_episodes(a.team_data, a.k, rank, world, a.seed + i + 1_000_003 * resume_step, a.strand_len)
        else:
            d = Path(s["linear_dir"] if (a.linear and s.get("linear_dir")) else s["dir"])
            tr = d / "train" if (d / "train").is_dir() else d
            k_src = 1 if (a.linear and s.get("linear_dir")) else a.k
            slots = s.get("slots")
            if slots is not None and not a.linear:
                # a source built for fewer strands than the model (a K = 4 shard on a grown model, or one strand's
                # text): the shard's rows go to these model strands, and every other strand's row is blank
                slots = [int(x) for x in slots]
                if len(set(slots)) != len(slots) or not all(0 <= x < a.k for x in slots):
                    raise ValueError(f"source {s['name']}: slots={slots} must be distinct strands in [0, {a.k})")
                k_src = len(slots)
            it = iter_episodes(load_episode_shards(tr), k_src, rank, world, a.seed + 101 * i + 1_000_003 * resume_step)
            if slots is not None and not a.linear:
                it = place_rows(it, slots, a.k)
            hd = Path(s["heldout_dir"]) if s.get("heldout_dir") else Path(s["dir"]) / "heldout"
            # held-out loss for own and diet sources (a diet's held-out windows: the divergence alarm of a self's
            # imprint, read cut and live like the rest)
            if s["kind"] in ("own", "diet") and hd.is_dir() and not a.linear:
                held[s["name"]] = load_episode_shards(hd)
                held_slots[s["name"]] = slots if isinstance(slots, list) else None
        if a.linear and not s.get("linear_dir"):
            it = (seq for ep in it for seq in to_linear(s["kind"], ep))
        iters[s["name"]] = it
    by_kind: dict[str, list[dict]] = {k: [s for s in spec if s["kind"] == k] for k in KINDS}
    kind_w = {k: sum(s["weight"] for s in v) for k, v in by_kind.items()}
    plain_iter = None
    if not a.freeze_trunk:
        plain = TokenizedDataset(a.plain_data, seq_len=4096, rank=rank, world_size=world,
                                 seed=a.plain_seed + resume_step, doc_masking=True)
        plain_iter = iter(plain)
    rng_ep = np.random.default_rng([a.seed, rank, 7] + ([resume_step] if resume_step else []))
    routed_from = int(a.routed_start_pct * a.total_steps)

    def take(kind: str, step: int) -> list[Any]:
        srcs = live_sources(by_kind, kind, step, a.total_steps)
        n = episodes_per_step(kind, a.episodes, a.aware_mult, a.k, a.linear)
        return take_episodes(srcs, iters, n, rng_ep)

    def group_ce(hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        hs = hidden[:, :-1].reshape(-1, hidden.shape[-1])
        ys = labels[:, 1:].reshape(-1)
        if model.fused_linear_ce_loss is not None and model.training:
            return model.fused_linear_ce_loss(model.get_lm_head_weight(), hs.contiguous(), ys.contiguous()).loss
        return F.cross_entropy(F.linear(hs, model.get_lm_head_weight()).float(), ys, ignore_index=-100)

    def strand_forward(sb: dict[str, torch.Tensor], hidden: bool = False) -> dict[str, Any]:
        kw = dict(strand_ticks=sb["ticks"].to(dev), strand_valid=sb["valid"].to(dev), feedback_passes=fb["passes"])
        if hidden:
            return model(sb["input_ids"].to(dev, non_blocking=True), return_hidden=True, **kw)
        return model(sb["input_ids"].to(dev, non_blocking=True), labels=sb["labels"].to(dev), **kw)

    def team_losses(sb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if a.merge_layer:   # the diamond: merged mid-stack; members have no output of their own here
            o = model(sb["input_ids"].to(dev, non_blocking=True), strand_ticks=sb["ticks"].to(dev),
                      strand_valid=sb["valid"].to(dev), return_hidden=True, strand_merge_mid=True,
                      feedback_passes=fb["passes"] if a.band_feedback else 1)
            lab0 = sb["labels"].to(dev).view(-1, a.k, sb["labels"].shape[-1])[:, 0]
            t_loss = group_ce(o["hidden"], lab0)
            return t_loss, torch.zeros_like(t_loss), o["merge_w"]
        h = strand_forward(sb, hidden=True)["hidden"]
        merged, w = model.strand_merge(h)
        lab = sb["labels"].to(dev)
        lab0 = lab.view(-1, a.k, lab.shape[-1])[:, 0]
        lab_all = lab0[:, None].expand(-1, a.k, -1).reshape(lab.shape)
        return group_ce(merged, lab0), group_ce(h, lab_all), w

    def route_params(route: str) -> list[torch.Tensor]:
        parts = {"links": link_params, "merge": merge_params, "deltas": delta_params,
                 "embed": ([model.strand_embed] + ([model.strand_embed_grow] if hasattr(model, "strand_embed_grow")
                                                    else [])) if not a.linear else []}
        return [p for r in route.split("+") for p in parts[r] if p.requires_grad]

    def backward_by_route(loss: torch.Tensor, kind: str) -> None:
        if routes[kind] == "all":
            loss.backward()
        elif routes[kind] == "all-deltas":
            kept = [None if p.grad is None else p.grad.clone() for p in delta_params]
            loss.backward()
            for p, g in zip(delta_params, kept):
                p.grad = g
        else:
            ps = route_params(routes[kind])
            if ps:          # empty in the links-cut arm for a links-only route: nothing to train
                routed_backward(loss, ps)

    def routed_backward(loss: torch.Tensor, params: list[torch.Tensor]) -> None:
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        for p, g in zip(params, gs):
            if g is not None:
                p.grad = g.to(p.dtype) if p.grad is None else p.grad + g.to(p.dtype)

    # A parameter with weight decay that no route reaches would decay without training: the gradient sync zero-fills
    # its grad, and every decoupled-decay optimizer then shrinks it each step. Announce any such group at start.
    reached: set[int] = set()
    for r_ in set(routes.values()):
        if r_ in ("all", "all-deltas"):
            skip = {id(p_) for p_ in delta_params} if r_ == "all-deltas" else set()
            reached |= {id(p_) for p_ in model.parameters() if p_.requires_grad and id(p_) not in skip}
        else:
            reached |= {id(p_) for p_ in route_params(r_)}
    if not a.freeze_trunk:          # the plain half trains the trunk
        reached |= {id(p_) for n_, p_ in named.items() if not is_strand_param(n_) and p_.requires_grad}
    name_of = {id(p_): n_ for n_, p_ in named.items()}
    stepped = [("strand", strand_opt), ("delta", delta_opt)] + ([] if a.freeze_trunk else
                                                                [("muon", muon_opt), ("adamw", adamw_opt)])
    for oname, opt in stepped:
        if opt is None:
            continue
        for gi, g_ in enumerate(opt.param_groups):
            if float(g_.get("weight_decay", 0.0)) <= 0:
                continue
            idle = [name_of.get(id(p_), "?") for p_ in g_["params"] if p_.requires_grad and id(p_) not in reached]
            if idle:
                log(f"WARNING: {oname} optimizer group {gi} (weight_decay {g_['weight_decay']}): {len(idle)} tensors "
                    f"no route reaches will decay without training, e.g. {idle[:4]}")

    best_heldout = [float("inf")]

    @torch.no_grad()
    def evaluate() -> dict[str, float]:
        for n_, p_, frozen_, old_ in join_guard:      # guarded private tensors (grow modes, untrained deltas) must not move
            if not torch.equal(p_.detach()[frozen_], old_):
                raise RuntimeError(f"guarded tensor {n_} changed")
        for n_, b_, v_ in frozen_bufs:
            if not torch.equal(b_, v_):
                raise RuntimeError(f"held buffer {n_} changed")
        if a.linear or not (held or hfx_rows):
            return {}
        model.eval()
        res: dict[str, float] = {}
        for name, shards in held.items():
            tot = torch.zeros(4, device=dev, dtype=torch.float64)
            hs = held_slots.get(name)
            it = iter_episodes(shards, len(hs) if hs else a.k, rank, world, seed=0, loop=False)
            if hs:
                it = place_rows(it, hs, a.k)
            n_done = 0
            while n_done < max(1, a.eval_episodes // world):
                eps = [ep for ep, _ in zip(it, range(a.episodes))]
                if not eps:
                    break
                b = collate_episodes(eps, a.strand_len)
                n_t = (b["labels"][:, 1:] != -100).sum().item()
                for j, mode in enumerate(("live", "cut")):
                    model.strand_cut = a.link_off or mode == "cut"
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = strand_forward(b)
                    tot[2 * j] += o["loss"].float() * n_t
                    tot[2 * j + 1] += n_t
                n_done += len(eps)
            dist.all_reduce(tot)
            live, cut = (tot[0] / tot[1]).item(), (tot[2] / tot[3]).item()
            res.update({f"eval/{name}/live": live, f"eval/{name}/cut": cut, f"eval/{name}/cut_cost": cut - live})
        if hfx_rows:
            model.strand_cut = a.link_off
            out_rows = score_rows(model, hfx_tok, hfx_rows, a.k, dev, batch=8, pad_to=128, cand_cache=hfx_cache,
                                  feedback_passes=2 if (a.feedback or a.band_feedback) else 1)
            sums = hfx_loop_sums(hfx_rows, out_rows)
            t = torch.tensor([sums["cross0"][0], sums["cross0"][1], sums["resample0"][0], sums["resample0"][1]],
                             device=dev, dtype=torch.float64)
            dist.all_reduce(t)
            if t[1] > 0 and t[3] > 0:
                s_c, s_r = (t[0] / t[1]).item(), (t[2] / t[3]).item()
                res.update({"eval/hfx_loop/s_cross0": s_c, "eval/hfx_loop/s_resample0": s_r,
                            "eval/hfx_loop/rbind": s_c - s_r})
            # per queried strand: R-bind cancels the unkeyed store, and the split shows it
            byq = hfx_loop_sums_by_q(hfx_rows, out_rows, hfx_scenes)
            tq = torch.tensor([byq.get((c, q), (0.0, 0))[i] for q in (1, 2, 3) for c in ("cross0", "resample0")
                               for i in (0, 1)], device=dev, dtype=torch.float64)
            dist.all_reduce(tq)
            rq = {}
            for j, q in enumerate((1, 2, 3)):
                cs, cn, rs, rn = tq[4 * j:4 * j + 4].tolist()
                if cn > 0 and rn > 0:
                    rq[q] = cs / cn - rs / rn
                    res[f"eval/hfx_loop/rbind_s{q}"] = rq[q]
            if len(rq) == 3:
                unkeyed = -(rq[1] + rq[2])
                res.update({"eval/hfx_loop/unkeyed": unkeyed, "eval/hfx_loop/keyed": rq[3] - unkeyed})
            # per source on raw log-probs: defined under rotation and the joint link
            src = hfx_loop_source_sums(hfx_rows, out_rows, hfx_scenes)
            ts = torch.tensor([src.get(key, (0.0, 0))[i] for key in HFX_SOURCE_KEYS for i in (0, 1)],
                              device=dev, dtype=torch.float64)
            dist.all_reduce(ts)
            red = {key: (ts[2 * n].item(), int(ts[2 * n + 1].item())) for n, key in enumerate(HFX_SOURCE_KEYS)}
            res.update({f"eval/hfx_loop/{k}": v for k, v in hfx_source_reads(red).items()})
        model.strand_cut = a.link_off
        model.train()
        return res

    sched = HybridScheduler(muon_opt, adamw_opt, warmup_steps=a.warmup_steps, total_steps=a.total_steps,
                            decay_start_pct=1.0 - a.decay_pct, decay_type="cosine")
    floor_steps = int(a.floor_pct * a.total_steps)
    save_at = save_steps(a.total_steps, a.save_every_pct)
    log(f"kinds {json.dumps({k: round(v, 3) for k, v in kind_w.items() if v})}; routed kinds from step {routed_from}; "
        f"{a.total_steps} steps; saves at {sorted(save_at)}")

    # ── train ──
    model.train()
    t0, (tok_strand, tok_plain) = time.time(), resume_tok
    bad_steps = 0
    acc: dict[str, list[float]] = {}
    stable_last = int(round(a.total_steps * (1.0 - a.decay_pct))) - 1     # the last step at the stable LR

    def full_state(step_done: int) -> dict:
        return {"model": model.state_dict(), "step": step_done, "strand_tokens": tok_strand, "plain_tokens": tok_plain,
                "config": dataclasses.asdict(cfg), "muon_optimizer": muon_opt.state_dict(),
                "adamw_optimizer": adamw_opt.state_dict(),
                "strand_optimizer": strand_opt.state_dict() if strand_opt is not None else None,
                "delta_optimizer": delta_opt.state_dict() if delta_opt is not None else None, "args": vars(a)}

    def save_atomic(obj: dict, path: Path) -> None:
        tmp = path.with_name(path.name + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)

    for step in range(resume_step, a.total_steps):
        sched.step(step)
        mult = sched.get_lr_multiplier(step)
        # one draw per step from (seed, step): every rank agrees
        fb["passes"] = (int(np.random.default_rng([a.seed, step, 11]).choice(len(pass_mix), p=pass_mix)) + 1
                        if (a.feedback or a.band_feedback) else 1)
        for opt in (strand_opt, delta_opt):
            if opt is not None:
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * mult
        if not a.linear and not a.link_off:
            for l in model.strand_links.values():
                l.floor = a.floor if step < floor_steps else 0.0
        kind = draw_kind(by_kind, step, total_steps=a.total_steps, routed_from=routed_from, linear=a.linear,
                         seed=a.seed)
        m: dict[str, float] = {}
        if plain_iter is not None:
            # --plain_micro splits the plain half into accumulated micro-batches (a shape whose plain_mb x 4096 does
            # not fit in one forward); each micro's mean loss is scaled by nb / plain_mb, so the step's gradient is
            # the mean over all plain_mb sequences. One micro (the default) runs the unscaled loss.
            micro = a.plain_micro if a.plain_micro > 0 else a.plain_mb
            n_micro = -(-a.plain_mb // micro)
            plain_losses: list[float] = []
            for mi in range(n_micro):
                nb = min(micro, a.plain_mb - mi * micro)
                pb = collate_packed([next(plain_iter) for _ in range(nb)])
                cu = pb["cu_seqlens"].to(dev)
                torch._dynamo.maybe_mark_dynamic(cu, 0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    po = model(pb["input_ids"].to(dev), labels=pb["input_ids"].to(dev), cu_seqlens=cu,
                               max_seqlen=4096, position_ids=pb["position_ids"].to(dev),
                               feedback_passes=fb["passes"])
                if n_micro == 1:
                    po["loss"].backward()
                else:
                    (po["loss"] * (nb / a.plain_mb)).backward()
                plain_losses.append(po["loss"].detach().float().item() * nb / a.plain_mb)
                del po, pb, cu
            m["plain"] = plain_losses[0] if n_micro == 1 else sum(plain_losses)
            tok_plain += a.plain_mb * 4096 * world
        eps = take(kind, step)
        n_rep = 0
        if kind == "own" and not a.linear:
            eps, n_rep = replace_partners(eps, a.replace_p, a.k, rng_ep)
        # Pad to a multiple of 128 (flex attention's block): a batch shorter than one block (aware episodes are ~20
        # tokens) gives NaN link gradients, and bucketed lengths keep the compiled regions' shapes few.
        need = max(len(st[0]) for ep in eps for st in ep)
        sb = collate_episodes(eps, min(L, -(-need // 128) * 128))

        def strand_step(kind: str, sb: dict[str, torch.Tensor]) -> dict[str, float]:
            # Every tensor that references this step's graph lives in this frame and dies at return. A routed backward
            # (autograd.grad to a parameter subset) runs only the nodes on the path to those parameters; the other
            # nodes' saved activations stay alive while anything references the graph, so a loss kept in a loop
            # variable would hold a whole strand forward's activations into the next step's plain half.
            m: dict[str, float] = {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if a.linear:
                    so = model(sb["input_ids"].to(dev, non_blocking=True), labels=sb["labels"].to(dev))
                    so["loss"].backward()
                    m[kind] = so["loss"].detach().float().item()
                elif kind == "own":
                    so = strand_forward(sb)
                    backward_by_route(so["loss"], "own")
                    m["own"] = so["loss"].detach().float().item()
                elif kind == "team":
                    t_loss, o_loss, w = team_losses(sb)
                    backward_by_route(t_loss + a.own_weight * o_loss, "team")
                    m.update(team=t_loss.detach().float().item(), team_own=o_loss.detach().float().item(),
                             team_wmax=float(w.max(-1).values.mean()))
                elif kind == "diet":
                    model.strand_cut = True
                    so = strand_forward(sb)
                    backward_by_route(so["loss"], "diet")
                    model.strand_cut = a.link_off
                    m["diet"] = so["loss"].detach().float().item()
                elif kind == "aware":
                    so = strand_forward(sb)
                    backward_by_route(so["loss"], "aware")
                    m["aware"] = so["loss"].detach().float().item()
                elif kind == "calib":
                    # "a self knows what isn't its own": at the marked value token of every non-owner row,
                    # KL(teacher || student) over the vocab, where the teacher is the same strand with its delta
                    # off (the trunk's prior). Links cut; gradient to the deltas (route).
                    model.strand_cut = True
                    lab = sb["labels"].to(dev)[:, 1:]
                    sel = lab != -100
                    W_ = model.get_lm_head_weight()
                    with torch.no_grad():
                        model.strand_delta_off = True
                        try:
                            ht = strand_forward(sb, hidden=True)["hidden"][:, :-1][sel]
                        finally:
                            model.strand_delta_off = False
                        lt = torch.log_softmax(F.linear(ht.float(), W_.float()), -1)
                    hs = strand_forward(sb, hidden=True)["hidden"][:, :-1][sel]
                    ls = torch.log_softmax(F.linear(hs.float(), W_.float()), -1)
                    c_loss = (lt.exp() * (lt - ls)).sum(-1).mean()
                    backward_by_route(c_loss, "calib")
                    model.strand_cut = a.link_off
                    m["calib"] = c_loss.detach().float().item()
                    m["calib_top1_agree"] = float((lt.argmax(-1) == ls.argmax(-1)).float().mean())
                    del ht, hs, lt, ls, c_loss
                elif kind == "front":
                    t_loss, o_loss, w = team_losses(sb)
                    backward_by_route(t_loss + a.own_weight * o_loss, "front")
                    m.update(front=t_loss.detach().float().item(), front_own=o_loss.detach().float().item(),
                             front_wmax=float(w.max(-1).values.mean()))
            return m

        m.update(strand_step(kind, sb))
        tok_strand += float(sb["valid"].sum()) * world
        allreduce_grads()
        if not a.linear and not a.link_off:
            for l in model.strand_links.values():
                dist.all_reduce(l.r_ema, op=dist.ReduceOp.AVG)
        gn = torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        finite = bool(torch.isfinite(gn)) and all(math.isfinite(v) for v in m.values())
        if not finite:
            # every rank sees the same averaged grads, so every rank skips together
            bad_steps += 1
            bad = [n for n, p in named.items() if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
            log(f"NON-FINITE step {step} [{kind}]: losses {m}; grad_norm {float(gn)}; {len(bad)} params with "
                f"non-finite grads, first: {bad[:6]}; skipping the step ({bad_steps}/{a.max_bad_steps})")
            if bad_steps >= a.max_bad_steps:
                raise RuntimeError(f"{bad_steps} non-finite steps; last at step {step} [{kind}]")
        else:
            if not a.freeze_trunk:
                muon_opt.step(); adamw_opt.step()
            for opt in (strand_opt, delta_opt):
                if opt is not None:
                    opt.step()
            if restore_rows:      # --grown_selves: weight decay and the step's rescale never move the other selves
                with torch.no_grad():
                    for p_, fz, old in restore_rows:
                        p_.data[fz] = old.to(p_.dtype)
        for opt in (muon_opt, adamw_opt, strand_opt, delta_opt):
            if opt is not None:
                opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for _, b_, v_ in frozen_bufs:
                b_.copy_(v_)
        for k_, v in m.items():
            acc.setdefault(k_, []).append(v)
        if n_rep:
            acc.setdefault("replaced", []).append(n_rep / len(eps))

        if step % a.log_every == 0 or step == a.total_steps - 1:
            el = time.time() - t0
            metrics = {f"train/{k_}": float(np.mean(v)) for k_, v in acc.items()}
            acc = {}
            metrics.update({"train/grad_norm": float(gn), "train/lr_mult": mult, "train/strand_tokens": tok_strand,
                            "train/plain_tokens": tok_plain, "perf/tok_per_s": (tok_strand + tok_plain) / max(el, 1e-6),
                            "perf/mem_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                            "perf/mem_now_gb": torch.cuda.memory_allocated() / 2**30})
            torch.cuda.reset_peak_memory_stats()
            if delta_params and step % 100 == 0:
                bs = [(lin.strand_delta.factors()[1] if hasattr(lin.strand_delta, "factors") else
                       lin.strand_delta.B).float() for lin in model._strand_delta_linears]
                metrics["delta/B_rms"] = float(torch.stack([b.pow(2).mean() for b in bs]).mean().sqrt())
                ex = [lin.strand_delta_extra.B.float() for lin in model._strand_delta_linears
                      if getattr(lin, "strand_delta_extra", None) is not None]
                if ex:
                    metrics["delta/extra_B_rms"] = float(torch.stack([b.pow(2).mean() for b in ex]).mean().sqrt())
                metrics["delta/B_spread"] = float(torch.stack([(b - b.mean(0, keepdim=True)).pow(2).mean()
                                                               / b.pow(2).mean().clamp_min(1e-30) for b in bs]).mean())
                # mean pairwise cosine between strands' B, over layers (1 = identical deltas)
                cos = []
                for b in bs:
                    f = F.normalize(b.reshape(b.shape[0], -1), dim=-1)
                    c = f @ f.T
                    cos.append(float((c.sum() - c.diagonal().sum()) / (a.k * (a.k - 1))))
                metrics["delta/B_cos_mean"] = float(np.mean(cos))
            if a.feedback or a.band_feedback:
                fus = model.feedback_fusion if a.feedback else model.band_feedback_fusion
                metrics["feedback/fusion_rms"] = float(fus.weight.float().pow(2).mean().sqrt())
                metrics["feedback/passes"] = float(fb["passes"])
            if not a.linear and not a.link_off:
                for i, l in model.strand_links.items():
                    metrics[f"strand/layer_{i}/write"] = float(l.write_size().detach())
                    metrics[f"strand/layer_{i}/gate_bias"] = float(l.gate.bias.detach())
                    if hasattr(l, "src_k"):   # the joint link's source vectors: how far apart the selves' keys sit
                        sk = l.src_k.detach().float()
                        metrics[f"strand/layer_{i}/src_k_rms"] = float(sk.pow(2).mean().sqrt())
                        metrics[f"strand/layer_{i}/src_k_spread"] = float((sk - sk.mean(0)).pow(2).mean().sqrt())
            if main_rank:
                ktrain.hm_log(step, **metrics)
                log(f"step {step}/{a.total_steps} [{kind}] " + " ".join(f"{k_.split('/')[-1]}={v:.4f}" for k_, v in metrics.items()
                                                                       if k_.startswith("train/") and k_ not in ("train/strand_tokens", "train/plain_tokens"))
                    + f" | {(tok_strand + tok_plain) / max(el, 1e-6) / 1e6:.2f}M tok/s | mem now "
                    f"{metrics['perf/mem_now_gb']:.0f} GB, peak {metrics['perf/mem_peak_gb']:.0f} GB")
        if (step + 1) % a.eval_every == 0 or step == a.total_steps - 1:
            ev = evaluate()
            if main_rank and ev:
                ktrain.hm_log(step, **ev)
                log("eval " + " ".join(f"{k_}={v:.4f}" for k_, v in ev.items()))
                # --keep_best_heldout KEY: the weights at the lowest value of that eval key (early stopping by the
                # held-out alarm, one file overwritten in place)
                if a.keep_best_heldout:
                    v_ = ev.get(a.keep_best_heldout)
                    if v_ is None:
                        raise ValueError(f"--keep_best_heldout {a.keep_best_heldout}: not among {sorted(ev)}")
                    if v_ < best_heldout[0]:
                        best_heldout[0] = v_
                        tmp_ = out / "best_heldout.pt.tmp"
                        torch.save({"model": model.state_dict(), "step": step + 1, "heldout": v_,
                                    "key": a.keep_best_heldout, "config": dataclasses.asdict(cfg)}, tmp_)
                        tmp_.rename(out / "best_heldout.pt")
                        log(f"best held-out {a.keep_best_heldout} = {v_:.4f} at step {step + 1}: saved best_heldout.pt")
        if main_rank and step + 1 in save_at:
            (out / "weights").mkdir(exist_ok=True)
            torch.save({"model": model.state_dict(), "step": step + 1, "strand_tokens": tok_strand,
                        "plain_tokens": tok_plain, "config": dataclasses.asdict(cfg)},
                       out / "weights" / f"step_{step + 1:08d}.pt")
            log(f"saved weights at step {step + 1}")
        if main_rank and a.resume_every and (step + 1) % a.resume_every == 0 and step + 1 < a.total_steps:
            save_atomic(full_state(step + 1), out / "resume.pt")
            log(f"saved resume state at step {step + 1}")
        if main_rank and a.stable_save and step == stable_last:
            save_atomic(full_state(step + 1), out / f"stable_step_{step + 1:08d}.pt")
            log(f"saved the stable-LR state at step {step + 1}")

    if main_rank:
        torch.save(full_state(a.total_steps), out / f"final_step_{a.total_steps:08d}.pt")
        log(f"final saved; strand {tok_strand / 1e9:.3f}B + plain {tok_plain / 1e9:.3f}B tokens in "
            f"{(time.time() - t0) / 3600:.2f} h")
        (out / "DONE").write_text(f"step {a.total_steps}\n")
        ktrain.hm_flush()
    torch.cuda.synchronize()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
