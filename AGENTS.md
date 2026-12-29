# Working in this repository

Kotodama is from-scratch LLM pretraining (NCA pre-pretraining, Block Attention Residuals, Muon) together with the
eval, serving and post-training stack around it. Everything lives in one package, `src/kotodama`. This file is the
guide for coding agents and for people new to the tree. `CONTRIBUTING.md` holds the rules; wherever the two
differ, follow CONTRIBUTING.

## Start here

- `docs/USAGE.md` lists the golden paths, one command per task. Use them. A new capability extends the path that
  exists; it never adds a second way to do the same task.
- `CONTRIBUTING.md` holds the documentation rules, the gates and the publishing check.
- `docs/STRANDS.md` covers strands: K selves over one trunk, trained and served.

## One table per fact

Each fact has one home, and every other place reads it from there. A literal copy elsewhere is a bug, because the
two copies drift.

| fact | home |
|---|---|
| model shapes, AttnRes boundaries, the tokenizer | `kotodama/presets.py` (`shape`, `DEFAULT_BOUNDARIES`, `TOKENIZER_NAME`) |
| a preset's full model config | `presets.model_config`: the shape, plus AttnRes at its trained boundaries |
| a boundary spec given on a command line | `presets.parse_boundaries` (a preset name, a comma list, or `none`) |
| a loaded checkpoint's AttnRes geometry | `kotodama.eval.model_loader.attn_res_geometry`, where recorded and explicitly stated fields must agree. Missing fields come from the weights, then the published config, then the preset |
| the served model configs | `kotodama.serve.server.MODEL_CONFIGS`, built from `presets.model_config` |
| checkpoint I/O and names | `kotodama/ckpt.py` with `configs/checkpoints.yaml` |
| ChatML and stop tokens | `kotodama/serve/chatml.py` |
| sampling laws and every sampler's defaults | `kotodama/serve/laws.py` (the defaults are the `chat` law) |
| the capture and readout forward | `kotodama.model.capture`, parity-tested against `kotodama.model.llama` (a second AttnRes forward mirror is refused) |
| machine paths, hosts and keys | `site.env` (gitignored; the template is `site.env.example`), loaded by `tools/_env.sh` |
| a training run's settings | `configs/*.yaml`: flat YAML whose keys are `train.py` flags, with shared blocks under `configs/base/` pulled in by `extends:` |

## Environment

- Run Python as `.venv/bin/python`. Avoid `uv run` in the repository root: it resolves `.venv` again from
  `pyproject.toml` and can replace the installed torch build. Install packages with
  `uv pip install --python .venv/bin/python …`, as the README shows.
- The launchers in `tools/` source `tools/_env.sh`. Python on a GPU machine runs through `tools/run_py.sh`.

## Tests, gates and pushes

- While working, run the tests for the area that you changed: `.venv/bin/python -m pytest tests/test_<area>.py`. The full
  CPU suite runs across all cores with pytest-xdist and takes several minutes; run it before a push.
- A change to model, serve or train code ships with a test or a parity check. The GPU checks are listed under "GPU
  receipts" in `docs/USAGE.md`.
- `tests/data/config_snapshot.json` pins every training config's effective values. Regenerate it only on purpose
  (`KOTODAMA_WRITE_CONFIG_SNAPSHOT=1`), and say so in the commit.
- A push to `main` waits until all four gates in CONTRIBUTING pass: tests, G2 test retention, G3 timelessness and
  referents, and G4 import closure. Someone then reads the diff for hostnames, private paths, keys and pointers into
  private research.

## Commits

- One theme per commit. The message describes what the code does after the change.
- Stage explicit paths (`git add <file>`), not `git commit -a`: several sessions may share a working tree.
- Parallel work goes in its own git worktree, on its own branch.

## Behaviour the code depends on

- **Captures and replays** prefill eagerly for parity and need `CUBLAS_WORKSPACE_CONFIG=:16:8`. Without it, every
  capture entry point raises an error.
- **Training init** is seeded by `--seed` alone.
- **`--resume_warm` and `--resume_weights` load model weights only.** No optimizer state is restored, and the step
  count starts again at 0. A run relaunched into its own `--checkpoint_dir` resumes in full from the newest
  checkpoint, optimizers included.
- **Eval loading** leaves the AttnRes geometry to `model_loader`. A sweep over checkpoints of mixed geometry states the
  geometry per checkpoint (`--attn-res-boundaries none` or a spec) instead of trusting a section name.
- **Telemetry**: `train.py` logs to the scheduler hook (`hm_log`) and to wandb. Keep the wandb paths when adding a
  sink, since outside users rely on them.
- **The shipped 3B is frozen.** Its architecture, including the DD-3B boundaries `0,1,3,7,15,19,24`, does not change.

## Writing

- Comments, docstrings, and the text of `raise` and logging messages state what is true now. They carry no
  dates and no edit narration. They point only at things in this repository or at public URLs. G3 checks this; the
  details are under "The documentation rule" in CONTRIBUTING.
- Pages that a stranger reads (the README, `docs/`, model cards) are third person and timeless, and each claim carries its
  scope. The rules are under "Pages a stranger reads" in CONTRIBUTING.
- This repository is public.
