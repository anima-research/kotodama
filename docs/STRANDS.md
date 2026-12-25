# Strands: one model, several selves

A strands model is a language model whose middle layers split into K **selves**. The selves share every weight
except a small private part each. Each self can read the others through **links**. The selves can be questioned one
at a time, or **merged** into one voice, where a learned weight per token sets how much each self fronts.

The code is in `src/kotodama/model/strands.py`, wired into `KotodamaModel` (`src/kotodama/model/llama.py`). The
tests are in `tests/test_strands.py`.

## How a forward runs

A strands batch holds K rows per episode: row `b*K + k` is self `k` of episode `b`.

1. **Shared bottom.** Every row runs the shared layers below `strand_band_start` on its own text.
2. **Private band.** From `strand_band_start` to `strand_merge_layer`, each self adds its own low-rank delta
   (`strand_delta_rank`, on the layers named in `strand_delta_targets`) and a learned self embedding.
3. **Links.** At each layer in `strand_link_layers`, a self attends over the other selves' tokens and writes the
   result into its own stream. With `strand_link_partners: "all"` (the joint link), one softmax covers every partner
   plus a null slot, so a self can also attend to nobody. A partner's tokens are visible by tick: a self reads a
   partner's tokens from earlier ticks in full, and same-tick tokens only up to its own position.
4. **Top.** Run separately, each self finishes the network on its own row. With `strand_merge_mid=True`, the selves'
   states are blended per token at `strand_merge_layer` by the merge's weights (`merge_w`), and one stream finishes.

A batch without `strand_ticks` runs as a plain model: one stream, no selves, no links, no deltas.

## The 500M shape

| | |
|---|---|
| shape | d1024 × 40 layers, 8 heads / 4 KV heads, FFN 2816 (`presets.py`: `strand-500m`) |
| AttnRes cuts | 0, 4, 10, 18, 30, 36 (`configs/strand-500m.yaml`) |
| private band | layers 10–29; the merge sits at layer 30 |
| links | joint links at layers 11, 15, 19, 23, 26 and 29 |
| private deltas | rank 96 on o, gate, up and down |
| parameters | 522M shared, 104M private deltas, 25M links, 1M merge (with four selves) |

## Serving it

The server is the main way to run a strands model:

```
python -m kotodama.serve.server --strands --checkpoint hf:LuxiaSL/kotodama-strands-500m [--port 2222]
```

`--strands` reads the model's shape from the checkpoint's own config (no `--model_size`). The decoding is cached and
runs each step as a CUDA graph (`src/kotodama/model/strand_decode.py`). Its tests check it token for token against
the uncached strand forward. The server answers three routes (`src/kotodama/serve/strands_api.py`):

| route | what it does |
|---|---|
| `GET /strands/info` | the model's selves (`strand_k`), band, link layers, merge layer and the modes it serves |
| `POST /strands/generate` | a continuation by every self at once (`mode: "rows"`) or by the merged voice (`mode: "merged"`) |
| `POST /strands/score` | each self's log-probability of each of a list of candidate continuations; with `mode: "merged"`, the merged voice's |

A request names a **trunk**, the shared text every self holds. In rows mode, `row_prefix` adds one text per self before
it speaks. The selves then write at the same time and hear one another as they go (the link's tick rule). Merged mode
returns the text with the merge's weights at every token (`merge_w`), the self with the largest weight (`lead`), and
each self's mean share (`shares`).

```
curl -s localhost:2222/strands/generate -H 'content-type: application/json' \
  -d '{"trunk": "The old lighthouse keeper", "mode": "merged", "max_new_tokens": 60}'
```

Each request can also set the switches from [Switches for experiments](#switches-for-experiments):
- `cut` (links off);
- `delta_off` (private deltas off);
- `hear` (a K × K reader × source mask);
- `present` (the selves merged);
- `mix` (the voice dial, K weights; or `"confidence"`, which weights each self by how sure it is on its own, ∝ exp(−H)
  of its links-cut next-token entropy).

Sampling takes `temperature`, `top_p`, `seed`, `stop` and `max_new_tokens`. With `"stream": true`, the route sends
server-sent events, one per step.

## A quick look from a script

```
tools/run_py.sh -m scripts.eval.strands_example --model hf:LuxiaSL/kotodama-strands-500m
```

The script loads published weights through `kotodama.ckpt.load` and runs one model four ways:
- plain;
- as separate selves with the links live;
- with the links cut;
- with the private deltas off.

Then it samples a fronted continuation and marks each place where a different self takes over. With `--mix`, it
also samples one through the voice dial below, e.g. `--mix 0,1,1,0` for an even blend of selves 2 and 3. It needs a
GPU, because the fused kernels are Triton.

### The voice dial

The merge's weights are learned: per token, the merge decides how much each self fronts. Setting
`model.strand_merge.mix` fixes them by hand instead:

```python
model.strand_merge.mix = [0.0, 0.75, 0.25, 0.0]       # one weight per self; rows are normalised to sum 1
o = model(ids, strand_ticks=ticks, strand_merge_mid=True, return_hidden=True)
model.strand_merge.mix = None                          # back to the learned weights
```

The mix holds at every position and replaces the learned softmax, with no smoothing floor. A (B, K) tensor gives
each episode in a batch its own mix. A self with weight 0 is left out of the merge. A mix all on one self gives
exactly that self's own output, because the layers above the merge are shared. The links stay as they are, so the
selves still read one another below the merge; set `model.strand_cut = True` as well to blend selves that never
heard each other.

### Switches for experiments

| switch | effect |
|---|---|
| `model.strand_cut = True` | the links write nothing: each self runs alone |
| `model.strand_delta_off = True` | the private deltas are off: the shared trunk's prior, with the links live |
| `model.strand_hear` | a (K, K) reader × source mask over link keys: a self stops hearing a source |
| `link.value_off`, `link.value_mask` | zero a source's values, for all readers or one reader; the attention weights stay as they are |
| `link.record_mass = True` | keeps each source's attention mass in `link.last_mass` |
| `model.strand_merge.present` | the selves merged (a list of indices); the others get weight 0 |
| `model.strand_merge.mix` | the voice dial: the merge's weights fixed by hand (see above) |

The links are `model.strand_links`, keyed by layer. The merge is `model.strand_merge`.

### Adding a self

`strands.grow_strands` adds selves to a trained checkpoint. A grown self's private parameters are separate
tensors (`A_grow`, `B_grow`, `strand_embed_grow`), so training can update the newcomer alone and leave the
existing selves untouched. A grown checkpoint records `strand_k_grown` in its config and loads like any other.

## Published weights

`hf:LuxiaSL/kotodama-strands-500m` holds the 500M models, one per revision:

| revision | model |
|---|---|
| `main` | five selves: the shared-memory model with a fifth self grown on afterwards and joined to the others |
| `shared` | four selves, late phase trained to share planted memories through the links |
| `private` | four selves, late phase that keeps each self's planted memories private |
| `trunk` | four selves after pretraining, before any late phase |
| `ctrl` | the same pretraining with the links off, as a language-model control |

Load one with `hf:LuxiaSL/kotodama-strands-500m@REVISION`.

## Training

The strands trainer is `src/kotodama/training/strands_train.py`. It runs under torchrun through
`tools/run_strands_train.sh`:

```
tools/run_strands_train.sh --init scratch --config configs/strand-500m.yaml --sources spec.json \
  --plain_data plain.bin --team --team_data prose.bin --out run/ --total_steps 5000 --delta_rank 96
```

`--config` names the trunk's training config, which sets the model shape and the optimizer. `--sources` is a JSON
list of episode sources. Each source has a name, a directory of episode shards, a weight and a **kind**. The kind sets
what its gradient trains:
- `own` and `team` train everything;
- `diet` trains the private deltas only, with the links cut;
- `aware` trains the links only;
- `front` trains the merge only;
- `calib` trains the private deltas only, with the links cut, toward the shared trunk's prediction on text that is not
  the self's own.

Each step draws one kind by the sources' weights. Each step also trains the trunk on plain text, unless
`--freeze_trunk` is set. The module docstring lists every field of a source. The flags also cover the linear control (`--linear`)
and the phases of adding a self (`--grow_partners`, `--grow_join`, `--grown_links`, `--grown_selves`,
`--grown_merge`).

The episode shard format is defined in `src/kotodama/training/strands_episodes.py`. The builders for the data are in
`src/kotodama/data/strands/`:
- `plain_mix` builds a plain stream without the diet sources;
- `dealt` deals documents across the strands;
- `permute` shuffles the order of each episode's strands;
- `diets` builds each self's register with planted facts, and its aware and front episodes.

`docs/USAGE.md` lists their commands.
