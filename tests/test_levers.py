"""Per-request lever tables (kotodama.model.levers) on a tiny looped model, CPU fp32.

What is pinned here:
  * the identity slot is exact: an engine with lever tables computes the same bits as one without, single-stream and
    batched, while other slots are bound;
  * ``write_plan`` is the block-persistent law (rules K/N/S) and agrees with the broadcast ``set_steer`` rows;
  * a lever's write lands where an eager hook on the reference forward lands it (``attn``: the attention output,
    ``mlp``: the MLP output, ``act``: the MLP activation moved toward fixed values, all keyed on the effective layer,
    so the two passes of a loop are distinct sites), for both spans, in the single-stream engine and in the batched
    decoders;
  * rows of one batch never mix: each row equals its solo run, and identity rows equal an engine without tables;
  * prompt KV written under a uniform lever is reused only by the same lever.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

from contextlib import contextmanager

import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend

from kotodama.model.decode_engine import DecodeEngine, SamplingParams, compute_steer_points
from kotodama.model.levers import LeverError, LeverPlan, LeverTables, act_rows, neuron_row, write_plan
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.model.multi_decode import CascadeDecoder, MultiSampleDecoder

CFG = dict(hidden_size=64, num_layers=11, num_attention_heads=4, num_kv_heads=2, head_dim=16,
           intermediate_size=128, vocab_size=211, max_position_embeddings=128, rope_theta=10000.0,
           qk_norm=True, tie_word_embeddings=True, attn_impl="sdpa", use_liger=False,
           attn_res=True, attn_res_boundaries=[0, 1, 3, 6, 9], loop_start=3, loop_len=3, loop_times=2)
ROWS = 4
H = CFG["hidden_size"]
TOL = dict(atol=2e-4, rtol=1e-4)


def _model() -> KotodamaModel:
    torch.manual_seed(20261026)
    model = KotodamaModel(KotodamaModelConfig(**CFG)).eval()
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for layer in model.layers:
            for name, p in layer.named_parameters():
                if not name.startswith(("attn.", "ffn.")):
                    p.add_(0.3 * torch.randn(p.shape, generator=g))
    return model


@pytest.fixture(scope="module")
def model() -> KotodamaModel:
    return _model()


def _engine(model: KotodamaModel, levers: int = 0, steer: bool = False) -> DecodeEngine:
    return DecodeEngine(model, max_seq_len=96, dtype=torch.float32, prefill_backends=[SDPBackend.MATH],
                        steer_enabled=steer, levers=levers)


def _dec(cls, eng: DecodeEngine) -> MultiSampleDecoder:
    return cls(eng, ROWS, tail_tokens=32) if cls is CascadeDecoder else cls(eng, ROWS)


def _ids(n: int, seed: int) -> torch.Tensor:
    return torch.randint(4, CFG["vocab_size"], (1, n), generator=torch.Generator().manual_seed(seed))


def _vec(seed: int, scale: float = 1.0) -> np.ndarray:
    return (scale * np.random.default_rng(seed).standard_normal(H)).astype(np.float32)


@contextmanager
def _oracle(model: KotodamaModel, plan: LeverPlan, prompt_len: int):
    """The eager reference write: forward hooks on the attention output projection and the MLP of the reference
    model, armed per effective layer by that layer's own pre-norm (the looped repeats share attn/ffn but not their
    norms). ``decode`` span rows write positions >= prompt_len only (a full no-cache forward sees every position)."""
    state = {"attn": None, "mlp": None}
    handles = []
    rows = {k: {L: torch.from_numpy(r) for L, r in plan.rows(k).items()} for k in ("attn", "mlp", "act")}

    def arm(kind, layer):
        def hook(_m, _a, _o):
            state[kind] = layer
        return hook

    def add(kind):
        def hook(_m, _a, out):
            layer, state[kind] = state[kind], None
            row = rows[kind].get(layer)
            if row is None:
                return out
            w = torch.ones(out.shape[1], dtype=out.dtype)
            if plan.span == "decode":
                w[:prompt_len] = 0.0
            return out + w.view(1, -1, 1) * row.to(out.dtype)
        return hook

    def act(_m, args):
        pair = rows["act"].get(state["mlp"])  # the MLP armed by its layer's ffn_norm, not yet run
        if pair is None:
            return None
        (x,) = args
        new = x * pair[0].to(x.dtype) + pair[1].to(x.dtype)
        if plan.span == "decode":
            new = torch.cat([x[:, :prompt_len], new[:, prompt_len:]], dim=1)
        return (new,)

    seen: set[tuple[str, int]] = set()
    for p, layer in enumerate(model.layers):
        if ("act", id(layer.ffn.down_proj)) not in seen:
            seen.add(("act", id(layer.ffn.down_proj)))
            handles.append(layer.ffn.down_proj.register_forward_pre_hook(act))
        handles.append(layer.attn_norm.register_forward_hook(arm("attn", p)))
        handles.append(layer.ffn_norm.register_forward_hook(arm("mlp", p)))
        for kind, mod in (("attn", layer.attn.o_proj), ("mlp", layer.ffn)):
            if (kind, id(mod)) not in seen:
                seen.add((kind, id(mod)))
                handles.append(mod.register_forward_hook(add(kind)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _oracle_logits(model: KotodamaModel, plan: LeverPlan, prompt: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
    """Next-token logits at the last prompt position and after each continuation token but the last."""
    with _oracle(model, plan, prompt.shape[1]):
        full = model(torch.cat([prompt, cont], dim=1))["logits"][0].float()
    return full[prompt.shape[1] - 1:-1]


# ── the identity slot ───────────────────────────────────────────────────────


def test_tables_start_identity_and_release_restores_it() -> None:
    t = LeverTables(5, 8, 3, torch.float32, torch.device("cpu"))
    assert t.is_identity() and t.free == 3
    s = t.bind(LeverPlan(attn={2: np.ones(8, np.float32)}))
    assert s == 1 and t.is_identity() and t.tables["attn"][2, 1].sum() == 8
    t.release(s)
    assert t.is_identity() and t.free == 3 and t.bound == ()
    with pytest.raises(LeverError):
        t.release(s)
    with pytest.raises(LeverError):
        t.bind(LeverPlan())
    with pytest.raises(LeverError):
        t.bind(LeverPlan(attn={5: np.ones(8, np.float32)}))
    with pytest.raises(LeverError):
        LeverPlan(mlp={1: np.full(8, np.nan, np.float32)})
    for _ in range(3):
        t.bind(LeverPlan(attn={0: np.ones(8, np.float32)}))
    with pytest.raises(LeverError):
        t.bind(LeverPlan(attn={0: np.ones(8, np.float32)}))


@torch.inference_mode()
def test_identity_slot_is_bit_exact(model: KotodamaModel) -> None:
    plain, lev = _engine(model), _engine(model, levers=3)
    lev.levers.bind(LeverPlan(attn={4: _vec(1)}, mlp={7: _vec(2)}))  # bound, not read: rows read slot 0
    prompt, cont = _ids(12, 1), _ids(6, 2)
    a, b = plain.prefill(prompt), lev.prefill(prompt)
    assert torch.equal(a, b)
    for t in range(cont.shape[1]):
        assert torch.equal(plain.step_logits(cont[:, t:t + 1]), lev.step_logits(cont[:, t:t + 1]))
    for cls in (MultiSampleDecoder, CascadeDecoder):
        plain.prefill(prompt), lev.prefill(prompt)
        dp, dl = _dec(cls, plain), _dec(cls, lev)
        params = SamplingParams(temperature=0.8, repetition_penalty=1.0)
        dp.start(a, params), dl.start(b, params)
        forced = torch.cat([_ids(5, 10 + r) for r in range(ROWS)])
        for t in range(forced.shape[1]):
            assert torch.equal(dp.step_logits(forced[:, t:t + 1]), dl.step_logits(forced[:, t:t + 1])), (cls, t)


# ── the write plan ──────────────────────────────────────────────────────────


def test_write_plan_rules() -> None:
    bounds, n = CFG["attn_res_boundaries"], CFG["num_layers"]
    rows = np.stack([_vec(1), _vec(2)])
    k = write_plan([2, 4], rows, bounds, n, "K")
    pts2, pts4 = compute_steer_points(2, bounds, n), compute_steer_points(4, bounds, n)
    assert sorted(k) == sorted(set(pts2) | set(pts4))
    for layer in k:
        want = np.zeros(H, np.float32)
        if layer in pts2:
            want = want + rows[0]
        if layer in pts4:
            want = want + rows[1]
        assert np.array_equal(k[layer], want)
    s = write_plan([2, 4], rows, bounds, n, "S")
    assert sorted(s) == [2, 4] and np.array_equal(s[4], rows[1])
    norms = {p: 1.0 + 0.5 * p for p in range(n)}
    nn_ = write_plan([4], rows[1:], bounds, n, "N", norms)
    for layer in pts4:
        assert np.array_equal(nn_[layer], rows[1] * np.float32(norms[layer] / norms[4]))
    with pytest.raises(LeverError):
        write_plan([4], rows[1:], bounds, n, "N")
    with pytest.raises(LeverError):
        write_plan([4, 4], rows, bounds, n, "K")


@torch.inference_mode()
def test_write_plan_matches_the_broadcast_steer_rows(model: KotodamaModel) -> None:
    eng = _engine(model, steer=True)
    unit = torch.from_numpy(_vec(3))
    norms = {p: 1.0 + 0.25 * p for p in range(CFG["num_layers"])}
    for rule in ("K", "N", "S"):
        eng.set_steer([(4, unit, 0.7)], rule=rule, norms=norms)
        plan = write_plan([4], (0.7 * unit.numpy())[None], CFG["attn_res_boundaries"], CFG["num_layers"], rule,
                          norms if rule == "N" else None)
        for layer in range(CFG["num_layers"]):
            want = torch.from_numpy(plan[layer]) if layer in plan else torch.zeros(H)
            torch.testing.assert_close(eng.steer_buf[layer], want, atol=1e-6, rtol=1e-6)
    eng.set_steer(None)


# ── writes land where the eager hooks land them ─────────────────────────────


def _plans() -> dict[str, LeverPlan]:
    attn = write_plan([4], _vec(5, 0.8)[None], CFG["attn_res_boundaries"], CFG["num_layers"], "K")
    return {
        "attn-K-uniform": LeverPlan(attn=attn, span="uniform"),
        "attn-K-decode": LeverPlan(attn=attn, span="decode"),
        "attn-S-pass2": LeverPlan(attn={7: _vec(6, 0.8)}, span="uniform"),  # effective 7 runs module 4's attention
        "mlp-pass1": LeverPlan(mlp={4: _vec(7, 0.8)}, span="uniform"),
        "mlp-pass2-decode": LeverPlan(mlp={7: _vec(7, 0.8)}, span="decode"),
        "act-pass1": LeverPlan(act=_act(4, alpha=1.0), span="uniform"),
        "act-pass2-decode-half": LeverPlan(act=_act(7, alpha=0.5), span="decode"),
        "act-two-layers": LeverPlan(act={**_act(2, 0.75), **_act(9, 1.0)}, span="uniform"),
    }


def _act(layer: int, alpha: float) -> dict[int, np.ndarray]:
    """An act plan moving 12 neurons of ``layer`` toward values well away from their activations."""
    rng = np.random.default_rng(layer)
    neurons = rng.choice(CFG["intermediate_size"], 12, replace=False)
    return act_rows([(layer, int(n), float(m)) for n, m in zip(neurons, rng.uniform(-3, 3, 12))], alpha,
                    CFG["intermediate_size"])


@pytest.mark.parametrize("name", list(_plans()))
@torch.inference_mode()
def test_single_stream_matches_the_eager_hooks(model: KotodamaModel, name: str) -> None:
    plan = _plans()[name]
    eng = _engine(model, levers=2)
    slot = eng.levers.bind(plan)
    prompt, cont = _ids(11, 3), _ids(6, 4)
    got = [eng.prefill(prompt, slot=slot)[0]]
    for t in range(cont.shape[1] - 1):
        got.append(eng.step_logits(cont[:, t:t + 1])[0, -1].float())
    want = _oracle_logits(model, plan, prompt, cont)
    torch.testing.assert_close(torch.stack(got), want, **TOL)
    plain = _oracle_logits(model, LeverPlan(attn={0: np.zeros(H, np.float32)}), prompt, cont)
    assert (want - plain).abs().max() > 1e-3  # the write changes the forward


@torch.inference_mode()
def test_looped_passes_are_distinct_sites(model: KotodamaModel) -> None:
    """Effective 4 and 7 run one attention module (and one MLP); a write at one pass is not a write at the other."""
    assert model.layers[4].attn is model.layers[7].attn and model.layers[4].ffn is model.layers[7].ffn
    prompt, cont = _ids(10, 5), _ids(5, 6)
    v = _vec(8, 0.8)
    for kind in ("attn", "mlp", "act"):
        out = []
        for layer in (4, 7):
            plan = LeverPlan(**{kind: {layer: v}}, span="uniform") if kind != "act" else LeverPlan(act=_act(layer, 1.0))
            eng = _engine(model, levers=1)
            slot = eng.levers.bind(plan)
            got = [eng.prefill(prompt, slot=slot)[0]]
            for t in range(cont.shape[1] - 1):
                got.append(eng.step_logits(cont[:, t:t + 1])[0, -1].float())
            got_t = torch.stack(got)
            torch.testing.assert_close(got_t, _oracle_logits(model, plan, prompt, cont), **TOL)
            out.append(got_t)
        assert (out[0] - out[1]).abs().max() > 1e-3, kind


@pytest.mark.parametrize("cls", [MultiSampleDecoder, CascadeDecoder])
@torch.inference_mode()
def test_mixed_rows_match_their_solo_runs(model: KotodamaModel, cls) -> None:
    """Decode-span levers row by row in one batch (slot 0 rows included): each row matches the eager hooks of its
    own lever, and identity rows match an engine without tables bit for bit."""
    plans = _plans()
    eng = _engine(model, levers=3)
    s_attn = eng.levers.bind(plans["attn-K-decode"])
    s_mlp = eng.levers.bind(plans["mlp-pass2-decode"])
    slots = [s_attn, 0, s_mlp, 0]
    prompt = _ids(9, 7)
    forced = torch.cat([_ids(6, 30 + r) for r in range(ROWS)])
    params = SamplingParams(temperature=0.8, repetition_penalty=1.0)
    dec = _dec(cls, eng)
    logits0 = eng.prefill(prompt)
    dec.admit(list(range(ROWS)), logits0, params, slots=slots)
    got = [dec.step_logits(forced[:, t:t + 1]).float() for t in range(forced.shape[1] - 1)]
    got_t = torch.stack(got, dim=1)  # (ROWS, steps, V)
    for r, s in enumerate(slots):
        plan = eng.levers.plan(s) or LeverPlan(attn={0: np.zeros(H, np.float32)}, span="decode")
        want = _oracle_logits(model, plan, prompt, forced[r:r + 1])[1:]
        torch.testing.assert_close(got_t[r], want, **TOL)
    plain = _engine(model)
    ref = _dec(cls, plain)
    ref.admit(list(range(ROWS)), plain.prefill(prompt), params)
    want = torch.stack([ref.step_logits(forced[:, t:t + 1]).float() for t in range(forced.shape[1] - 1)], dim=1)
    for r in (1, 3):
        assert torch.equal(got_t[r], want[r])


@torch.inference_mode()
def test_rows_must_match_the_prompt_lever(model: KotodamaModel) -> None:
    plans = _plans()
    eng = _engine(model, levers=3)
    s_uni = eng.levers.bind(plans["attn-K-uniform"])
    s_dec = eng.levers.bind(plans["attn-K-decode"])
    dec = MultiSampleDecoder(eng, ROWS)
    params = SamplingParams(temperature=0.8, repetition_penalty=1.0)
    prompt = _ids(9, 8)
    logits = eng.prefill(prompt)  # unsteered prompt
    dec.admit([0, 1], logits, params, slots=[0, s_dec])
    with pytest.raises(ValueError):
        dec.admit([2], logits, params, slots=s_uni)
    logits = eng.prefill(prompt, slot=s_uni)
    dec.admit([2, 3], logits, params, slots=s_uni)
    with pytest.raises(ValueError):
        dec.admit([0], logits, params, slots=0)


@torch.inference_mode()
def test_cached_prefix_is_reused_only_under_its_lever(model: KotodamaModel) -> None:
    plans = _plans()
    eng = _engine(model, levers=3)
    s_uni = eng.levers.bind(plans["attn-K-uniform"])
    s_dec = eng.levers.bind(plans["attn-K-decode"])
    base = _ids(30, 9)
    longer = torch.cat([base, _ids(4, 10)], dim=1)
    eng.prefill(base)
    _, info = eng.prefill_cached(longer, slot=s_uni)  # unsteered KV, uniform lever: no reuse
    assert not info["prefix_hit"] and eng.prompt_kv_len == 0
    _, info = eng.prefill_cached(longer, slot=s_dec)  # uniform KV, decode lever (unsteered prompt): no reuse
    assert not info["prefix_hit"] and eng.prompt_kv_len == longer.shape[1]
    _, info = eng.prefill_cached(longer, slot=0)  # unsteered KV, unsteered prompt: reuse
    assert info["prefix_hit"]


def test_neuron_row_is_a_down_projection_column(model: KotodamaModel) -> None:
    row = neuron_row(model, 7, 5, 2.5)
    want = 2.5 * model.layers[7].ffn.down_proj.weight[:, 5].detach().numpy()
    np.testing.assert_allclose(row, want, rtol=1e-6)
    with pytest.raises(LeverError):
        neuron_row(model, 7, CFG["intermediate_size"], 1.0)


def test_engine_without_tables_refuses_slots(model: KotodamaModel) -> None:
    eng = _engine(model)
    with pytest.raises(RuntimeError):
        eng.prefill(_ids(8, 11), slot=1)
    dec = MultiSampleDecoder(eng, ROWS)
    with pytest.raises(RuntimeError):
        dec.set_slots([0], [1])


# ── forced prompts, greedy rows, readouts, captures ─────────────────────────


@pytest.mark.parametrize("cls", [MultiSampleDecoder, CascadeDecoder])
@torch.inference_mode()
def test_forced_prompts_write_uniform_levers_per_row(model: KotodamaModel, cls) -> None:
    """admit_empty + force: every row writes its own prompt under its own lever; the decode that follows matches
    the eager hooks of that lever over prompt + continuation."""
    plans = _plans()
    eng = _engine(model, levers=3)
    s1 = eng.levers.bind(plans["attn-K-uniform"])
    s2 = eng.levers.bind(plans["mlp-pass1"])
    slots = [s1, 0, s2, 0]
    prompt = _ids(9, 12)
    forced = torch.cat([_ids(6, 40 + r) for r in range(ROWS)])
    dec = _dec(cls, eng)
    dec.admit_empty(slots)
    dec.force(prompt, SamplingParams(temperature=0.0, repetition_penalty=1.0))
    got = torch.stack([dec.step_logits(forced[:, t:t + 1]).float() for t in range(forced.shape[1] - 1)], dim=1)
    for r, s in enumerate(slots):
        plan = eng.levers.plan(s) or LeverPlan(attn={0: np.zeros(H, np.float32)})
        want = _oracle_logits(model, plan, prompt, forced[r:r + 1])[1:]
        torch.testing.assert_close(got[r], want, **TOL)


@pytest.mark.parametrize("cls", [MultiSampleDecoder, CascadeDecoder])
@torch.inference_mode()
def test_greedy_rows_and_readouts(model: KotodamaModel, cls) -> None:
    """Temperature 0 decodes the argmax; the readouts are the chosen token's logprob and the top-k under the
    model's own distribution, for the first token (from the prefill) and every step after."""
    eng = _engine(model, levers=2)
    s = eng.levers.bind(_plans()["attn-K-decode"])
    dec = cls(eng, ROWS, tail_tokens=32, readout_k=3) if cls is CascadeDecoder else cls(eng, ROWS, readout_k=3)
    prompt = _ids(10, 13)
    params = SamplingParams(temperature=0.0, repetition_penalty=1.0)
    slots = [s, 0, s, 0]
    dec.admit(list(range(ROWS)), eng.prefill(prompt), params, slots=slots)
    toks = [dec.cur_tokens.view(-1).tolist()]
    lps = [dec.step_logprob.clone()]
    tops = [dec.step_top_ids.clone()]
    for _ in range(5):
        toks.append(dec.step(params).view(-1).tolist())
        lps.append(dec.step_logprob.clone())
        tops.append(dec.step_top_ids.clone())
    for r in range(ROWS):
        gen = torch.tensor([[t[r] for t in toks]])
        plan = eng.levers.plan(slots[r]) or LeverPlan(attn={0: np.zeros(H, np.float32)}, span="decode")
        want = _oracle_logits(model, plan, prompt, gen)  # logits for each generated token
        want = torch.cat([want, want[-1:]])[: gen.shape[1]]
        lp = torch.log_softmax(want, -1)
        assert gen[0].tolist() == want.argmax(-1).tolist(), r
        torch.testing.assert_close(torch.stack([x[r] for x in lps]), lp.gather(1, gen.view(-1, 1)).view(-1),
                                   atol=1e-4, rtol=1e-4)
        assert torch.stack([x[r] for x in tops]).tolist() == lp.topk(3, -1).indices.tolist()


@torch.inference_mode()
def test_capture_matches_the_instrumented_forward(model: KotodamaModel) -> None:
    from kotodama.model.capture import instrumented_forward
    from kotodama.model.levers import capture

    eng = _engine(model, levers=1)
    prompt, cont = _ids(10, 14), _ids(4, 15)
    layers = [2, 4, 7]
    with capture(eng, layers=layers) as cap:
        eng.prefill(prompt)
        for t in range(cont.shape[1]):
            eng.step_logits(cont[:, t:t + 1])
    ref = instrumented_forward(model, torch.cat([prompt, cont], dim=1), light=True)[1]["residual_partial"]
    for L in layers:
        got = cap.sequence("partial_post_attn", L)
        torch.testing.assert_close(got, ref[2 * L][0].float(), **TOL)
        assert cap.sequence("mlp_in", L).shape == got.shape
    assert eng._taps is None


@torch.inference_mode()
def test_decoder_capture_buffer_holds_the_last_prompt_mlp_input(model: KotodamaModel) -> None:
    from kotodama.model.levers import capture

    eng = _engine(model, levers=2)
    s = eng.levers.bind(_plans()["attn-K-uniform"])
    dec = MultiSampleDecoder(eng, ROWS, capture_layers=(4, 7))
    prompt = _ids(8, 16)
    with capture(eng, dec, layers=[4, 7], what=("mlp_in",)) as cap:
        dec.admit_empty([s, 0, s, 0])
        dec.force(prompt, SamplingParams(temperature=0.0, repetition_penalty=1.0))
    rows = cap.rows(dec)["mlp_in"]
    for i, L in enumerate((4, 7)):
        torch.testing.assert_close(dec.mlp_in[:, i].float(), rows[L][:, -1], atol=0, rtol=0)
    assert not torch.allclose(dec.mlp_in[0], dec.mlp_in[1])  # the uniform lever changed the prompt's last state
    # identity rows at different batch positions: equal up to how the batched GEMM rounds by row
    torch.testing.assert_close(dec.mlp_in[1], dec.mlp_in[3], **TOL)


@pytest.mark.parametrize("cls", [MultiSampleDecoder, CascadeDecoder])
@torch.inference_mode()
def test_score_and_rewind(model: KotodamaModel, cls) -> None:
    """score: teacher-forced logprobs under each row's lever (the eager hooks' log-softmax); rewind back to the
    prompt's end then decodes as if the scored tokens were never fed."""
    eng = _engine(model, levers=2)
    s = eng.levers.bind(_plans()["attn-K-decode"])
    dec = _dec(cls, eng)
    slots = [s, 0, s, 0]
    prompt, cont = _ids(9, 17), _ids(6, 18)
    params = SamplingParams(temperature=0.0, repetition_penalty=1.0)
    logits0 = eng.prefill(prompt)
    first = dec.admit(list(range(ROWS)), logits0, params, slots=slots)
    lp = dec.score(cont)
    assert lp.shape == (ROWS, cont.shape[1] - 1)
    for r, sl in enumerate(slots):
        plan = eng.levers.plan(sl) or LeverPlan(attn={0: np.zeros(H, np.float32)}, span="decode")
        want = torch.log_softmax(_oracle_logits(model, plan, prompt, cont)[1:], -1)  # given cont[:t+1]
        torch.testing.assert_close(lp[r], want.gather(1, cont[0, 1:].view(-1, 1)).view(-1), atol=1e-4, rtol=1e-4)
    dec.rewind(prompt.shape[1], first)
    after = [dec.step(params).view(-1).tolist() for _ in range(3)]
    fresh = _dec(cls, eng)
    fresh.admit(list(range(ROWS)), eng.prefill(prompt), params, slots=slots)
    assert after == [fresh.step(params).view(-1).tolist() for _ in range(3)]


# ── repetition-penalty scope ────────────────────────────────────────────────


@torch.inference_mode()
def _engine_greedy(eng: DecodeEngine, prompt: torch.Tensor, params: SamplingParams, n: int) -> list[int]:
    t = eng.sample_first(eng.prefill(prompt), params).clone()
    out = [int(t)]
    for _ in range(n - 1):
        t = eng.step(t, params).clone()
        out.append(int(t))
    return out


@pytest.mark.parametrize("cls", [MultiSampleDecoder, CascadeDecoder])
@torch.inference_mode()
def test_penalty_scope_row_counts_the_prompt(model: KotodamaModel, cls) -> None:
    """penalty_scope "row": the prompt's ids are in the presence set from the first token on, on the single-stream
    engine and in the decoders alike (admit, restart, force, rewind); "generated" is the default law."""
    eng = _engine(model, levers=1)
    prompt = torch.tensor([[7, 9, 11, 7, 9, 11, 7, 9, 11, 13]])
    row = SamplingParams(temperature=0.0, repetition_penalty=3.0, penalty_scope="row")
    gen = SamplingParams(temperature=0.0, repetition_penalty=3.0)
    want_row, want_gen = _engine_greedy(eng, prompt, row, 6), _engine_greedy(eng, prompt, gen, 6)
    plain = torch.argmax(eng.prefill(prompt), -1).item()
    assert want_gen[0] == plain  # the generated-only law leaves the first token unpenalized
    assert not set(want_row) & set(prompt[0].tolist()) or want_row != want_gen
    dec = _dec(cls, eng)
    logits = eng.prefill(prompt)
    toks = [dec.admit(list(range(ROWS)), logits, row)]
    toks += [dec.step(row).view(-1).tolist() for _ in range(5)]
    assert all([t[r] for t in toks] == want_row for r in range(ROWS))
    first = dec.restart([1, 2], prompt.shape[1], logits, row)
    assert first == [want_row[0]] * 2
    for presence_row in (1, 2):
        assert set(prompt[0].tolist()) <= set(dec.presence[presence_row].nonzero().view(-1).tolist())
    dec.admit_empty(0)
    f = dec.force(prompt, row)
    assert f == [want_row[0]] * ROWS
    assert set(dec.presence[0].nonzero().view(-1).tolist()) == set(prompt[0].tolist()) | {want_row[0]}
    dec.rewind(prompt.shape[1], f)
    assert set(dec.presence[3].nonzero().view(-1).tolist()) == set(prompt[0].tolist()) | {want_row[0]}
    with pytest.raises(ValueError):
        SamplingParams(penalty_scope="prompt")


@pytest.mark.parametrize("cls", [MultiSampleDecoder, CascadeDecoder])
@torch.inference_mode()
def test_penalty_exempt_ids_are_never_penalized(model: KotodamaModel, cls) -> None:
    """set_penalty_exempt: exempt ids take no repetition penalty, on the engine and its decoders alike; exempting
    every id is the unpenalized decode, and an empty set restores the full penalty."""
    eng = _engine(model, levers=1)
    prompt = torch.tensor([[7, 9, 11, 7, 9, 11, 7, 9, 11, 13]])
    pen = SamplingParams(temperature=0.0, repetition_penalty=3.0)
    none = SamplingParams(temperature=0.0, repetition_penalty=1.0)
    want_pen, want_none = _engine_greedy(eng, prompt, pen, 8), _engine_greedy(eng, prompt, none, 8)
    assert want_pen != want_none                           # the penalty matters on this prompt
    eng.set_penalty_exempt(range(CFG["vocab_size"]))
    assert _engine_greedy(eng, prompt, pen, 8) == want_none
    dec = _dec(cls, eng)
    toks = [dec.admit(list(range(ROWS)), eng.prefill(prompt), pen)]
    toks += [dec.step(pen).view(-1).tolist() for _ in range(7)]
    assert all([t[r] for t in toks] == want_none for r in range(ROWS))
    eng.set_penalty_exempt([])
    assert _engine_greedy(eng, prompt, pen, 8) == want_pen


def test_reference_sampler_skips_exempt_ids() -> None:
    """kotodama.serve.server.sample_next_token: an exempt id keeps its logit however often it was generated."""
    from kotodama.serve.server import sample_next_token
    logits = torch.tensor([5.0, 4.9, 1.0])
    assert sample_next_token(logits.clone(), 0.0, 0, 0.0, 3.0, [0]) == 1          # 0 penalized: 5/3 < 4.9
    assert sample_next_token(logits.clone(), 0.0, 0, 0.0, 3.0, [0], exempt_ids=frozenset({0})) == 0


@torch.inference_mode()
def test_generated_kv_of_a_lever_is_never_reused(model: KotodamaModel) -> None:
    """A request that decoded on a lever (either span) leaves steered KV at its generated positions: a later prompt
    containing that reply reuses at most the earlier prompt. An unsteered decode leaves the whole reply reusable."""
    eng = _engine(model, levers=2)
    prompt = _ids(30, 21)
    for name, plan in (("none", None), ("decode", _plans()["attn-K-decode"])):
        slot = eng.levers.bind(plan) if plan is not None else 0
        eng.prefill(prompt, slot=slot)
        t = torch.tensor([[5]])
        reply = []
        for _ in range(10):
            t = eng.step_logits(t)[0, -1].argmax().view(1, 1)
            reply.append(int(t))
        if slot:
            eng.levers.release(slot)
        follow = torch.cat([prompt, torch.tensor([[5] + reply[:-1]]), _ids(5, 22)], dim=1)
        _, info = eng.prefill_cached(follow, slot=0)
        want = 40 if name == "none" else 30
        assert info["prefix_hit"] and info["common_prefix"] == want, (name, info)


@torch.inference_mode()
def test_cached_prefill_inside_a_capture_taps_every_position(model: KotodamaModel) -> None:
    from kotodama.model.levers import capture

    eng = _engine(model, levers=1)
    base = _ids(24, 23)
    longer = torch.cat([base, _ids(6, 24)], dim=1)
    eng.prefill(base)
    with capture(eng, layers=[4]) as cap:
        _, info = eng.prefill_cached(longer)
    assert not info["prefix_hit"]
    assert cap.sequence("partial_post_attn", 4).shape[0] == longer.shape[1]


@torch.inference_mode()
def test_generated_kv_of_broadcast_steering_is_never_reused(model: KotodamaModel) -> None:
    """The same rule on the broadcast set_steer path: a reply decoded under steer_buf rows is not reused by a later
    prompt; an unsteered engine's reply is (unchanged behaviour)."""
    for steer in (False, True):
        eng = _engine(model, steer=True)
        prompt = _ids(30, 25)
        if steer:
            eng.set_steer([(4, torch.from_numpy(_vec(26)), 0.7)])
        eng.prefill(prompt)
        t = torch.tensor([[5]])
        reply = []
        for _ in range(10):
            t = eng.step_logits(t)[0, -1].argmax().view(1, 1)
            reply.append(int(t))
        eng.set_steer(None)
        follow = torch.cat([prompt, torch.tensor([[5] + reply[:-1]]), _ids(5, 27)], dim=1)
        _, info = eng.prefill_cached(follow)
        assert info["common_prefix"] == (30 if steer else 40), (steer, info)


# ── seeded rows ──────────────────────────────────────────────────────────────


def test_seeded_uniform_depends_only_on_seed_and_step() -> None:
    from kotodama.model.multi_decode import candidate_seed, seeded_uniform

    seeds = torch.tensor([7, 7, 8]); steps = torch.tensor([3, 3, 3])
    u = seeded_uniform(seeds, steps, 1000)
    assert u.shape == (3, 1000) and float(u.min()) > 0 and float(u.max()) < 1
    assert torch.equal(u[0], u[1]) and not torch.equal(u[0], u[2])
    assert not torch.equal(u[0], seeded_uniform(torch.tensor([7]), torch.tensor([4]), 1000)[0])
    assert abs(float(u.mean()) - 0.5) < 0.03
    assert len({candidate_seed(5, i) for i in range(64)}) == 64 and candidate_seed(5, 0) != candidate_seed(6, 0)


@pytest.mark.parametrize("cls", [MultiSampleDecoder, CascadeDecoder])
@torch.inference_mode()
def test_a_seeded_candidate_draws_the_same_in_any_batch(model: KotodamaModel, cls) -> None:
    """The same row seed at another row index, beside other rows, or after a restart, samples the same tokens."""
    eng = _engine(model, levers=1)
    mk = (lambda: cls(eng, ROWS, tail_tokens=32, seeded=True)) if cls is CascadeDecoder \
        else (lambda: cls(eng, ROWS, seeded=True))
    params = SamplingParams(temperature=1.0, repetition_penalty=1.1)
    prompt = _ids(10, 31)

    def run(dec, seeds):
        dec.admit(list(range(ROWS)), eng.prefill(prompt), params, seeds=seeds)
        toks = [dec.cur_tokens.view(-1).tolist()]
        for _ in range(8):
            toks.append(dec.step(params).view(-1).tolist())
        return [[t[r] for t in toks] for r in range(ROWS)]

    a = run(mk(), [11, 22, 33, 44])
    b = run(mk(), [44, 33, 22, 11])  # the same seeds at other rows
    c = run(mk(), [11, 99, 98, 97])  # seed 11 at row 0 beside different neighbours
    assert a[0] == b[3] == c[0] and a[1] == b[2] and a[2] == b[1]
    assert len({tuple(r) for r in a}) == ROWS  # different seeds, different draws
    dec = mk()
    run(dec, [11, 22, 33, 44])
    first = dec.restart([2], prompt.shape[1], eng.prefill(prompt), params, seeds=[11])
    redo = [first[0]] + [dec.step(params).view(-1).tolist()[2] for _ in range(8)]
    assert redo == a[0]


@torch.inference_mode()
def test_seeded_forced_prompts_and_rewind(model: KotodamaModel) -> None:
    eng = _engine(model, levers=1)
    params = SamplingParams(temperature=1.0, repetition_penalty=1.0)
    prompt = _ids(9, 32)
    out = []
    for seeds in ([5, 6, 7, 8], [8, 7, 6, 5]):
        dec = MultiSampleDecoder(eng, ROWS, seeded=True)
        dec.admit_empty(0, seeds=seeds)
        first = dec.force(prompt, params)
        out.append([first] + [dec.step(params).view(-1).tolist() for _ in range(5)])
    a, b = out
    assert [s[0] for s in a] == [s[3] for s in b]  # seed 5's row, forced at row 0 then row 3
    dec = MultiSampleDecoder(eng, ROWS, seeded=True)
    dec.admit(list(range(ROWS)), eng.prefill(prompt), params, seeds=[5, 6, 7, 8])
    first = dec.cur_tokens.view(-1).tolist()
    dec.score(_ids(4, 33))
    dec.rewind(prompt.shape[1], first)
    after = dec.step(params).view(-1).tolist()
    fresh = MultiSampleDecoder(eng, ROWS, seeded=True)
    fresh.admit(list(range(ROWS)), eng.prefill(prompt), params, seeds=[5, 6, 7, 8])
    assert after == fresh.step(params).view(-1).tolist()


# ── per-row sampling laws (top-p, min-p) ────────────────────────────────────


@pytest.mark.parametrize("cls", [MultiSampleDecoder, CascadeDecoder])
@pytest.mark.parametrize("law", [dict(min_p=0.999), dict(top_p=1e-6)])
@torch.inference_mode()
def test_truncation_that_keeps_one_token_is_greedy(model: KotodamaModel, cls, law) -> None:
    eng = _engine(model, levers=1)
    dec = _dec(cls, eng)
    prompt = _ids(10, 41)
    trunc = SamplingParams(temperature=1.5, repetition_penalty=1.0, **law)
    greedy = SamplingParams(temperature=0.0, repetition_penalty=1.0)
    toks = [dec.admit(list(range(ROWS)), eng.prefill(prompt), trunc)]
    toks += [dec.step(trunc).view(-1).tolist() for _ in range(6)]
    ref = _dec(cls, eng)
    want = [ref.admit(list(range(ROWS)), eng.prefill(prompt), greedy)]
    want += [ref.step(greedy).view(-1).tolist() for _ in range(6)]
    assert toks == want
    eng2 = _engine(model, levers=1)
    single = [int(eng2.sample_first(eng2.prefill(prompt), trunc))]
    t = eng2.cur_token
    for _ in range(6):
        t = eng2.step(t, trunc)
        single.append(int(t))
    assert single == [w[0] for w in want]  # the single-stream sampler applies the same law


@torch.inference_mode()
def test_rows_of_different_laws_share_a_batch(model: KotodamaModel) -> None:
    """Each row samples under the law it was admitted with: a seeded row draws the same tokens beside rows of
    other laws as in a batch of its own law."""
    eng = _engine(model, levers=1)
    prompt = _ids(10, 42)
    laws = [SamplingParams(temperature=0.7, repetition_penalty=1.3),
            SamplingParams(temperature=1.2, repetition_penalty=1.0, min_p=0.1),
            SamplingParams(temperature=1.0, repetition_penalty=1.1, top_p=0.8),
            SamplingParams(temperature=0.9, repetition_penalty=1.2, penalty_scope="row")]
    logits = eng.prefill(prompt)
    mixed = MultiSampleDecoder(eng, ROWS, seeded=True)
    first = [mixed.admit([r], logits, laws[r], seeds=[100 + r])[0] for r in range(ROWS)]
    got = [first] + [mixed.step(laws[0]).view(-1).tolist() for _ in range(6)]
    for r, law in enumerate(laws):
        solo = MultiSampleDecoder(eng, ROWS, seeded=True)
        want = [solo.admit(list(range(ROWS)), logits, law, seeds=[100 + r] * ROWS)]
        want += [solo.step(law).view(-1).tolist() for _ in range(6)]
        assert [g[r] for g in got] == [w[0] for w in want], r


def test_the_chunked_exclusive_cumsum_is_the_cumsum() -> None:
    g = torch.Generator().manual_seed(0)
    for V in (49152, 1000, 256, 7):
        p = torch.rand((5, V), generator=g, dtype=torch.float64)
        want = p.cumsum(-1) - p
        torch.testing.assert_close(MultiSampleDecoder._exclusive_cumsum(p), want, rtol=1e-12, atol=1e-9)



def test_act_rows_and_their_tables() -> None:
    """act_rows: keep 1 - alpha and add alpha * mu at the listed neurons, the identity (1, 0) elsewhere; the act
    tables start at the identity (keep 1.0, add -0.0) and release restores it."""
    pair = act_rows([(3, 5, 2.0), (3, 7, -1.0), (6, 0, 4.0)], 0.25, 16)
    assert sorted(pair) == [3, 6] and pair[3].shape == (2, 16)
    assert pair[3][0, 5] == np.float32(0.75) and pair[3][1, 5] == np.float32(0.5) and pair[3][1, 7] == np.float32(-0.25)
    assert pair[3][0, 0] == 1 and pair[3][1, 0] == 0
    with pytest.raises(LeverError):
        act_rows([(3, 5, 1.0), (3, 5, 2.0)], 1.0, 16)
    with pytest.raises(LeverError):
        act_rows([(3, 16, 1.0)], 1.0, 16)
    t = LeverTables(8, 4, 2, torch.float32, torch.device("cpu"), intermediate=16)
    assert t.is_identity() and bool((t.tables["act_keep"] == 1).all())
    s = t.bind(LeverPlan(act=pair))
    assert t.tables["act_keep"][3, s, 5] == 0.75 and t.tables["act_add"][6, s, 0] == 1.0
    t.release(s)
    assert t.is_identity()
    with pytest.raises(LeverError):
        LeverTables(8, 4, 2, torch.float32, torch.device("cpu")).bind(LeverPlan(act=pair))  # no act tables


@pytest.mark.parametrize("cls", [MultiSampleDecoder, CascadeDecoder])
@torch.inference_mode()
def test_act_rows_of_a_batch_match_their_solo_runs(model: KotodamaModel, cls) -> None:
    """A decode-span act lever on some rows of a batch: those rows follow the engine's own act-steered steps, the
    others are untouched."""
    eng = _engine(model, levers=2)
    s = eng.levers.bind(LeverPlan(act=_act(5, 1.0), span="decode"))
    prompt = _ids(10, 8)
    forced = _ids(5, 9)
    want = {}
    for slot in (0, s):
        eng.prefill(prompt, slot=slot)
        want[slot] = torch.stack([eng.step_logits(forced[:, t:t + 1])[0, -1].float().clone()
                                  for t in range(forced.shape[1])])
    dec = _dec(cls, eng)
    slots = [s, 0, s, 0]
    dec.start(eng.prefill(prompt), SamplingParams(temperature=0.8, repetition_penalty=1.0), slots=slots)
    got = torch.stack([dec.step_logits(forced.expand(ROWS, -1)[:, t:t + 1].contiguous()).float()
                       for t in range(forced.shape[1])])  # (T, B, V)
    for r, slot in enumerate(slots):
        torch.testing.assert_close(got[:, r], want[slot], **TOL)
    assert (want[s] - want[0]).abs().max() > 1e-3
