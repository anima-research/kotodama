"""Load a strands model and run it each way: plain, as separate selves (links live, links cut, private deltas off),
and fronted (the selves merged into one voice), sampling a continuation that shows which self fronted each word.
With ``--mix``, the merge also runs as a voice dial: the selves' weights fixed by hand.

  tools/run_py.sh -m scripts.eval.strands_example [--model <ckpt>] [--prompt TEXT] [--max_new N] [--mix 0,1,1,0]

<ckpt> is anything kotodama.ckpt.load takes: hf:REPO[@REVISION], a published-weights directory, or a checkpoint file.

A strands model splits its middle layers into K selves. Every self runs the shared bottom layers on its own row of
the batch, adds its private low-rank delta in the middle band, and reads the other selves' states through the joint
links at a few layers. Run separately, each self finishes the network on its own row. Fronted, the selves' states are
blended per token at the merge layer by learned weights and one stream finishes the network. ``--mix`` takes one
weight per self (normalised to sum 1) and replaces the learned weights at every position.
Needs a GPU: the fused kernels (Liger RMSNorm / SwiGLU) are Triton.
"""
from __future__ import annotations

import argparse
from dataclasses import fields

import torch
from transformers import AutoTokenizer

from kotodama import ckpt, presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

PAD_TICK = 2**30   # tick for padding slots (strand_valid is False there too)


def load_model(ref: str, dev: torch.device) -> KotodamaModel:
    ck = ckpt.load(ref)
    names = {f.name for f in fields(KotodamaModelConfig)}
    model = KotodamaModel(KotodamaModelConfig(**{k: v for k, v in ck["config"].items() if k in names}),
                          init_weights=False)
    model.load_state_dict(ck["model"])
    return model.to(dev, torch.bfloat16).eval()


def strand_batch(rows: list[tuple[list[int], list[int]]], dev: torch.device):
    """rows: B*K entries (episode b, self k at row b*K + k), each (token ids, ticks). An empty row is a silent self."""
    L = max(1, max(len(i) for i, _ in rows))
    ids = torch.zeros(len(rows), L, dtype=torch.long)
    ticks = torch.full((len(rows), L), PAD_TICK, dtype=torch.long)
    valid = torch.zeros(len(rows), L, dtype=torch.bool)
    for r, (i_, t_) in enumerate(rows):
        if i_:
            ids[r, :len(i_)] = torch.tensor(i_)
            ticks[r, :len(t_)] = torch.tensor(t_)
            valid[r, :len(i_)] = True
    return ids.to(dev), ticks.to(dev), valid.to(dev)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="hf:LuxiaSL/kotodama-strands-500m")
    p.add_argument("--prompt", default="There are three things you should know before you begin.")
    p.add_argument("--max_new", type=int, default=40)
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mix", default="", help="the voice dial: one weight per self, e.g. 0,1,1,0 (comma-separated)")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a GPU: the fused kernels (Liger RMSNorm / SwiGLU) are Triton")
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    # bf16 weights under bf16 autocast (the link projections expect the autocast)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        run(a, dev)


def run(a: argparse.Namespace, dev: torch.device) -> None:
    tok = AutoTokenizer.from_pretrained(presets.TOKENIZER_NAME)
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    model = load_model(a.model, dev)
    K = model.config.strand_k
    W = model.get_lm_head_weight().float()

    def top(h: torch.Tensor, n: int = 5) -> str:
        lp = torch.log_softmax(torch.nn.functional.linear(h.float(), W), -1)
        v, i = lp.topk(n)
        return "  ".join(f"{tok.decode([int(t)])!r} {float(x):.2f}" for x, t in zip(v, i))

    print(f"{K} selves")
    # 1. plain: no strand_ticks, so one stream through the shared trunk (no selves, no links, no deltas)
    q = enc("The lighthouse keeper opened the door and")
    h = model(torch.tensor([q], device=dev), return_hidden=True)["hidden"]
    print("plain        |", top(h[0, -1]))

    # 2. separate selves, one text each. Ticks are turn numbers on a shared clock: a self reads a partner's tokens
    #    from earlier ticks in full and same-tick tokens up to its own position; tick -1 is a shared trunk prefix.
    texts = ["Mira: I left the key under the blue pot.", "Tomas: The train to the coast leaves at noon.",
             "Ana: My sister plays the cello on Sundays.", "Wren: Where did Mira leave the key? Under the"]
    texts = (texts + [""] * K)[:K]
    rows = [(enc(t), [0] * len(enc(t))) for t in texts]
    ids, ticks, valid = strand_batch(rows, dev)
    asker = len(texts[:4]) - 1
    last = len(rows[asker][0]) - 1

    def selves(tag: str) -> None:
        h = model(ids, strand_ticks=ticks, strand_valid=valid, return_hidden=True)["hidden"]   # (B*K, S, D)
        print(f"self {asker + 1} {tag:6s}|", top(h[asker, last]))

    selves("live")
    model.strand_cut = True            # the links write nothing: each self alone
    selves("cut")
    model.strand_cut = False
    model.strand_delta_off = True      # private deltas off: the shared trunk's prior, links live
    selves("no-dlt")
    model.strand_delta_off = False

    # 3. fronted: every self gets the same text, the selves merge at the merge layer, one output. merge_w (B, S, K)
    #    says how much each self fronted each token; a word is tagged with the self holding the most weight.
    def fronted(tags: bool = True) -> str:
        seq = enc(a.prompt)
        out: list[tuple[str, int]] = []
        for _ in range(a.max_new):
            rows = [(seq, [0] * len(seq))] * K
            ids, ticks, valid = strand_batch(rows, dev)
            o = model(ids, strand_ticks=ticks, strand_valid=valid, strand_merge_mid=True, return_hidden=True)
            lg = torch.nn.functional.linear(o["hidden"][0, len(seq) - 1].float(), W)
            pr = torch.softmax(lg / a.temp, -1)
            sp, si = pr.sort(descending=True)
            sp = sp * ((sp.cumsum(-1) - sp) < a.top_p)
            nxt = int(si[torch.multinomial(sp / sp.sum(), 1)])
            if nxt == tok.eos_token_id:
                break
            lead = int(o["merge_w"][0, len(seq) - 1].float().argmax())
            out.append((tok.decode([nxt]), lead))
            seq = seq + [nxt]
        text, cur = a.prompt, None             # a marker <k> wherever the fronting self changes (learned weights only)
        for t, k in out:
            if tags and k != cur and t.strip():
                lead_ws = t[:len(t) - len(t.lstrip())]
                text += f"{lead_ws}<{k + 1}>{t.lstrip()}"
                cur = k
            else:
                text += t
        return text

    print("fronted      |", fronted())

    # 4. the voice dial: the merge's weights fixed by hand (model.strand_merge.mix), the same at every position.
    #    One weight per self, normalised to sum 1; a self with weight 0 is left out of the merge.
    if a.mix:
        try:
            mix = [float(x) for x in a.mix.split(",")]
        except ValueError:
            raise SystemExit(f"--mix {a.mix!r}: comma-separated numbers, one per self") from None
        if len(mix) != K:
            raise SystemExit(f"--mix has {len(mix)} weights; this model has {K} selves")
        model.strand_merge.mix = mix
        print(f"mix {a.mix:8s}|", fronted(tags=False))
        model.strand_merge.mix = None

    # Other eval switches (kotodama/model/strands.py, StrandLink): model.strand_hear is a (K, K) reader x source keep
    # mask over link keys; link.value_off / link.value_mask zero a source's values with the weights unchanged;
    # link.record_mass = True keeps per-source attention mass in link.last_mass. The links live in
    # model.strand_links, keyed by layer; the merge is model.strand_merge (its .present picks the selves merged,
    # its .mix fixes their weights).


if __name__ == "__main__":
    main()
