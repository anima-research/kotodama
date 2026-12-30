"""A weight average follows one training trajectory, including a full resume."""
from __future__ import annotations

from dataclasses import replace
import hashlib

import pytest
import torch

from kotodama import ckpt, presets
from kotodama.eval.model_loader import load_model
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
from kotodama.training import checkpoint as cp


def _net(monkeypatch, *, dtype=torch.bfloat16):
    torch.manual_seed(5)
    dims = dict(hidden_size=32, intermediate_size=64, head_dim=16, num_attention_heads=2, num_kv_heads=1,
                num_layers=6, loop_start=1, loop_len=2, loop_times=2, vocab_size=32, max_position_embeddings=64)
    monkeypatch.setitem(presets.SHAPES, "tiny-avg", dims)
    cfg = KotodamaModelConfig(**dims, attn_impl="sdpa", attn_res=True, attn_res_boundaries=[0, 1, 3, 5],
                              attn_res_energy_steps=2, rope_fp32=True, rope_table_exact=True)
    return KotodamaModel(cfg).to(dtype).eval()


def _save(folder, model, step, track, phase="plateau"):
    return cp.save_weights_only(folder, step, model, (step + 1) * 16, lineage=track, phase=phase)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_identity_ancestry_and_aliases(tmp_path, monkeypatch, dtype):
    m = _net(monkeypatch, dtype=dtype)
    track = cp.start_trajectory(None)
    paths = [_save(tmp_path, m, step, track) for step in (1, 2, 4)]
    dest = tmp_path / "means" / "result.pt"
    ckpt.main(["average", str(dest), *map(str, paths)])
    payload = ckpt.load(dest)
    assert payload["step"] == 4 and payload["tokens_consumed"] == 80
    assert payload["average"]["steps"] == [1, 2, 4]
    assert payload["average"]["method"] == "mean of 3" and payload["average"]["phase"] == "plateau"
    assert set(payload) == {"model", "step", "tokens_consumed", "average", "model_record"}
    assert payload["model_record"] == cp.model_record(m.config)
    sd = payload["model"]
    for k, v in m.state_dict().items():
        assert v.dtype == sd[k].dtype and torch.equal(v, sd[k]), k
    assert sd["layers.1.attn.q_proj.weight"].data_ptr() == sd["layers.3.attn.q_proj.weight"].data_ptr()
    assert sd["layers.1.attn_res_query"].data_ptr() != sd["layers.3.attn_res_query"].data_ptr()
    meta = {}
    r = load_model(dest, config_section="tiny-avg", device="cpu", overrides={"attn_impl": "sdpa"}, meta=meta)
    assert meta["average"] == ckpt.info(dest)["average"] == payload["average"]
    load_model(paths[-1], config_section="tiny-avg", device="cpu", overrides={"attn_impl": "sdpa"}, meta=meta)
    assert "average" not in meta
    assert r.layers[1].ffn is r.layers[3].ffn
    x = torch.tensor([[2, 1, 3]])
    with torch.no_grad():
        assert torch.equal(r(x)["logits"], m.float()(x)["logits"])
    with pytest.raises(FileExistsError):
        ckpt.average(paths, dest)
    with pytest.raises(ValueError, match="snapshot"):
        ckpt.average([paths[0], dest], tmp_path / "twice.pt")


def test_streaming_mean_is_not_last_value_or_multiple_visits_to_a_tie(tmp_path, monkeypatch):
    m = _net(monkeypatch)
    track = cp.start_trajectory(None)
    sources = []
    for step, value in enumerate([1., 5., 9.]):
        with torch.no_grad():
            m.layers[1].attn.q_proj.weight.fill_(value)
            m.final_res_query.fill_(value)
        sources.append(_save(tmp_path, m, step, track))
    sd = ckpt.load(ckpt.average(sources, tmp_path / "out.pt"))["model"]
    assert torch.all(sd["layers.1.attn.q_proj.weight"] == 5)
    assert torch.all(sd["layers.3.attn.q_proj.weight"] == 5)
    assert torch.all(sd["final_res_query"] == 5)
    assert sd["attn_res_energy_steps_buf"].item() == 2


def test_only_the_actual_ancestry_can_cross_a_full_restart(tmp_path, monkeypatch):
    m = _net(monkeypatch)
    track = cp.start_trajectory(None)
    a = _save(tmp_path / "root", m, 1, track)
    future = _save(tmp_path / "root", m, 4, track)
    parent = {"step": 2, "tokens_consumed": 48, "training_lineage": track}
    child = cp.start_trajectory(parent)
    b = _save(tmp_path / "left", m, 5, child)
    branch = _save(tmp_path / "right", m, 6, cp.start_trajectory(parent))
    warm = _save(tmp_path / "warm", m, 7, cp.start_trajectory(None))
    grand = cp.start_trajectory({"step": 5, "tokens_consumed": 96, "training_lineage": child})
    end = _save(tmp_path / "left", m, 8, grand)
    ckpt.average([a, b, end], tmp_path / "valid.pt")
    for paths in ([b, a], [a, a], [a, warm], [future, b], [b, branch], [branch, end]):
        with pytest.raises(ValueError, match="lineage|order"):
            ckpt.average(paths, tmp_path / "refused.pt")
        assert not (tmp_path / "refused.pt").exists()


@pytest.mark.parametrize("defect", ["shape", "dtype", "nan", "missing", "counter", "routing", "alias",
                                     "end", "lineage", "config", "phase", "full"])
def test_refuse_mismatch_without_writing(tmp_path, monkeypatch, defect):
    m = _net(monkeypatch)
    path = cp.start_trajectory(None)
    a = _save(tmp_path, m, 0, path)
    b = _save(tmp_path, m, 1, path)
    d = ckpt.load(b)
    sd = d["model"]
    k = "final_res_query"
    if defect == "shape":
        sd[k] = sd[k][:-1]
    if defect == "dtype":
        sd[k] = sd[k].float()
    if defect == "nan":
        sd[k][0] = torch.nan
    if defect == "missing":
        del sd[k]
    if defect == "counter":
        sd["attn_res_energy_steps_buf"].fill_(1)
    if defect == "routing":
        d["model_record"]["attn_res_boundaries"] = [0, 1, 4, 5]
    if defect == "alias":
        k = "layers.3.attn.q_proj.weight"
        sd[k] = sd[k].clone() + 1
    if defect == "end":
        d["tokens_consumed"] = 16
    if defect == "lineage":
        del d["training_lineage"]
    if defect == "config":
        d["snapshot"]["config_sha256"] = "0" * 64
    if defect == "phase":
        d["snapshot"]["phase"] = "decay"
    if defect == "full":
        d["scheduler"] = {}
    torch.save(d, b)
    with pytest.raises(ValueError):
        ckpt.average([a, b], tmp_path / "dest.pt")
    assert not (tmp_path / "dest.pt").exists()


def test_equal_size_different_tokenizer_and_explicit_config(tmp_path, monkeypatch):
    net = _net(monkeypatch)
    path = cp.start_trajectory(None)
    net.config = replace(net.config, tokenizer="group/one")
    a = _save(tmp_path, net, 0, path)
    net.config = replace(net.config, tokenizer="group/two")
    b = _save(tmp_path, net, 1, path)
    with pytest.raises(ValueError, match="tokenizer|config"):
        ckpt.average([a, b], tmp_path / "out.pt")
    net.config = replace(net.config, tokenizer="group/one", rope_theta=12000.)
    c = _save(tmp_path, net, 2, path)
    with pytest.raises(ValueError, match="config"):
        ckpt.average([a, c], tmp_path / "out.pt")


def test_average_requires_two_tracked_snapshots(tmp_path, monkeypatch):
    m = _net(monkeypatch)
    a = cp.save_weights_only(tmp_path, 5, m, 96)
    b = cp.save_weights_only(tmp_path, 6, m, 112)
    with pytest.raises(ValueError, match="snapshot"):
        ckpt.average([a, b], tmp_path / "invalid.pt")
    with pytest.raises(ValueError, match="two"):
        ckpt.average([a], tmp_path / "invalid.pt")


def test_file_tokenizer_relocation_and_mutation(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models

    words = ["<|endoftext|>", *(str(i) for i in range(31))]
    backend = Tokenizer(models.WordLevel({v: i for i, v in enumerate(words)}))
    path = tmp_path / "vocab.json"
    backend.save(str(path))
    net = _net(monkeypatch)
    net.config = replace(net.config, tokenizer=str(path),
                         tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    history = cp.start_trajectory(None)
    a = _save(tmp_path, net, 4, history)
    relocated = path.rename(tmp_path / "moved.json")
    net.config = replace(net.config, tokenizer=str(relocated))
    b = _save(tmp_path, net, 7, history)
    output = ckpt.average([a, b], tmp_path / "mean.pt")
    assert ckpt.load(output)["model_record"]["tokenizer"] == str(relocated)
    relocated.write_bytes(b"{}")
    with pytest.raises(ValueError, match="tokenizer.*digest"):
        ckpt.average([a, b], tmp_path / "wrong.pt")


def test_one_loaded_model_at_a_time(tmp_path, monkeypatch):
    import gc
    import weakref

    m = _net(monkeypatch, dtype=torch.float32)
    track = cp.start_trajectory(None)
    files = [_save(tmp_path, m, s, track) for s in range(4)]
    read = ckpt.load
    seen = []

    def watch(path, **opts):
        assert opts.get("mmap_weights") is True
        gc.collect()
        assert all(ref() is None for ref in seen)
        value = read(path, **opts)
        seen.append(weakref.ref(value["model"]["embed_tokens.weight"]))
        return value

    monkeypatch.setattr(ckpt, "load", watch)
    ckpt.average(files, tmp_path / "stream.pt")
    assert len(seen) == 4


def test_protocol_does_not_consume_the_training_random_stream():
    before = torch.get_rng_state().clone()
    a, b = cp.start_trajectory(None), cp.start_trajectory(None)
    assert a != b and torch.equal(torch.get_rng_state(), before)
    resumed = cp.start_trajectory({"step": 45, "tokens_consumed": 256})
    assert len(resumed) == 1 and resumed[0][1:] == (46, 256)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_finite_extremes_cannot_publish_infinite_mean(tmp_path, monkeypatch, dtype):
    m = _net(monkeypatch, dtype=dtype)
    path = cp.start_trajectory(None)
    with torch.no_grad():
        m.final_res_query.fill_(-torch.finfo(dtype).max)
        a = _save(tmp_path, m, 0, path)
        m.final_res_query.neg_()
        b = _save(tmp_path, m, 1, path)
        c = _save(tmp_path, m, 2, path)
    state = ckpt.load(ckpt.average([a, b], tmp_path / "opposite.pt"))["model"]
    assert (state["final_res_query"] == 0).all()
    state = ckpt.load(ckpt.average([b, c], tmp_path / "same.pt"))["model"]
    assert torch.equal(state["final_res_query"], m.final_res_query)


def test_low_precision_rounds_once_after_fp32_accumulation(tmp_path, monkeypatch):
    m = _net(monkeypatch)
    path = cp.start_trajectory(None)
    files = []
    expected = []
    with torch.no_grad():
        for i in range(8):
            m.layers[1].attn.q_proj.weight.normal_()
            files.append(_save(tmp_path, m, i, path))
            expected.append(m.layers[1].attn.q_proj.weight.float().clone())
    actual = ckpt.load(ckpt.average(files, tmp_path / "check.pt"))["model"]["layers.1.attn.q_proj.weight"]
    mean = sum(expected).div_(len(expected)).bfloat16()
    assert torch.equal(actual, mean)
