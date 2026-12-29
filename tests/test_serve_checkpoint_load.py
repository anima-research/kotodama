
import pytest
import torch

zstd = pytest.importorskip("zstandard", reason="compressed checkpoints need zstandard (kotodama[curation])")

from kotodama.serve.server import _load_checkpoint  # noqa: E402


def test_load_checkpoint_supports_plain_and_zstd_payloads(tmp_path):
    checkpoint = {"model": {"weight": torch.tensor([1.0, 2.0])}, "step": 7}
    plain_path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, plain_path)

    compressed_path = tmp_path / "checkpoint.pt.zst"
    with plain_path.open("rb") as source, compressed_path.open("wb") as target:
        zstd.ZstdCompressor().copy_stream(source, target)

    plain = _load_checkpoint(plain_path)
    compressed = _load_checkpoint(compressed_path)

    assert plain["step"] == compressed["step"] == 7
    assert torch.equal(plain["model"]["weight"], compressed["model"]["weight"])


def _tiny_strands_checkpoint(path):
    from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

    cfg = dict(hidden_size=64, num_layers=6, num_attention_heads=2, num_kv_heads=1, head_dim=32,
               intermediate_size=128, vocab_size=97, max_position_embeddings=64, attn_impl="sdpa", use_liger=False,
               attn_res=True, attn_res_boundaries=[0, 2, 4], strand_k=3, strand_link_layers=[2, 3],
               strand_link_partners="all", strand_team=True, strand_band_start=1, strand_merge_layer=4)
    model = KotodamaModel(KotodamaModelConfig(**cfg))
    torch.save({"model": model.state_dict(), "config": cfg, "step": 3}, path)
    return model


class _Tok:
    pad_token = None
    eos_token = "<eos>"

    def __len__(self) -> int:
        return 97

    def decode(self, ids) -> str:          # id 3 decodes to a newline: the server's whitespace-exempt set
        return "\n" if list(ids) == [3] else f"t{ids[0]}"


def test_strands_checkpoint_loads_with_its_own_config(tmp_path, monkeypatch):
    """--strands: the model is built from the checkpoint's saved config (strand_* fields), not a size preset; a
    checkpoint without strands is refused."""
    import pytest

    from kotodama.serve import server

    import types

    # load_model sets the server's module state; every name it reads or writes there is restored after the test
    for name in server.load_model.__code__.co_names:
        value = getattr(server, name, None)
        if hasattr(server, name) and not callable(value) and not isinstance(value, types.ModuleType):
            monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(server.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())
    ref = _tiny_strands_checkpoint(tmp_path / "strands.pt")
    model, _ = server.load_model(str(tmp_path / "strands.pt"), device="cpu", engine="reference", strands=True)
    assert model.config.strand_k == 3 and model.config.strand_merge_layer == 4
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), ref.state_dict().values()))
    torch.save({"model": {}, "config": {"hidden_size": 64}}, tmp_path / "plain.pt")
    with pytest.raises(ValueError, match="strands checkpoint"):
        server.load_model(str(tmp_path / "plain.pt"), device="cpu", engine="reference", strands=True)


def test_attn_impl_override_replaces_the_checkpoint_config_backend(tmp_path, monkeypatch):
    """--attn_impl: a strands checkpoint saved with one attention backend loads with another (fa4 is Blackwell-only),
    with the same weights; without the flag the checkpoint's own backend stands."""
    import types

    from kotodama.serve import server

    for name in server.load_model.__code__.co_names:
        value = getattr(server, name, None)
        if hasattr(server, name) and not callable(value) and not isinstance(value, types.ModuleType):
            monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(server.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())
    ref = _tiny_strands_checkpoint(tmp_path / "strands.pt")
    saved = torch.load(tmp_path / "strands.pt", weights_only=False)
    saved["config"]["attn_impl"] = "fa4"
    torch.save(saved, tmp_path / "strands-fa4.pt")
    monkeypatch.setattr(server, "_attn_impl_override", "sdpa")
    model, _ = server.load_model(str(tmp_path / "strands-fa4.pt"), device="cpu", engine="reference", strands=True)
    assert model.config.attn_impl == "sdpa"
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), ref.state_dict().values()))
    monkeypatch.setattr(server, "_attn_impl_override", None)
    model, _ = server.load_model(str(tmp_path / "strands.pt"), device="cpu", engine="reference", strands=True)
    assert model.config.attn_impl == ref.config.attn_impl


def test_strands_published_weights_load_with_release_keys_in_their_config(tmp_path, monkeypatch):
    """Published weights (model.safetensors + aliases.json + config.json, as on the Hub) of a looped strands model:
    config.json carries release keys beside the model config (name, step, tokenizer, tokens_consumed); --strands
    builds the model from the config's fields and loads every weight, loop repeats re-tied."""
    import dataclasses
    import json
    import types

    from safetensors.torch import save_file

    from kotodama.model.llama import KotodamaModel, KotodamaModelConfig
    from kotodama.serve import server

    for name in server.load_model.__code__.co_names:
        value = getattr(server, name, None)
        if hasattr(server, name) and not callable(value) and not isinstance(value, types.ModuleType):
            monkeypatch.setattr(server, name, value)
    monkeypatch.setattr(server.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())
    cfg = KotodamaModelConfig(hidden_size=64, num_layers=10, num_attention_heads=2, num_kv_heads=1, head_dim=32,
                              intermediate_size=128, vocab_size=97, max_position_embeddings=64, attn_impl="sdpa",
                              use_liger=False, attn_res=True, attn_res_boundaries=[0, 2, 5, 8], loop_start=2,
                              loop_len=3, loop_times=2, strand_k=3, strand_link_layers=[3, 6],
                              strand_link_partners="all", strand_team=True, strand_band_start=2,
                              strand_merge_layer=8, strand_delta_rank=4)
    ref = KotodamaModel(cfg)
    sd = ref.state_dict()
    first: dict[int, str] = {}
    aliases: dict[str, str] = {}
    for key, t in sd.items():                       # loop repeats share tensors: published once, aliased
        if t.data_ptr() in first:
            aliases[key] = first[t.data_ptr()]
        else:
            first[t.data_ptr()] = key
    assert aliases
    d = tmp_path / "published"
    d.mkdir()
    save_file({k: v.contiguous() for k, v in sd.items() if k not in aliases}, str(d / "model.safetensors"))
    (d / "aliases.json").write_text(json.dumps(aliases))
    (d / "config.json").write_text(json.dumps({**dataclasses.asdict(cfg), "name": "strands-tiny", "step": 12,
                                               "tokenizer": "some/tokenizer", "tokens_consumed": 3456}))
    model, _ = server.load_model(str(d), device="cpu", engine="reference", strands=True)
    assert model.config.strand_k == 3 and model.config.loop_start == 2
    loaded = model.state_dict()
    assert all(torch.equal(loaded[k], v) for k, v in sd.items())
