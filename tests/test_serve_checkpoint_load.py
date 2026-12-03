
import torch
import zstandard as zstd


from kotodama.serve.server import _load_checkpoint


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
