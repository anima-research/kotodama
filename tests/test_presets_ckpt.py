"""presets = the one shape table; ckpt = load/strip/registry round trips (CPU)."""

from __future__ import annotations

import shutil

import pytest
import torch

from kotodama import ckpt, presets
from kotodama.model.llama import KotodamaModel, KotodamaModelConfig

# The pinned shape values of these presets (existing checkpoints load against them).
# A change here is a model change.
HISTORICAL = {
    "3b": (3072, 28, 24, 8, 128, 8192),
    "7b": (4096, 32, 32, 8, 128, 14336),
    "intermediate": (1024, 28, 8, 4, 128, 2816),
    "proxy": (512, 28, 4, 2, 128, 1408),
    "smoke": (256, 4, 4, 2, 64, 512),
}
KEYS = ("hidden_size", "num_layers", "num_attention_heads", "num_kv_heads", "head_dim", "intermediate_size")


@pytest.mark.parametrize("name", sorted(HISTORICAL))
def test_shapes_are_historical(name):
    s = presets.shape(name)
    assert tuple(s[k] for k in KEYS) == HISTORICAL[name]


def test_aliases_and_boundaries():
    assert presets.shape("full") == presets.shape("model") == presets.shape("3b")
    assert presets.shape("8b") == presets.shape("7b")
    assert presets.DD3B == (0, 1, 3, 7, 15, 19, 24)
    assert presets.DDV1 == (0, 3, 7, 12, 21, 25)
    with pytest.raises(KeyError):
        presets.shape("nope")


def test_shape_is_a_copy():
    presets.shape("3b")["hidden_size"] = 1
    assert presets.shape("3b")["hidden_size"] == 3072


def test_defaults_cover_the_rest():
    cfg = KotodamaModelConfig(**presets.shape("3b"))
    assert (cfg.rope_theta, cfg.norm_eps, cfg.qk_norm, cfg.tie_word_embeddings, cfg.z_loss_weight) == (
        500000.0, 1e-5, True, True, 1e-5)


@pytest.fixture
def tiny_ckpt(tmp_path):
    torch.manual_seed(0)
    model = KotodamaModel(KotodamaModelConfig(**presets.shape("smoke")))
    state = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
    path = tmp_path / "step_00000010.pt"
    torch.save({"model": state, "step": 10, "tokens_consumed": 1234,
                "optimizer": {"state": {}, "param_groups": []}}, path)
    return path, model.state_dict()


def test_load_and_model_state(tiny_ckpt):
    path, ref = tiny_ckpt
    state = ckpt.model_state(ckpt.load(path))
    assert state.keys() == ref.keys()
    assert all(torch.equal(state[k], ref[k]) for k in ref)


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd binary not installed")
def test_strip_zst_round_trip(tiny_ckpt, tmp_path):
    path, ref = tiny_ckpt
    out = ckpt.strip(path, tmp_path / "out" / "m.pt.zst")
    assert out.exists() and not out.with_suffix("").exists()
    back = ckpt.load(out)
    assert "optimizer" not in back and back["step"] == 10
    assert all(torch.equal(back["model"][k], ref[k]) for k in ref)
    meta = ckpt.info(out)
    assert meta["step"] == 10 and not meta["has_optimizer"]
    with pytest.raises(FileExistsError):
        ckpt.strip(path, out)


def test_strip_bf16(tiny_ckpt, tmp_path):
    path, _ = tiny_ckpt
    out = ckpt.strip(path, tmp_path / "m.pt", bf16=True)
    assert ckpt.info(out)["dtypes"] == ["torch.bfloat16"]


def test_registry_resolution(tiny_ckpt, tmp_path, monkeypatch):
    path, _ = tiny_ckpt
    reg = tmp_path / "private.yaml"
    reg.write_text(f"tiny:\n  path: {path.name}\n  size: smoke\n  boundaries: null\n")
    monkeypatch.setenv("KOTODAMA_DATA_ROOT", str(path.parent))
    monkeypatch.setenv("KOTODAMA_CKPT_REGISTRY", str(reg))
    assert ckpt.resolve("tiny") == path
    assert ckpt.registry()["tiny"].boundaries is None
    assert "kotodama-3b-base-final" in ckpt.registry()
    with pytest.raises(FileNotFoundError):
        ckpt.resolve("kotodama-3b-base-final")  # registered, absent under this data root
    with pytest.raises(FileNotFoundError):
        ckpt.resolve("no-such-name")


def test_decompress_cached_does_not_collide_on_basename(tmp_path, monkeypatch):
    """Two different checkpoints with the same filename must never share a cache
    entry (every ladder arm ends in step_00014304.pt.zst)."""
    import shutil
    import subprocess

    import pytest
    import torch

    from kotodama import ckpt

    if shutil.which("zstd") is None:
        pytest.skip("zstd not on PATH")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    paths = []
    for run, val in (("a0", 1.0), ("a1", 2.0)):
        d = tmp_path / run
        d.mkdir()
        pt = d / "step_00000029.pt"
        torch.save({"model": {"w": torch.full((4,), val)}}, pt)
        subprocess.run(["zstd", "-q", "--rm", str(pt), "-o", str(pt) + ".zst"], check=True)
        paths.append(d / "step_00000029.pt.zst")
    out_a, out_b = ckpt.decompress_cached(paths[0]), ckpt.decompress_cached(paths[1])
    assert out_a != out_b
    assert torch.load(out_a)["model"]["w"][0].item() == 1.0
    assert torch.load(out_b)["model"]["w"][0].item() == 2.0


def test_1b_deep_matches_1b_budget():
    """1b-deep: same parameter budget as the 1b (within 1%), ~1.86x the depth, valid AttnRes boundaries."""
    deep, base = presets.shape("1b-deep"), presets.shape("1b")
    assert deep["num_layers"] == 52 and base["num_layers"] == 28
    assert deep["hidden_size"] == deep["num_attention_heads"] * deep["head_dim"]
    assert deep["num_attention_heads"] % deep["num_kv_heads"] == 0

    def n_params(shape, bounds):
        m = KotodamaModel(KotodamaModelConfig(**shape, attn_res=True, attn_res_boundaries=list(bounds)))
        return sum(p.numel() for p in m.parameters())

    b = presets.DEFAULT_BOUNDARIES["1b-deep"]
    assert b[0] == 0 and list(b) == sorted(set(b)) and b[-1] < deep["num_layers"]
    nd, nb = n_params(deep, b), n_params(base, presets.DEFAULT_BOUNDARIES["1b"])
    assert abs(nd - nb) / nb < 0.01, (nd, nb)


def test_serve_knows_1b_deep():
    """The server can load 1b-deep checkpoints: its 1b-deep config is the preset shape + the preset boundaries."""
    from kotodama.serve import server
    cfg = server.MODEL_CONFIGS["1b-deep"]
    assert all(cfg[k] == v for k, v in presets.shape("1b-deep").items())
    assert list(cfg["attn_res_boundaries"]) == list(presets.DEFAULT_BOUNDARIES["1b-deep"])
    assert cfg["attn_res"] is True


def test_preset_1b_standard():
    """1b-standard: the 1b shape, its own fitted boundaries (seven block starts, ascending, inside 28 layers, layer 14 in a
    block of >= 8 layers), and configs/standard-1b.yaml differs from tsumugi-1b.yaml only in shape, boundaries, AttnRes
    numerics and its shm dir."""
    import sys

    from kotodama.training import train

    assert presets.shape("1b-standard") == presets.shape("1b")
    b = presets.DEFAULT_BOUNDARIES["1b-standard"]
    assert b == presets.STANDARD_FIT == (0, 1, 4, 10, 12, 20, 23)
    n = presets.shape("1b-standard")["num_layers"]
    assert b[0] == 0 and list(b) == sorted(set(b)) and b[-1] < n
    ends = list(b[1:]) + [n]
    start, end = next((s, e) for s, e in zip(b, ends) if s <= 14 < e)
    assert end - start >= 8

    def parsed(config: str):
        old = sys.argv
        try:
            sys.argv = ["train.py", "--config", config]
            return vars(train.parse_args())
        finally:
            sys.argv = old

    std, tsu = parsed("configs/standard-1b.yaml"), parsed("configs/tsumugi-1b.yaml")
    assert std["model_size"] == "1b-standard" and std["attn_res_boundaries"] == "0,1,4,10,12,20,23"
    assert std["attnres_eps_fp64_compat"] is False and tsu["attnres_eps_fp64_compat"] is True
    differ = {k for k in std if std[k] != tsu.get(k)}
    assert differ <= {"model_size", "attn_res_boundaries", "attnres_eps_fp64_compat", "checkpoint_shm_dir", "config", "_config_file"}, differ


def test_prerelease_shape_name_still_resolves():
    from kotodama import presets
    from kotodama.serve import server

    # the pre-release name stays loadable: checkpoints and published config.json files carry it
    assert presets.resolve("1b-moonshot-loop") == "1b-tsumugi"
    assert presets.shape("1b-moonshot-loop") == presets.shape("1b-tsumugi")
    assert presets.DEFAULT_BOUNDARIES["1b-moonshot-loop"] == presets.TSUMUGI_LOOP
    assert server.model_config_for("1b-moonshot-loop") is server.MODEL_CONFIGS["1b-tsumugi"]
    assert server.model_config_for("no-such-shape") is None


def test_parse_boundaries_is_the_one_spec_parser():
    """Every CLI's AttnRes boundary flag goes through presets.parse_boundaries: names, comma lists, none."""
    import pytest

    from kotodama import presets
    assert presets.parse_boundaries("dd3b") == list(presets.DD3B)
    assert presets.parse_boundaries("ddv1") == list(presets.DDV1)
    assert presets.parse_boundaries("0, 3,7,") == [0, 3, 7]
    for off in ("none", "off", "null", "NONE"):
        assert presets.parse_boundaries(off) is None
    with pytest.raises(ValueError, match="AttnRes boundaries"):
        presets.parse_boundaries("bogus")
    from kotodama.eval import uncheatable
    assert uncheatable.parse_boundaries is presets.parse_boundaries


def test_model_config_is_shape_plus_trained_geometry():
    """presets.model_config = the shape + AttnRes at its trained boundaries; the server's table is built from it."""
    import pytest

    from kotodama import presets
    assert presets.model_config("3b") == {**presets.shape("3b"), "attn_res": True,
                                          "attn_res_boundaries": list(presets.DD3B)}
    assert presets.model_config("1b-moonshot-loop") == presets.model_config("1b-tsumugi")     # alias
    assert "attn_res" not in presets.model_config("smoke")                                   # no trained geometry
    pytest.importorskip("fastapi")
    from kotodama.serve import server
    for name, cfg in server.MODEL_CONFIGS.items():
        assert cfg == {**presets.model_config(name), **server.SERVE_FIELDS}
