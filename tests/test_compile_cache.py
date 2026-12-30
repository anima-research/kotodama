"""The compiled-artifact store (kotodama.serve.compile_cache) and the gateway's compile_first startup: the key moves
with the model code and the engine flags (and not with anything that leaves the compiled code alone), artifacts
round-trip through the store, a missing or broken blob is a cold compile rather than a failed start, and the
gateway starts a pool's other replicas only once its first is ready."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from kotodama.serve import compile_cache


def _fields(monkeypatch, src: Path, **flags):
    monkeypatch.setattr(compile_cache, "SOURCE_PACKAGE", src)
    return compile_cache.key_fields({"model_size": "1b-tsumugi", "levers": 16, **flags})


def test_the_key_moves_with_the_code_and_the_engine_flags(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "model"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n")
    monkeypatch.delenv("KOTODAMA_ATTNRES_EPS_FP64_COMPAT", raising=False)
    base = compile_cache.cache_key(_fields(monkeypatch, src))
    assert base == compile_cache.cache_key(_fields(monkeypatch, src))  # stable
    assert base == compile_cache.cache_key(_fields(monkeypatch, src, checkpoint="/other.pt"))  # not an engine flag
    assert base != compile_cache.cache_key(_fields(monkeypatch, src, levers=0))
    monkeypatch.setenv("KOTODAMA_ATTNRES_EPS_FP64_COMPAT", "1")
    with_env = compile_cache.cache_key(_fields(monkeypatch, src))
    assert with_env != base
    (src / "a.py").write_text("x = 2\n")
    assert compile_cache.cache_key(_fields(monkeypatch, src)) != with_env


def test_cache_distinguishes_the_enabled_rotary_and_decoder_options(monkeypatch, tmp_path: Path):
    base = compile_cache.cache_key(_fields(monkeypatch, tmp_path, rope_fp32=True))

    def key(**options):
        return compile_cache.cache_key(_fields(monkeypatch, tmp_path, rope_fp32=True, **options))

    assert key(rope_table_exact=False, emulate_casts=False, prefill_buckets=[]) == base
    assert len({base, key(rope_table_exact=True), key(emulate_casts=True), key(prefill_buckets=[256, 128]),
                key(prefill_buckets=[256, 64])}) == 5


def test_cache_separates_vocabulary_sizes_and_resolved_routes(monkeypatch, tmp_path: Path):
    def key(**options):
        return compile_cache.cache_key(_fields(monkeypatch, tmp_path, **options))

    shapes = [
        key(vocab_size=49152),
        key(vocab_size=65535),
        key(vocab_size=65535, routing={"attn_res_boundaries": [0, 2]}),
        key(vocab_size=65535, routing={"attn_res_boundaries": [0, 3]}),
        key(vocab_size=65535, attnres_eps_fp64_compat=True),
    ]
    assert len(set(shapes)) == len(shapes)


def test_cache_distinguishes_rotary_table_shape_at_a_fixed_serving_limit(monkeypatch, tmp_path):
    def key(**options):
        return compile_cache.cache_key(_fields(monkeypatch, tmp_path, max_seq_len=4096, **options))

    assert key() == key(max_position_embeddings=None)
    assert len({key(), key(max_position_embeddings=8192), key(max_position_embeddings=32768)}) == 3
    # Frequency changes the table values. The buffers are graph inputs.
    assert key(rope_theta=10000.) == key(rope_theta=500000.)


def test_artifacts_round_trip_and_bad_blobs_compile_cold(monkeypatch, tmp_path: Path) -> None:
    import torch

    saved = {}
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: (b"blob-bytes", "info"))
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: saved.setdefault("loaded", b))
    fields = {"f": 1}
    assert compile_cache.load(tmp_path, "k1") is False  # nothing stored: cold
    path = compile_cache.save(tmp_path, "k1", fields)
    assert path is not None and path.read_bytes() == b"blob-bytes"
    assert (tmp_path / "k1.json").is_file() and not list(tmp_path.glob(".*.tmp"))
    assert compile_cache.load(tmp_path, "k1") is True and saved["loaded"] == b"blob-bytes"

    def broken(_b):
        raise RuntimeError("incompatible artifacts")

    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", broken)
    assert compile_cache.load(tmp_path, "k1") is False  # logged, then compiled cold
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: None)
    assert compile_cache.save(tmp_path, "k2", fields) is None


def test_compile_first_starts_the_rest_after_the_first_is_ready(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    import httpx

    from kotodama.serve import gateway

    cfg = gateway.load_config(str(Path(__file__).resolve().parents[1] / "configs" / "gateway-tsumugi.example.yaml"),
                              [0, 1, 2])
    cfg.workdir, cfg.spawn_stagger_s, cfg.compile_first = str(tmp_path), 0.0, True
    fleet = gateway.Fleet(cfg)
    events = []
    monkeypatch.setattr(fleet, "spawn", lambda r: events.append(("spawn", r.gpu)))

    async def ready(r):
        events.append(("ready", r.gpu))
        return True

    monkeypatch.setattr(gateway, "_cfg", cfg, raising=False)
    monkeypatch.setattr(gateway, "_fleet", fleet, raising=False)
    monkeypatch.setattr(gateway, "_wait_ready", ready)
    monkeypatch.setattr(gateway, "_http", httpx.AsyncClient(transport=httpx.MockTransport(
        lambda req: httpx.Response(503))), raising=False)  # nothing to adopt
    asyncio.run(gateway._adopt_or_spawn())
    assert events == [("spawn", 0), ("ready", 0), ("spawn", 1), ("spawn", 2)]


def test_compile_first_without_a_store_is_reported(monkeypatch, tmp_path: Path) -> None:
    from kotodama.serve import gateway

    import yaml

    monkeypatch.delenv("KOTODAMA_COMPILE_STORE", raising=False)
    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "gateway-tsumugi.example.yaml").read_text())
    example = tmp_path / "configs" / "gateway.yaml"
    example.parent.mkdir()
    example.write_text(yaml.safe_dump({**raw, "compile_first": True}))
    cfg = gateway.load_config(str(example), [0, 1])
    spec = cfg.models[0]
    assert not gateway.compile_store_set(cfg, spec)
    warned = []
    monkeypatch.setattr(gateway.logger, "warning", lambda msg, *args: warned.append(msg % args))
    gateway.load_config(str(example), [0, 1])
    assert len(warned) == 1 and "sets no compile store" in warned[0]
    monkeypatch.setenv("KOTODAMA_COMPILE_STORE", str(tmp_path))
    assert gateway.compile_store_set(cfg, spec)
    monkeypatch.delenv("KOTODAMA_COMPILE_STORE")
    spec.args = ["--compile_store", str(tmp_path)]
    assert gateway.compile_store_set(cfg, spec)
    spec.args = []
    cfg.env_extra = {"KOTODAMA_COMPILE_STORE": str(tmp_path)}
    assert gateway.compile_store_set(cfg, spec)


def test_the_key_moves_with_regional(monkeypatch, tmp_path: Path) -> None:
    src = tmp_path / "model"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n")
    assert (compile_cache.cache_key(_fields(monkeypatch, src, regional=True))
            != compile_cache.cache_key(_fields(monkeypatch, src, regional=False)))


def test_servers_starting_together_share_one_compile(monkeypatch, tmp_path: Path) -> None:
    """The first acquire of a missing key claims it; a second one waits while the claim is fresh and loads the blob
    once the claimant saves; a claim whose heartbeat stopped is taken over; a stored key is a hit with no claim."""
    import threading

    import torch

    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: (b"blob", "info"))
    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", lambda b: None)
    hit, claim = compile_cache.acquire(tmp_path, "k", poll_s=0.01)
    assert not hit and claim is not None and (tmp_path / "k.lock").is_file()

    got = {}
    waiter = threading.Thread(target=lambda: got.update(r=compile_cache.acquire(tmp_path, "k", poll_s=0.01)))
    waiter.start()
    waiter.join(0.3)
    assert waiter.is_alive()  # waiting on the fresh claim
    compile_cache.save(tmp_path, "k", {"f": 1})
    claim.release()
    waiter.join(5)
    assert got["r"] == (True, None) and not (tmp_path / "k.lock").exists()

    hit, dead = compile_cache.acquire(tmp_path, "k2", poll_s=0.01, beat_s=3600)
    assert not hit and dead is not None
    old = (tmp_path / "k2.lock").stat().st_mtime - 1000
    import os
    os.utime(tmp_path / "k2.lock", (old, old))  # its server died: no heartbeat since
    hit, claim2 = compile_cache.acquire(tmp_path, "k2", poll_s=0.01, stale_s=300)
    assert not hit and claim2 is not None
    claim2.release()
    dead._stop.set()

    hit, none = compile_cache.acquire(tmp_path, "k", poll_s=0.01)
    assert hit and none is None
