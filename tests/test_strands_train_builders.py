"""The strands data builders (kotodama.data.strands) on tiny synthetic inputs: output format, determinism by seed and
the refusals. npz shards carry a write timestamp in their zip headers, so builds are compared array by array."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kotodama.data.strands import dealt, diets, path_from_env, permute, plain_mix
from kotodama.training.strands_episodes import iter_episodes, load_episode_shards

SEQ = plain_mix.SEQ


def _arrays(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _same_tree(a: Path, b: Path) -> None:
    fa = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    fb = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert fa == fb and fa
    for rel in fa:
        if rel.suffix == ".npz":
            x, y = _arrays(a / rel), _arrays(b / rel)
            assert x.keys() == y.keys()
            for k in x:
                assert x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k]), (rel, k)
        else:
            ta, tb = (a / rel).read_text(), (b / rel).read_text()
            assert ta.replace(str(a), "") == tb.replace(str(b), ""), rel


def test_path_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KOTODAMA_TEST_PATH", raising=False)
    assert path_from_env("/x", "KOTODAMA_TEST_PATH", "--x") == "/x"
    with pytest.raises(SystemExit, match="KOTODAMA_TEST_PATH"):
        path_from_env(None, "KOTODAMA_TEST_PATH", "--x")
    monkeypatch.setenv("KOTODAMA_TEST_PATH", "/from/env")
    assert path_from_env(None, "KOTODAMA_TEST_PATH", "--x") == "/from/env"


# ── plain_mix ──
@pytest.fixture()
def tokenized(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "tokenized"
    src.mkdir()
    rng = np.random.default_rng(0)
    for nm, base in (("alpha", 1000), ("beta", 2000), ("gamma", 3000)):
        (base + rng.integers(0, 500, 3 * SEQ)).astype(np.uint16).tofile(src / f"{nm}.bin")
    prov = tmp_path / "train.provenance.json"
    prov.write_text(json.dumps({"sources": ["x/alpha.bin", "x/beta.bin", "x/gamma.bin", "x/missing.bin"],
                                "chunks_per_source": [6, 3, 1, 5]}))
    return src, prov


def test_plain_mix_draws_windows_by_share_and_is_seeded(tmp_path: Path, tokenized, monkeypatch) -> None:
    src, prov = tokenized
    monkeypatch.setenv(plain_mix.PROV_ENV, str(prov))
    monkeypatch.setenv(plain_mix.SRC_DIR_ENV, str(src))
    args = ["--tokens", str(12 * SEQ), "--exclude", "gamma", "--workers", "1", "--chunks_per_job", "5"]
    plain_mix.main(["--out", str(tmp_path / "a.bin"), *args])
    plain_mix.main(["--out", str(tmp_path / "b.bin"), *args])
    plain_mix.main(["--out", str(tmp_path / "c.bin"), *args, "--seed", "2"])
    a = np.fromfile(tmp_path / "a.bin", dtype=np.uint16)
    assert a.size == 12 * SEQ
    assert (tmp_path / "a.bin").read_bytes() == (tmp_path / "b.bin").read_bytes()
    assert (tmp_path / "a.bin").read_bytes() != (tmp_path / "c.bin").read_bytes()
    man = json.loads((tmp_path / "a.bin.manifest.json").read_text())
    assert man["excluded"] == ["gamma"] and man["missing_sources_skipped"] == ["missing"]
    assert man["shares"] == {"alpha": round(6 / 9, 5), "beta": round(3 / 9, 5)}
    assert sum(man["chunks"].values()) == 12
    srcs = {nm: np.fromfile(src / f"{nm}.bin", dtype=np.uint16) for nm in ("alpha", "beta")}
    for c in range(12):
        w = a[c * SEQ:(c + 1) * SEQ]
        nm = "alpha" if w[0] < 2000 else "beta"
        assert srcs[nm].tobytes().find(w.tobytes()) % 2 == 0      # a window of its source
    with pytest.raises(SystemExit, match="exists"):
        plain_mix.main(["--out", str(tmp_path / "a.bin"), *args])
    with pytest.raises(SystemExit, match="unknown sources"):
        plain_mix.main(["--out", str(tmp_path / "d.bin"), *args[:2], "--exclude", "delta"])


def test_plain_mix_needs_its_paths(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(plain_mix.PROV_ENV, raising=False)
    monkeypatch.delenv(plain_mix.SRC_DIR_ENV, raising=False)
    with pytest.raises(SystemExit, match="--prov"):
        plain_mix.main(["--out", str(tmp_path / "x.bin"), "--tokens", "4096"])


# ── dealt ──
@pytest.fixture()
def train_bin(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    chunks = []
    for c in range(24):
        ch = rng.integers(1, 40000, SEQ).astype(np.uint16)
        if c % 3 == 2:
            ch[::300] = 0                         # short documents only: never kept
        else:
            ch[int(rng.integers(0, 200))] = 0
            ch[int(rng.integers(3000, SEQ))] = 0  # one long document between two EOS
        chunks.append(ch)
    p = tmp_path / "train.bin"
    np.concatenate(chunks).tofile(p)
    return p


DEALT_ARGS = ["--episodes", "12", "--heldout", "3", "--start_frac", "0", "--min_doc", "1024", "--trunk", "64",
              "--max_branch", "448", "--chunks_per_shard", "6", "--keep_rate", "1", "--workers", "1",
              "--scheme_weights", "spans:1,chunks:1,parallel:1,rounds:1"]


def test_dealt_format_and_determinism(tmp_path: Path, train_bin: Path) -> None:
    dealt.main(["--train_bin", str(train_bin), "--out", str(tmp_path / "a"), *DEALT_ARGS])
    dealt.main(["--train_bin", str(train_bin), "--out", str(tmp_path / "b"), *DEALT_ARGS])
    _same_tree(tmp_path / "a", tmp_path / "b")
    man = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert man["episodes"] == sum(man["by_scheme"].values()) > 0
    assert (tmp_path / "a" / "strands" / "heldout" / "shard_00000.npz").exists()
    shards = load_episode_shards(tmp_path / "a" / "strands" / "train")
    lin_shards = load_episode_shards(tmp_path / "a" / "linear" / "train")
    n = 0
    for ep in iter_episodes(shards, dealt.K, 0, 1, seed=0, loop=False):
        n += 1
        assert len(ep) == dealt.K
        trunk = ep[0][0][:64]
        for k, (ids, tk, ls) in enumerate(ep):
            assert ids.dtype == np.uint16 and tk.dtype == np.int32 and ls.dtype == np.uint8
            assert np.array_equal(ids[:64], trunk) and (tk[:64] == -1).all()
            assert (ls[:64] == (1 if k == 0 else 0)).all()          # the trunk's loss counts once
            assert len(ids) <= 2048 and 0 not in ids
    lin = sum(1 for _ in iter_episodes(lin_shards, 1, 0, 1, seed=0, loop=False))
    assert n == lin == man["episodes"] - man["heldout_episodes"]


def test_dealt_episode_schemes() -> None:
    doc = np.arange(1, 1 + 64 + 1200, dtype=np.uint16)
    for scheme in dealt.SCHEMES:
        strands, lin = dealt.episode(doc, 64, np.random.default_rng(0), scheme)
        body = [ids[64:] for ids, _, _ in strands]
        if scheme == "rounds":
            assert np.array_equal(lin, doc[:len(lin)])
            assert all(len(s[0]) <= 2048 for s in strands)
        else:
            assert np.array_equal(lin, doc)
            assert sorted(np.concatenate(body).tolist()) == doc[64:].tolist()   # every branch token dealt once
        if scheme == "chunks":
            assert [int(tk[64]) for _, tk, _ in strands] == [0, 1, 2, 3]
        if scheme == "parallel":
            assert all((tk[64:] == 0).all() for _, tk, _ in strands)
    with pytest.raises(SystemExit, match="unknown schemes"):
        dealt.parse_scheme_weights("spans:1,braids:1")


# ── permute ──
def _dealt_source(tmp_path: Path, train_bin: Path) -> Path:
    src = tmp_path / "dealt"
    dealt.main(["--train_bin", str(train_bin), "--out", str(src), *DEALT_ARGS])
    return src / "strands"


def test_permute_moves_rows_whole_and_rederives(tmp_path: Path, train_bin: Path) -> None:
    src = _dealt_source(tmp_path, train_bin)
    permute.main(["--src", str(src), "--out", str(tmp_path / "p"), "--save_perms"])
    permute.main(["--src", str(src), "--out", str(tmp_path / "q")])
    for split in ("train", "heldout"):
        for sh in sorted((src / split).glob("*.npz")):
            z, p, q = _arrays(sh), _arrays(tmp_path / "p" / split / sh.name), _arrays(tmp_path / "q" / split / sh.name)
            for f in permute.FIELDS + ("strand_offsets",):
                assert np.array_equal(p[f], q[f])
            off, poff = z["strand_offsets"], p["strand_offsets"]
            perm = p["perm"]
            assert perm.dtype == np.int8 and perm.shape == ((len(off) - 1) // 4, 4)
            for e in range(perm.shape[0]):
                assert sorted(perm[e].tolist()) == [0, 1, 2, 3]
                for j in range(4):
                    r_new, r_old = 4 * e + j, 4 * e + int(perm[e, j])
                    for f in permute.FIELDS:
                        assert np.array_equal(p[f][poff[r_new]:poff[r_new + 1]], z[f][off[r_old]:off[r_old + 1]])
    permute.main(["--src", str(src), "--out", str(tmp_path / "q"), "--perms_only"])
    for split in ("train", "heldout"):
        for sh in sorted((src / split).glob("*.npz")):
            saved = np.load(tmp_path / "q" / "perms" / split / (sh.stem + ".npy"))
            assert np.array_equal(saved, _arrays(tmp_path / "p" / split / sh.name)["perm"])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        permute.main(["--src", str(src), "--out", str(tmp_path / "p")])
    with pytest.raises(SystemExit, match="does not reproduce"):
        permute.main(["--src", str(src), "--out", str(tmp_path / "q"), "--perms_only", "--seed", "7"])


def test_permute_refuses_identity_shards(tmp_path: Path) -> None:
    sh = tmp_path / "src" / "shard_00000.npz"
    sh.parent.mkdir()
    np.savez(sh, ids=np.arange(8, dtype=np.uint16), ticks=np.zeros(8, np.int32), loss=np.ones(8, np.uint8),
             strand_offsets=np.arange(0, 9, 2, dtype=np.int64), owner=np.zeros(1, np.int16))
    with pytest.raises(SystemExit, match="unexpected arrays"):
        permute.permute_shard(sh, tmp_path / "out.npz", 4, 0)
    np.savez(sh, ids=np.arange(6, dtype=np.uint16), ticks=np.zeros(6, np.int32), loss=np.ones(6, np.uint8),
             strand_offsets=np.arange(0, 7, 2, dtype=np.int64))
    with pytest.raises(SystemExit, match="multiple of K"):
        permute.permute_shard(sh, tmp_path / "out.npz", 4, 0)


# ── diets ──
def test_insert_facts_modes() -> None:
    NL, DOT = 9, 8
    w = np.array([1, 2, DOT, 3, NL, NL, 4, 5, NL, 6], np.int64)
    fact = [70, 71]
    rng = lambda: np.random.default_rng(0)
    out = diets.insert_facts(w, [fact], rng(), "start", nl=NL, dot=DOT)
    assert out.tolist() == fact + [NL, NL] + w.tolist()
    out = diets.insert_facts(w, [fact], rng(), "para", nl=NL, dot=DOT)
    assert out.tolist() == w[:6].tolist() + fact + [NL, NL] + w[6:].tolist()     # the one paragraph break
    out = diets.insert_facts(w, [fact], rng(), "line", nl=NL, dot=DOT).tolist()
    assert len(out) == len(w) + 3 and out[out.index(70) - 1] == NL
    out = diets.insert_facts(np.array([1, 2, 3], np.int64), [fact], rng(), "para", nl=NL, dot=DOT)
    assert out.tolist() == fact + [NL, NL, 1, 2, 3]                             # no break: at the start
    for seed in range(20):
        out = diets.insert_facts(w, [fact], np.random.default_rng(seed), "sentence", nl=NL, dot=DOT).tolist()
        i = out.index(70)
        assert out[i + 2:i + 4] == [NL, NL] and (out[i - 2:i] == [NL, NL])


def test_n_facts() -> None:
    rng = np.random.default_rng(0)
    assert diets.n_facts(2.0, rng) == 2 and rng.random() == np.random.default_rng(0).random()   # no draw
    draws = [diets.n_facts(1.5, np.random.default_rng(s)) for s in range(200)]
    assert set(draws) == {1, 2}


def test_open_source_names_need_a_dir(tmp_path: Path) -> None:
    p = tmp_path / "s.bin"
    np.arange(100, dtype=np.uint16).tofile(p)
    assert np.array_equal(diets.open_source(f"{p}@0.5:1.0", None), np.arange(50, 100, dtype=np.uint16))
    assert len(diets.open_source("s", str(tmp_path))) == 100
    with pytest.raises(SystemExit, match="src_dir"):
        diets.open_source("s", None)
    with pytest.raises(SystemExit, match="bad source slice"):
        diets.open_source(f"{p}@0.6:0.2", None)


@pytest.fixture(scope="module")
def tokenizer_ready() -> None:
    try:
        diets.tok()
    except Exception as exc:  # no network and no cached tokenizer
        pytest.skip(f"tokenizer unavailable: {exc}")


def _diet_sources(d: Path, nl: int) -> None:
    rng = np.random.default_rng(4)
    d.mkdir()
    for k, nm in enumerate(("hansard", "fiction")):
        a = rng.integers(400 + 100 * k, 4000, 60_000).astype(np.uint16)
        a[::700] = 0                                         # documents of 700 tokens
        a[100::700] = nl
        a[101::700] = nl                                     # one paragraph break per document
        a.tofile(d / f"{nm}.bin")


DIET_ARGS = ["--k", "2", "--sources", "hansard,fiction", "--facts", "10", "--window", "200",
             "--diet_episodes", "5", "--aware_episodes", "6", "--front_episodes", "3", "--heldout", "2",
             "--per_shard", "3", "--workers", "1"]


def test_diets_build_format_and_determinism(tmp_path: Path, tokenizer_ready, monkeypatch) -> None:
    _diet_sources(tmp_path / "tok", diets.newline_id())
    monkeypatch.setenv(diets.SRC_DIR_ENV, str(tmp_path / "tok"))
    diets.main(["--out", str(tmp_path / "a"), *DIET_ARGS])
    diets.main(["--out", str(tmp_path / "b"), *DIET_ARGS])
    _same_tree(tmp_path / "a", tmp_path / "b")
    reg = json.loads((tmp_path / "a" / "registry.json").read_text())
    assert len(reg["strands"]) == 2 and all(len(s) == 10 for s in reg["strands"])
    assert sum(f["split"] == "aware_heldout" for f in reg["strands"][0]) == 2
    keys = [f["key"] for s in reg["strands"] for f in s]
    assert len(set(keys)) == len(keys)
    # diet: one row per strand, the strand's own facts planted in it
    diet = list(iter_episodes(load_episode_shards(tmp_path / "a" / "diet" / "train"), 2, 0, 1, 0, loop=False))
    assert len(diet) == 5
    sents = [[diets.enc(diets.fact_sentence(f)) for f in s] for s in reg["strands"]]
    for ep in diet:
        for k, (ids, tk, ls) in enumerate(ep):
            assert (tk == 0).all() and ls.all() and len(ids) <= 2048
            row = ids.tolist()
            own = sum(any(row[i:i + len(s)] == s for i in range(len(row))) for s in sents[k])
            assert own == 2                                   # --facts_per_window 2
    # aware: the asker restates the opening and carries the only loss, on the value
    shard = tmp_path / "a" / "aware" / "train" / "shard_00000.npz"
    z = _arrays(shard)
    assert z["owner"].dtype == np.int16 and len(z["owner"]) == 3
    for e, ep in enumerate(iter_episodes([shard], 2, 0, 1, 0, loop=False)):
        askers = [k for k, (_, _, ls) in enumerate(ep) if ls.any()]
        assert len(askers) == 1
        ids, tk, ls = ep[askers[0]]
        other = ep[1 - askers[0]]
        assert (other[1] == -1).all() and not other[2].any()
        assert (tk[:len(other[0])] == -1).all() and (tk[len(other[0]):] == 0).all()
        value = diets.tok().decode(ids[ls == 1].tolist())
        assert value.strip().rstrip(".") in diets.VALUES
    # front: every row holds the one window
    for ep in iter_episodes(load_episode_shards(tmp_path / "a" / "front" / "train"), 2, 0, 1, 0, loop=False):
        assert np.array_equal(ep[0][0], ep[1][0]) and (ep[0][1][:256] == -1).all()
    # another seed, another registry; a rebuild into the same --out is refused
    with pytest.raises(SystemExit, match="exists"):
        diets.main(["--out", str(tmp_path / "a"), *DIET_ARGS])
    with pytest.raises(SystemExit, match="differs"):
        diets.main(["--out", str(tmp_path / "a"), *DIET_ARGS, "--seed", "3", "--kinds", "diet"])


def test_diets_refusals(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(diets.SRC_DIR_ENV, raising=False)
    with pytest.raises(SystemExit, match="src_dir"):
        diets.main(["--out", str(tmp_path / "x"), *DIET_ARGS])
    with pytest.raises(SystemExit, match="diet sources"):
        diets.main(["--out", str(tmp_path / "x"), "--k", "3", "--sources", "/a.bin,/b.bin"])
    with pytest.raises(SystemExit, match="insert_at"):
        diets.main(["--out", str(tmp_path / "x"), "--k", "2", "--sources", "/a.bin,/b.bin", "--insert_at", "middle"])
    with pytest.raises(SystemExit, match="--tile"):
        diets.main(["--out", str(tmp_path / "x"), "--k", "2", "--sources", "/a.bin,/b.bin", "--tile"])
