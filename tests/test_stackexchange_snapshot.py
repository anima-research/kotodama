"""A local Stack Exchange snapshot is a backend for the existing thread preset."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest

from kotodama.data.curation import ingest as api
from kotodama.data.curation.chunks import discover_chunks, iter_records
from kotodama.data.curation.manifest import content
from kotodama.data.curation.sources import PRESETS, SourceError, iter_docs
from kotodama.data.curation.stackexchange import markdown, snapshot_spec

SITE = "stackoverflow.com"
DAY = "2022-08-31"
LICENSE = "CC BY-SA 4.0"
SOURCE = "https://example.org/older-collection"
CODE = "def check(x):\n\tif x < 5:\n\t    return x & 3\n    #  keep  columns\n"


def _post(i, owner, text, score=2, parent=None, **extra):
    fields = {
        "Id": str(i),
        "OwnerUserId": str(owner),
        "Score": str(score),
        "CreationDate": DAY + "T01:02:03.999",
        "ContentLicense": LICENSE,
        "PostTypeId": "2" if parent is not None else "1",
        "Body": text,
    }
    if parent is None:
        fields.update(Title="Which branches produce a result?", Tags="<python><control-flow>")
    else:
        fields.update(ParentId=str(parent))
    return fields | extra


def _table(out, rows):
    root = ET.Element(out.stem.lower())
    for fields in rows:
        ET.SubElement(root, "row", fields)
    out.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))


def _pin(root, comments=True):
    inputs = sorted(root.glob("*/*.xml"))
    manifest = {
        "date": DAY,
        "url": SOURCE,
        "comments": comments,
        "files": {p.relative_to(root).as_posix(): content(p) for p in inputs},
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _fixture(tmp_path, comments=True):
    root = tmp_path / "snapshot"
    site = root / SITE
    site.mkdir(parents=True)
    # Responses can come before the question. Acceptance takes priority over votes.
    rows = [
        _post(8, 10, "<p>First regular reply. Look at the <code>x &lt; 5</code> check.</p>", score=10, parent=7),
        _post(
            7,
            7,
            "<p>Why is this value missing? My table records the following cases.</p>"
            "<pre><code>def check(x):\n\tif x &lt; 5:\n\t    return x &amp; 3\n    #  keep  columns\n</code></pre>"
            "<p>Please explain the <strong>last</strong> case for naïve readers.</p>",
            AcceptedAnswerId="10",
            LastEditorUserId="23",
            LastEditDate=DAY + "T02:03:04",
        ),
        _post(9, 11, "<p>Second regular reply. The initial comparison is important.</p>", score=3, parent=7),
        _post(
            10,
            7,
            "<p>Accepted despite a lower score. The function falls through for larger inputs.</p>",
            score=-1,
            parent=7,
        ),
        _post(12, 8, "<p>This question fails the score filter.</p>" * 20, score=0),
        _post(13, 32, "<p>Short question.</p>", score=1),
        _post(14, 23, "<p>Missing parent.</p>", parent=4545),
    ]
    _table(site / "Posts.xml", rows)
    if comments:
        _table(
            site / "Comments.xml",
            [
                {
                    "Id": "100",
                    "PostId": "7",
                    "UserId": "10",
                    "Text": "Try six.",
                    "CreationDate": DAY,
                    "ContentLicense": LICENSE,
                },
                {
                    "Id": "102",
                    "PostId": "10",
                    "UserId": "7",
                    "Text": "That makes sense.",
                    "CreationDate": DAY,
                    "ContentLicense": LICENSE,
                },
            ],
        )
    return _pin(root, comments)


def _selected(path):
    return snapshot_spec(path, sites=(SITE,))


def test_real_ingest_preserves_thread_shape_filters_code_and_credit(tmp_path):
    manifest = _fixture(tmp_path)
    out = tmp_path / "cleaned"
    before = PRESETS["stackexchange"]
    recipe = _selected(manifest)
    assert recipe.row_min == before.row_min and recipe.min_chars == before.min_chars == 300
    assert recipe.source_class == before.source_class and recipe.scrub_pii == before.scrub_pii
    args = [
        "--preset",
        "stackexchange",
        "--snapshot_manifest",
        str(manifest),
        "--config",
        SITE,
        "--workers",
        "0",
        "--out_dir",
        str(out),
    ]
    assert api.main(args) == 0
    stats = api.IngestStats.load(out / "stackexchange.stats.json")
    assert (stats.docs_in, stats.kept, stats.dropped) == (2, 1, 1)
    assert stats.drop_reasons == {"length": 1}
    (chunk,) = discover_chunks(out)["stackexchange"]
    (doc,) = iter_records(chunk)
    text, meta = doc.text, doc.meta
    assert text.startswith(f"# Which branches produce a result?\n\n(Asked by: username_0 on {DAY})")
    assert "```\n" + CODE + "```" in text
    assert "`x < 5`" in text and "**last**" in text and "naïve" in text
    assert "**Tags:** python, control-flow" in text
    assert "## 3 answers" in text
    assert text.index("Accepted despite") < text.index("First regular") < text.index("Second regular")
    assert f"### Answer by username_0 on {DAY}. Score: -1 | Accepted answer" in text
    assert "> **username_1**: Try six." in text
    assert "> **username_0**: That makes sense." in text
    assert "Missing parent" not in text and "score filter" not in text
    assert meta["snapshot_date"] == DAY and meta["archive"] == SOURCE
    assert meta["answer_order"] == ["10", "8", "9"] and meta["comments_included"]
    assert meta["subset"] == SITE and meta["thread_id"] == "7" and meta["source"] == "stackexchange"
    credits = {r["id"]: r for r in meta["attribution"]}
    assert len(credits) == 6 and all(c["license"] == LICENSE for c in credits.values())
    assert credits["7"]["editor_id"] == "23" and credits["100"]["user_id"] == "10"
    assert credits["100"]["label"] == credits["8"]["label"]
    assert credits["10"]["url"] == f"https://{SITE}/a/10"
    assert credits["102"]["url"].endswith("#comment102_10")
    assert api.main(args) == 0 and PRESETS["stackexchange"] == before and before.adapter == "hf"


def test_explicit_posts_only_and_expanded_xml_rows(tmp_path):
    manifest = _fixture(tmp_path, comments=False)
    path = manifest.parent / SITE / "Posts.xml"
    path.write_bytes(path.read_bytes().replace(b" />", b"></row>"))
    result = list(iter_docs(_selected(_pin(manifest.parent, False))))
    assert len(result) == 2 and result[0].meta["comments_included"] is False
    assert "Comments:" not in result[0].text and "## 0 answers" in result[1].text
    assert len(result[0].meta["attribution"]) == 4


def test_changed_local_bytes_refuse_reuse_and_force_before_publishing(tmp_path):
    manifest = _fixture(tmp_path)
    settings = _selected(manifest)
    out = tmp_path / "cleaned"
    api.ingest(settings, out, workers=0)
    prior = {f.name: content(f) for f in out.iterdir() if f.is_file()}
    (manifest.parent / SITE / "Posts.xml").write_bytes(b"<posts/>")
    for force in (False, True):
        with pytest.raises(SourceError, match="missing or changed"):
            api.ingest(settings, out, workers=0, force=force)
        assert prior == {f.name: content(f) for f in out.iterdir() if f.is_file()}
    with pytest.raises(SourceError, match="manifest"):
        list(iter_docs(settings))


def test_repin_and_preset_controls(tmp_path):
    manifest = _fixture(tmp_path)
    before = _selected(manifest)
    obj = json.loads(manifest.read_bytes())
    obj["comments"] = False
    manifest.write_text(json.dumps(obj))
    with pytest.raises(SourceError, match="differs"):
        list(iter_docs(before))
    with pytest.raises(SourceError, match="sites"):
        snapshot_spec(manifest, sites=("missing.example.org",))
    with pytest.raises(SourceError, match="sites"):
        snapshot_spec(manifest, sites=(SITE, SITE))
    with pytest.raises(SourceError, match="filter"):
        list(iter_docs(_selected(manifest).with_overrides(min_chars=1)))
    out = str(tmp_path / "cleaned")
    assert api.main(["--preset", "stack_v1", "--snapshot_manifest", str(manifest), "--out_dir", out]) == 2


@pytest.mark.parametrize(
    "field", ["CreationDate", "LastEditDate", "LastActivityDate", "ClosedDate", "DeletionDate", "CommunityOwnedDate"]
)
def test_snapshot_dates_bind_even_on_filtered_rows(tmp_path, field):
    manifest = _fixture(tmp_path)
    _table(manifest.parent / SITE / "Posts.xml", [_post(8, 9, "<p>Updated.</p>", score=0, **{field: "2025-04-21"})])
    with pytest.raises(SourceError, match="snapshot date"):
        list(iter_docs(_selected(_pin(manifest.parent))))


@pytest.mark.parametrize("bad", ["duplicate", "type", "score", "license", "comment", "doctype", "root", "missing"])
def test_incomplete_or_inconsistent_tables_fail_closed(tmp_path, bad):
    manifest = _fixture(tmp_path)
    site = manifest.parent / SITE
    f = site / "Posts.xml"
    q = _post(3, 4, "<p>This is one question.</p>")
    if bad == "duplicate":
        _table(f, [q, q])
    if bad == "type":
        _table(f, [{k: v for k, v in q.items() if k != "PostTypeId"}])
    if bad == "score":
        _table(f, [{k: v for k, v in q.items() if k != "Score"}])
    if bad == "license":
        _table(f, [{k: v for k, v in q.items() if k != "ContentLicense"}])
    if bad == "comment":
        _table(site / "Comments.xml", [{"Id": "1", "PostId": "7", "CreationDate": "2024-01-01"}])
    if bad == "doctype":
        f.write_text("<!DOCTYPE posts><posts/>")
    if bad == "root":
        f.write_text("<other/>")
    if bad == "missing":
        (site / "Comments.xml").unlink()
    with pytest.raises(SourceError):
        list(iter_docs(_selected(_pin(manifest.parent))))


def test_code_markers_and_escaped_html():
    assert markdown("<p>Read <em>this</em> <a href='https://example.org'>source</a>.</p>") == (
        "Read *this* [source](https://example.org)."
    )
    assert markdown("<pre><code>  x = '```'\n\t&lt;tag&gt;</code></pre>") == "````\n  x = '```'\n\t<tag>\n````"
    assert markdown("<pre><code>&amp;lt;</code></pre>") == "```\n&lt;\n```"
    with pytest.raises(SourceError, match="Unclosed"):
        markdown("<pre><code>bad")


def test_raw_cap_does_not_open_an_extra_document(tmp_path):
    def stream():
        yield 1
        raise AssertionError("read past the cap")

    assert list(api._take(stream(), 1)) == [1]
    manifest = _fixture(tmp_path, comments=False)
    q = _post(7, 1, "<p>A complete question.</p>")
    bad = _post(8, 1, "<p>Other question.</p>", ContentLicense="")
    _table(manifest.parent / SITE / "Posts.xml", [q, bad])
    recipe = _selected(_pin(manifest.parent, False))
    result = api.ingest(recipe.with_overrides(max_docs=1), tmp_path / "clean", workers=0)
    assert result.docs_in == 1
    with pytest.raises(SourceError, match="ContentLicense"):
        api.ingest(recipe, tmp_path / "full", workers=0)


@pytest.mark.parametrize("what", ["Posts.xml", "Comments.xml", "manifest.json"])
def test_input_change_while_processing_a_capped_snapshot_blocks_publish(tmp_path, monkeypatch, what):
    manifest = _fixture(tmp_path)
    out = tmp_path / "cleaned"
    target = manifest if what == "manifest.json" else manifest.parent / SITE / what
    recipe = _selected(manifest).with_overrides(max_docs=1)
    run = api.process_batch

    def changing(*args, **kwargs):
        import os

        st = target.stat()
        raw = target.read_bytes()
        target.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
        return run(*args, **kwargs)

    monkeypatch.setattr(api, "process_batch", changing)
    with pytest.raises(SourceError, match="changed"):
        api.ingest(recipe, out, workers=0)
    assert not (out / "stackexchange.stats.json").exists()


@pytest.mark.parametrize(
    "change", [{"ContentLicense": " "}, {"ContentLicense": "unknown"}, {"PostTypeId": "wrong"}, {"PostTypeId": "0"}]
)
def test_invalid_license_or_post_type(tmp_path, change):
    manifest = _fixture(tmp_path)
    _table(manifest.parent / SITE / "Posts.xml", [_post(3, 1, "<p>A complete question.</p>") | change])
    with pytest.raises(SourceError):
        list(iter_docs(_selected(_pin(manifest.parent))))


@pytest.mark.parametrize("rows", [[], [_post(9, 7, "<p>A reply.</p>", parent=42)]])
def test_snapshot_needs_a_question(tmp_path, rows):
    manifest = _fixture(tmp_path)
    _table(manifest.parent / SITE / "Posts.xml", rows)
    with pytest.raises(SourceError, match="no questions"):
        list(iter_docs(_selected(_pin(manifest.parent))))


def test_inline_code_newline_and_quoted_blocks():
    assert markdown("<p><code>red</code>\n<code>blue</code></p>") == "`red` `blue`"
    quoted = markdown(
        "<blockquote><p>The <em>inner</em> question</p><pre><code>\tx\n  y</code></pre>"
        "<blockquote><p>Why?</p></blockquote></blockquote>\n<p>The answer</p>"
    )
    assert quoted.startswith("> The *inner* question\n") and quoted.endswith("> > Why?\n\nThe answer")
    assert "> \tx\n>   y\n> ```" in quoted
    assert all(line.startswith(">") for line in quoted.split("\n\nThe answer")[0].splitlines())


def test_thread_metadata_survives_dedup_but_never_becomes_training_text(tmp_path):
    import numpy as np
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    from kotodama.data.curation.dedup import dedup
    from kotodama.data.curation.tokenize import tokenize_dir

    raw, kept, dest = (tmp_path / p for p in ("raw", "kept", "tokens"))
    api.ingest(_selected(_fixture(tmp_path)), raw, workers=0, docs_per_chunk=1)
    dedup(raw, kept, mode="exact", workers=0)
    (thread,) = [r for path in discover_chunks(kept)["stackexchange"] for r in iter_records(path)]
    assert len(thread.meta["attribution"]) == 6
    assert SOURCE not in thread.text and LICENSE not in thread.text
    vocab = {word: i for i, word in enumerate(["[END]", "[UNK]", *sorted(set(thread.text.split()))])}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[END]", unk_token="[UNK]")
    tokenize_dir(kept, dest, tok, workers=0)
    ids = np.fromfile(dest / "stackexchange.bin", dtype=np.uint16)
    assert ids.tolist() == [vocab[word] for word in thread.text.split()] + [tok.eos_token_id]


@pytest.mark.parametrize(
    "defect, reason",
    [
        ("missing_license", "license"),
        ("unclosed", "markup"),
        ("missing_body", "post"),
        ("author", "author"),
        ("bad_comment", "comment"),
        ("comment_license", "license"),
    ],
)
def test_unreadable_thread_counted_once_as_an_indivisible_unit(tmp_path, defect, reason):
    root = _fixture(tmp_path).parent
    question = _post(1, 1, "Exclude the parent if an answer or comment is unusable. " * 9)
    answer = _post(2, 2, "<p>An answer.</p>", parent=1)
    other = _post(4, 1, "<p>Keep the separate question about a different meaning in a new sentence. </p>" * 7)
    note = {
        "Id": "1",
        "PostId": "2",
        "UserId": "1",
        "Text": "A comment.",
        "CreationDate": DAY,
        "ContentLicense": LICENSE,
    }
    if defect == "missing_license":
        answer.pop("ContentLicense")
    elif defect == "unclosed":
        answer["Body"] = "<p><code>incomplete"
    elif defect == "missing_body":
        answer.pop("Body")
    elif defect == "author":
        question["OwnerUserId"] = "invalid"
    elif defect == "bad_comment":
        note.pop("Text")
    elif defect == "comment_license":
        note.pop("ContentLicense")
    _table(root / SITE / "Posts.xml", [question, answer, other])
    _table(root / SITE / "Comments.xml", [note])
    path = _pin(root)
    with pytest.raises(SourceError):
        api.ingest(_selected(path), tmp_path / "strict", workers=0)
    selected = snapshot_spec(path, sites=(SITE,), drop_invalid_threads=True)
    out = tmp_path / "counted"
    stats = api.ingest(selected, out, workers=0, docs_per_chunk=1)
    assert (stats.docs_in, stats.kept, stats.dropped) == (2, 1, 1)
    assert stats.drop_reasons == {"snapshot_" + reason: 1}
    (doc,) = [r for f in discover_chunks(out)["stackexchange"] for r in iter_records(f)]
    assert doc.meta["thread_id"] == "4"
    assert "Exclude the parent" not in doc.text
    assert all(x["id"] == "4" for x in doc.meta["attribution"])
    with pytest.raises(ValueError, match="inputs"):
        api.ingest(_selected(path), out, workers=0, docs_per_chunk=1)


@pytest.mark.parametrize("fault", ["duplicate", "date", "identity", "empty"])
def test_thread_mode_still_rejects_structural_errors(tmp_path, fault):
    root = _fixture(tmp_path).parent
    q = _post(7, 1, "<p>Some text.</p>")
    if fault == "date":
        q["LastEditDate"] = "2025-01-01"
    _table(root / SITE / "Posts.xml", [] if fault == "empty" else [q, q] if fault == "duplicate" else [q])
    spec = snapshot_spec(_pin(root), sites=(SITE,), drop_invalid_threads=True)
    if fault == "identity":
        _table(root / SITE / "Posts.xml", [q, _post(5, 2, "<p>A second question.</p>")])
    with pytest.raises(SourceError):
        api.ingest(spec, tmp_path / "out", workers=0)
    assert not (tmp_path / "out" / "stackexchange.stats.json").exists()


def test_thread_mode_cli_is_snapshot_specific_and_cap_counts_drops(tmp_path):
    path = _fixture(tmp_path)
    q = _post(7, 1, "<p>Broken thread.</p>", ContentLicense=" ")
    _table(path.parent / SITE / "Posts.xml", [q, _post(8, 1, "<p>Later question.</p>")])
    out = tmp_path / "out"
    flags = ["--drop_invalid_threads", "--max_docs", "1", "--workers", "0", "--out_dir", str(out)]
    assert api.main(["--preset", "stackexchange", *flags]) == 2
    assert (
        api.main(
            ["--preset", "stackexchange", "--snapshot_manifest", str(_pin(path.parent)), "--config", SITE, *flags]
        )
        == 0
    )
    stats = api.IngestStats.load(out / "stackexchange.stats.json")
    assert (stats.docs_in, stats.dropped, stats.kept) == (1, 1, 0)
    assert stats.drop_reasons == {"snapshot_license": 1}
