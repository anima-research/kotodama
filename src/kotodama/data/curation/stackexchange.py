"""Read a local Stack Exchange XML snapshot as question threads.

A manifest names the capture date, archive URL and SHA-256 of each extracted file.
The snapshot uses the Stack Exchange preset's sites, score and document filters.
Each site gets a temporary on-disk index of XML offsets. It is discarded when the
site iterator closes. The bodies stay in the input files.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, BinaryIO, ClassVar
from urllib.parse import urlparse
from xml.parsers import expat

from kotodama.data.curation.manifest import content
from kotodama.data.curation.sources import (
    PRESETS,
    RawDoc,
    SourceError,
    SourceSpec,
    doc_id,
    row_passes,
)

logger = logging.getLogger(__name__)
ADAPTER = __name__ + ":read_snapshot"
Row = dict[str, str]


@dataclass(frozen=True)
class Snapshot:
    path: Path
    captured: date
    url: str
    comments: bool
    files: dict[str, str]
    sha256: str

    def member(self, site: str, kind: str) -> tuple[Path, str]:
        name = f"{site}/{kind}.xml"
        path = (self.path.parent / name).resolve()
        digest = self.files.get(name)
        if (
            not path.is_relative_to(self.path.parent)
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise SourceError(f"Expected an extracted file and SHA-256 for {name} under the snapshot root")
        return path, digest


def _snapshot(path: Path) -> Snapshot:
    path = path.resolve()
    raw = path.read_bytes()
    try:
        m = json.loads(raw)
        if (
            not isinstance(m, dict)
            or set(m) != {"date", "url", "comments", "files"}
            or not isinstance(m["files"], dict)
        ):
            raise ValueError("expected date, url, comments and files")
        day = date.fromisoformat(m["date"])
        if not isinstance(m["url"], str):
            raise TypeError("expected a public archive URL")
        url = urlparse(m["url"])
        if (
            day.isoformat() != m["date"]
            or type(m["comments"]) is not bool
            or url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("use an ISO date, a public archive URL and a boolean comments option")
    except (KeyError, TypeError, ValueError) as exc:
        raise SourceError(f"Invalid Stack Exchange snapshot manifest {path}: {exc}") from exc
    return Snapshot(path, day, m["url"], m["comments"], m["files"], hashlib.sha256(raw).hexdigest())


def snapshot_spec(
    manifest: Path, *, sites: tuple[str, ...] | None = None, drop_invalid_threads: bool = False
) -> SourceSpec:
    """Select an extracted snapshot with the filters and sites of the existing preset."""
    base = PRESETS["stackexchange"]
    info = _snapshot(manifest)
    selected = base.configs if sites is None else sites
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(base.configs):
        raise SourceError("Select distinct sites from the Stack Exchange preset")
    return base.with_overrides(
        adapter=ADAPTER,
        dataset=str(info.path),
        configs=selected,
        options={
            "snapshot_sha256": info.sha256,
            "snapshot_date": info.captured.isoformat(),
            "archive": info.url,
            "comments": info.comments,
            **({"drop_invalid_threads": True} if drop_invalid_threads else {}),
        },
    )


def _plan(spec: SourceSpec) -> Snapshot:
    base = PRESETS["stackexchange"]
    if not spec.dataset or spec.adapter != ADAPTER:
        raise SourceError("Use the Stack Exchange snapshot adapter with its manifest")
    if type(spec.options.get("drop_invalid_threads", False)) is not bool:
        raise SourceError("drop_invalid_threads needs a boolean")
    info = _snapshot(Path(spec.dataset))
    if (
        info.sha256 != spec.options.get("snapshot_sha256")
        or spec.options.get("comments") is not info.comments
        or spec.options.get("archive") != info.url
        or spec.options.get("snapshot_date") != info.captured.isoformat()
    ):
        raise SourceError("Stack Exchange snapshot differs from the selected manifest")
    if (
        spec.source_class != base.source_class
        or spec.text_field != base.text_field
        or spec.format != base.format
        or spec.row_min != base.row_min
        or spec.row_equals
        or spec.min_chars < base.min_chars
        or spec.group_by
        or spec.repairs
        or spec.data_files
        or spec.meta_fields
        or spec.subset_field
        or spec.split != base.split
        or len(spec.configs) != len(set(spec.configs))
        or not set(spec.configs) <= set(base.configs)
    ):
        raise SourceError("Snapshot needs the preset's sites, document class, thread format and filters")
    return info


FileIdentity = tuple[int, int, int, int, int]


def _identity(p: Path) -> FileIdentity:
    try:
        stat = p.stat()
    except FileNotFoundError as exc:
        raise SourceError(f"Snapshot file missing or changed: {p}") from exc
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass(frozen=True)
class SnapshotInputs:
    """Keep the verified files stable through publication, including a capped or parallel ingest."""

    digests: dict[str, str]
    identities: dict[Path, FileIdentity]

    def verify(self) -> None:
        for path, original in self.identities.items():
            if _identity(path) != original:
                raise SourceError(f"Snapshot changed during ingest: {path}")


def snapshot_inputs(spec: SourceSpec, out: Path) -> SnapshotInputs:
    """Validate the extracted bytes before reusing chunks or replacing a prior ingest."""
    info = _plan(spec)
    if out.resolve().is_relative_to(info.path.parent):
        raise SourceError("Keep ingestion output outside the snapshot root")
    expected_files = {info.path: info.sha256}
    for site in spec.configs:
        assert site is not None
        for kind in ("Posts", "Comments") if info.comments else ("Posts",):
            _, expected = info.member(site, kind)
            expected_files[info.path.parent / site / f"{kind}.xml"] = expected
    receipt = SnapshotInputs(
        {str(p): v for p, v in expected_files.items()}, {p: _identity(p) for p in expected_files}
    )
    for path, expected in expected_files.items():
        if not path.is_file() or content(path) != expected:
            raise SourceError(f"Snapshot file missing or changed: {path}")
    receipt.verify()
    return receipt


class _InvalidThread(SourceError):
    """A local content error. Structural and input verification failures always stop the ingest."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = "snapshot_" + reason


@dataclass(frozen=True, kw_only=True)
class RejectedThread(RawDoc):
    """One empty record so the raw limit and the rejection counter cover the same set of threads."""

    reason: str


def _fence(text: str, minimum: int) -> str:
    longest = max((len(x) for x in re.findall(r"`+", text)), default=0)
    return "`" * max(minimum, longest + 1)


class _Markdown(HTMLParser):
    """Render prose and preserve literal text, including indentation, inside pre and code."""

    blocks: ClassVar[set[str]] = {"p", "div", "blockquote", "ol", "ul", "table", "tr"}
    inline: ClassVar[dict[str, str]] = {"strong": "**", "b": "**", "em": "*", "i": "*", "del": "~~", "s": "~~"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.literal: str | None = None
        self.code: list[str] = []
        self.links: list[str] = []
        self.quotes: list[int] = []

    def _boundary(self) -> None:
        if self.parts and not self.parts[-1].endswith("\n\n"):
            self.parts.append("\n\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if self.literal:
            if tag == "br":
                self.code.append("\n")
            return
        if tag in ("pre", "code"):
            self.literal = tag
        elif tag in self.inline:
            self.parts.append(self.inline[tag])
        elif tag == "a":
            self.links.append(a.get("href") or "")
            self.parts.append("[")
        elif tag == "img":
            self.parts.append(f"![{a.get('alt') or ''}]({a.get('src') or ''})")
        elif tag == "br":
            self.parts.append("\n")
        elif tag == "hr":
            self.parts.append("\n\n---\n\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif re.fullmatch("h[1-6]", tag):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in self.blocks:
            self._boundary()
            if tag == "blockquote":
                self.quotes.append(len(self.parts))
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if self.literal:
            if tag == self.literal:
                text = "".join(self.code)
                marker = _fence(text, 3 if tag == "pre" else 1)
                if tag == "pre":
                    if not text.endswith("\n"):
                        text += "\n"
                    self._boundary()
                    self.parts.extend((marker, "\n", text, marker, "\n\n"))
                else:
                    pad = " " if text.startswith("`") or text.endswith("`") else ""
                    self.parts.extend((marker, pad, text, pad, marker))
                self.code.clear()
                self.literal = None
        elif tag in self.inline:
            self.parts.append(self.inline[tag])
        elif tag == "a" and self.links:
            self.parts.append(f"]({self.links.pop()})")
        elif tag == "blockquote" and self.quotes:
            start = self.quotes.pop()
            block = "".join(self.parts[start:]).strip("\n")
            self.parts[start:] = ["\n".join("> " + line if line else ">" for line in block.split("\n")), "\n\n"]
        elif tag in self.blocks or re.fullmatch("h[1-6]", tag):
            self._boundary()

    def handle_data(self, data: str) -> None:
        if self.literal:
            self.code.append(data)
        elif data.strip() or (self.parts and not self.parts[-1].endswith("\n")):
            self.parts.append(re.sub(r"\s+", " ", data))


def markdown(text: str) -> str:
    parser = _Markdown()
    parser.feed(text)
    parser.close()
    if parser.literal or parser.quotes:
        raise _InvalidThread("markup", "Unclosed code span or quotation in a snapshot post")
    return "".join(parser.parts).strip()


def _positive(attrs: Row, key: str) -> int:
    number = attrs.get(key, "")
    if not re.fullmatch("[1-9][0-9]{0,18}", number) or int(number) > 2**63 - 1:
        raise SourceError(f"Invalid {key} in a snapshot row")
    return int(number)


def _date(value: str) -> date:
    try:
        when = datetime.fromisoformat(value)
        if when.tzinfo is not None:
            when = when.astimezone(UTC)
        return when.date()
    except ValueError as exc:
        raise SourceError("Invalid snapshot timestamp") from exc


def _offsets(src: BinaryIO, kind: str, digest: str, captured: date) -> Iterator[tuple[int, int, int, int]]:
    """Stream an XML table. Each index entry refers to one flat row's extent in the original UTF-8 bytes."""
    parser = expat.ParserCreate(encoding="UTF-8")
    depth = 0
    start = -1
    records: list[tuple[int, int, int, int]] = []
    selected: tuple[int, int] | None = None

    def reject(*args: Any) -> None:
        raise SourceError("A snapshot cannot include a document type or entity declarations")

    def enter(name: str, attrs: Row) -> None:
        nonlocal depth, start, selected
        depth += 1
        if depth == 1 and name == kind.lower():
            return
        if depth != 2 or name != "row":
            raise SourceError(f"Expected a {kind} table with flat rows")
        start = parser.CurrentByteIndex
        selected = None
        row_id = _positive(attrs, "Id")
        for stamp in (
            "CreationDate",
            "LastEditDate",
            "LastActivityDate",
            "CommunityOwnedDate",
            "ClosedDate",
            "DeletionDate",
        ):
            if (stamp == "CreationDate" or stamp in attrs) and _date(attrs.get(stamp, "")) > captured:
                raise SourceError(f"{kind} row {row_id} falls after the snapshot date")
        if kind == "Comments":
            selected = row_id, _positive(attrs, "PostId")
        elif _positive(attrs, "PostTypeId") in (1, 2):
            if not re.fullmatch(r"-?\d+", attrs.get("Score", "")):
                raise SourceError(f"Missing or invalid post score at row {row_id}")
            selected = row_id, 0 if attrs["PostTypeId"] == "1" else _positive(attrs, "ParentId")

    def leave(name: str) -> None:
        nonlocal depth
        if depth == 2 and selected:
            records.append((*selected, start, parser.CurrentByteIndex - start))
        depth -= 1

    parser.StartDoctypeDeclHandler = reject
    parser.EntityDeclHandler = reject
    parser.StartElementHandler = enter
    parser.EndElementHandler = leave
    checksum = hashlib.sha256()
    try:
        while raw := src.read(1024 * 1024):
            checksum.update(raw)
            parser.Parse(raw, False)
            yield from records
            records.clear()
        parser.Parse(b"", True)
        yield from records
    except expat.ExpatError as exc:
        raise SourceError(f"Invalid {kind} XML near line {parser.ErrorLineNumber}") from exc
    if checksum.hexdigest() != digest:
        raise SourceError(f"{kind} bytes differ from the snapshot manifest")


def _row(src: BinaryIO, start: int, length: int) -> Row:
    src.seek(start)
    raw = src.read(length)
    if len(raw) != length:
        raise SourceError("Short read in a snapshot file")
    # The end callback points to the closing tag for an expanded element and just after a self-closing tag.
    if not raw.rstrip().endswith(b"/>"):
        raw += b"</row>"
    return ET.fromstring(raw).attrib


def _author(row: Row, kind: str) -> tuple[str | None, str | None]:
    prefix = "User" if kind == "comment" else "OwnerUser"
    user = row.get(prefix + "Id")
    if user is not None and not re.fullmatch(r"-?\d+", user):
        raise _InvalidThread("author", "Invalid snapshot author id")
    display = row.get("UserDisplayName" if kind == "comment" else "OwnerDisplayName")
    return user, display


def _thread(
    spec: SourceSpec, site: str, info: Snapshot, question: Row, answers: list[Row], comments: dict[str, list[Row]]
) -> RawDoc:
    """Anonymize authors within a thread. Attribution and record links stay in metadata."""
    authors: dict[tuple[Any, ...], str] = {}
    by_post: dict[tuple[str, str], str] = {}
    attribution = []
    qid = question["Id"]
    accepted = question.get("AcceptedAnswerId")

    def record(row: Row, kind: str) -> None:
        field = "Text" if kind == "comment" else "Body"
        if not row.get(field, "").strip():
            raise _InvalidThread("comment" if kind == "comment" else "post", f"Missing {field} on {kind} {row['Id']}")
        uid, display = _author(row, kind)
        key = ("user", uid) if uid else ("display", display) if display else ("deleted", kind, row["Id"])
        label = authors.setdefault(key, f"username_{len(authors)}")
        cid = row["Id"]
        by_post[kind, cid] = label
        if kind == "comment":
            url = f"https://{site}/questions/{qid}#comment{cid}_{row['PostId']}"
        elif kind == "answer":
            url = f"https://{site}/a/{cid}"
        else:
            url = f"https://{site}/questions/{cid}"
        license_id = row.get("ContentLicense", "").strip()
        if not re.fullmatch(r"CC BY-SA (?:2\.5|3\.0|4\.0)", license_id):
            raise _InvalidThread("license", f"Missing or unsupported ContentLicense on {kind} {cid}")
        attribution.append(
            {
                "id": cid,
                "kind": kind,
                "url": url,
                "license": license_id,
                "label": label,
                "user_id": uid,
                "display_name": display,
                "created": row["CreationDate"],
                "last_edit": row.get("LastEditDate"),
                "editor_id": row.get("LastEditorUserId"),
                "editor_display_name": row.get("LastEditorDisplayName"),
                "parent": row.get("PostId", row.get("ParentId")),
            }
        )

    # Assign identifiers before sorting by acceptance and score, keeping repeated authors linked.
    for post in (question, *answers):
        record(post, "question" if post is question else "answer")
        for comment in comments[post["Id"]]:
            record(comment, "comment")

    def notes(post: Row) -> str:
        body = comments[post["Id"]]
        if not body:
            return ""
        prefix = "> **Comments:**"
        lines = [f"> **{by_post['comment', c['Id']]}**: {c['Text']}" for c in body]
        return prefix + "\n" + "\n".join(lines)

    def describe(post: Row, kind: str) -> str:
        return f"{by_post[kind, post['Id']]} on {_date(post['CreationDate']).isoformat()}"

    title = question.get("Title", "").strip()
    if not title or not question.get("Body"):
        raise _InvalidThread("post", f"Incomplete question {qid}")
    tags = question.get("Tags", "")
    terms = re.findall(r"<([^<>]+)>", tags) if "<" in tags else [s for s in tags.split("|") if s]
    parts = [
        f"# {title}",
        f"(Asked by: {describe(question, 'question')})",
        markdown(question["Body"]),
        "**Tags:** " + ", ".join(terms) if terms else "",
        notes(question),
        "---",
        f"## {len(answers)} answers",
    ]
    ordered = sorted(answers, key=lambda r: (r["Id"] != accepted, -int(r["Score"]), int(r["Id"])))
    for i, a in enumerate(ordered):
        if i:
            parts.append("---")
        header = f"### Answer by {describe(a, 'answer')}. Score: {int(a['Score'])}"
        if a["Id"] == accepted:
            header += " | Accepted answer"
        parts.extend((header, markdown(a["Body"]), notes(a)))
    return RawDoc(
        "\n\n".join(p for p in parts if p),
        {
            "doc_id": doc_id(spec.name, site, int(qid)),
            "subset": site,
            "thread_id": qid,
            "snapshot_date": info.captured.isoformat(),
            "archive": info.url,
            "snapshot_sha256": info.sha256,
            "comments_included": info.comments,
            "question_score": int(question["Score"]),
            "answer_order": [a["Id"] for a in ordered],
            "accepted_answer_id": accepted,
            "attribution": attribution,
            "transformation": "HTML to Markdown, per-thread author labels, accepted then score order",
        },
    )


def _site(spec: SourceSpec, site: str, info: Snapshot) -> Iterator[RawDoc]:
    """Index one site at a time, including answers stored before their questions."""
    from contextlib import ExitStack

    with ExitStack() as stack:
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="stackexchange-")))
        db = stack.enter_context(closing(sqlite3.connect(folder / "rows.sqlite")))
        sources = {}
        before = {}
        for kind in ("Posts", "Comments") if info.comments else ("Posts",):
            src, digest = info.member(site, kind)
            before[src] = _identity(src)
            handle = stack.enter_context(src.open("rb"))
            sources[kind] = handle
            db.execute(f"CREATE TABLE {kind} (id INTEGER PRIMARY KEY, parent INTEGER, start INTEGER, length INTEGER)")
            db.execute(f"CREATE INDEX {kind}_thread ON {kind}(parent)")
            initial = db.total_changes
            try:
                db.executemany(f"INSERT INTO {kind} VALUES (?,?,?,?)", _offsets(handle, kind, digest, info.captured))
                db.commit()
            except sqlite3.IntegrityError as exc:
                raise SourceError(f"Duplicate id in {site}/{kind}") from exc
            logger.info("%s indexed %d %s rows", site, db.total_changes - initial, kind)
            if kind == "Posts" and not db.execute("SELECT 1 FROM Posts WHERE parent=0 LIMIT 1").fetchone():
                raise SourceError(f"Snapshot site {site} has no questions")
            if before[src] != _identity(src):
                raise SourceError(f"Snapshot changed during indexing: {src}")

        def members(kind: str, parent: str | int) -> Iterator[Row]:
            if kind not in sources:
                return
            for start, n in db.execute(f"SELECT start,length FROM {kind} WHERE parent=? ORDER BY id", (parent,)):
                yield _row(sources[kind], start, n)

        for q in members("Posts", 0):
            if not row_passes({"Score": int(q["Score"])}, spec):
                continue
            replies = list(members("Posts", q["Id"]))
            comments = {r["Id"]: list(members("Comments", r["Id"])) for r in (q, *replies)}
            try:
                doc = _thread(spec, site, info, q, replies, comments)
            except _InvalidThread as exc:
                if not spec.options.get("drop_invalid_threads", False):
                    raise
                doc = RejectedThread("", reason=exc.reason)
            yield doc
        if any(_identity(p) != identity for p, identity in before.items()):
            raise SourceError("Snapshot changed during thread assembly")


def read_snapshot(spec: SourceSpec) -> Iterator[RawDoc]:
    """Ingest extracted Posts.xml and optional Comments.xml through the Stack Exchange preset."""
    info = _plan(spec)
    for site in spec.configs:
        assert site is not None
        logger.info("Reading %s from snapshot %s", site, info.captured)
        yield from _site(spec, site, info)
