"""Universal document cleaning: Unicode normalization, whitespace, PII scrubbing, length.

Every source passes through ``clean_document`` before the quality filters in
``kotodama.data.curation.filters``. The per-character work runs in C: control
characters are stripped with ``str.translate`` over a lazily filled codepoint
table, so a corpus of terabytes costs one Unicode-category lookup per distinct
codepoint rather than one per character.

PII becomes lowercase bracket placeholders (``[email]``, ``[phone]``, ``[ssn]``,
``[ip]``). Angle-bracket forms would read as HTML pseudo-tags to the tag metrics
and train as markup.
"""

from __future__ import annotations

import re
import unicodedata

# Opt-in PII scrubbing (clean_document(scrub=True), a source's scrub_pii): every pattern is anchored against the
# false positives it once had on technical text, each pinned by a test.
# e-mail: not a git or ssh remote (user@host:path, ssh user@host), not a file name with a density suffix (logo@2x.png).
EMAIL_RE = re.compile(
    r"(?<![\w.%+/-])(?<!ssh )[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(?!(?:png|jpe?g|gif|svg|webp|ico|pdf|js|css|py)\b)"
    r"[A-Za-z]{2,}\b(?!:)")
# phone: three groups with separators inside one line (bare digit runs such as 3.1415926535, Unix times and ISBNs
# are not phones), not inside a longer number, a decimal or a word.
PHONE_RE = re.compile(r"(?<![\w.])(?:\+?1[ .-])?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w.]|-\d)")
SSN_RE = re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])")
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
# IPv4: valid octets, not part of a version (==1.2.3.4, v1.2.3.4) or a longer dotted number.
_IP_CANDIDATE_RE = re.compile(rf"(?<![\w.=])(?:{_OCTET}\.){{3}}{_OCTET}(?![\w.])")


def _is_personal_ip(ip: str) -> bool:
    """A routable address can identify someone; loopback, private, link-local, documentation and reserved ranges
    cannot, and an all-single-digit quad (1.2.3.4, a section or version number) is not taken for an address."""
    a, b, c, d = (int(x) for x in ip.split("."))
    if max(a, b, c, d) < 10 or a in (0, 10, 127) or a >= 224:
        return False
    if (a == 172 and 16 <= b <= 31) or (a, b) in ((192, 168), (169, 254)) or (a, b, c) in ((192, 0, 2), (198, 51, 100), (203, 0, 113)):
        return False
    return True


def _scrub_ip(text: str) -> str:
    return _IP_CANDIDATE_RE.sub(lambda m: "[ip]" if _is_personal_ip(m.group(0)) else m.group(0), text)


PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (EMAIL_RE, "[email]"),
    (PHONE_RE, "[phone]"),
    (SSN_RE, "[ssn]"),
)

_TRAILING_WS_RE = re.compile(r"[ \t]+$", re.MULTILINE)
_NL_RUN_RE = re.compile(r"\n{3,}")


def scrub_pii(text: str) -> str:
    """Replace e-mail addresses, phone numbers, SSNs and routable IPv4 addresses with placeholders."""
    for pattern, replacement in PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return _scrub_ip(text)


def normalize_whitespace(text: str) -> str:
    """Strip trailing spaces and tabs from every line, cap blank lines at one, and drop blank lines at the ends.

    Spaces and tabs inside and at the start of a line are kept as written: they carry code indentation, YAML and
    Python block structure, Makefile tabs and aligned tables, which a collapsed run would destroy.
    """
    text = _TRAILING_WS_RE.sub("", text)
    text = _NL_RUN_RE.sub("\n\n", text)
    return text.strip("\n")


# Invisible formatting characters with no meaning in running text: soft hyphen, zero-width space, word joiner, BOM.
_STRIP_FORMAT = frozenset((0x00AD, 0x200B, 0x2060, 0xFEFF))
_LINE_BREAK_RE = re.compile(r"\r\n?|\f")


class _StripControl(dict[int, int | None]):
    """``str.translate`` table: a codepoint maps to None (strip) or to itself. Filled on first sight of each codepoint.

    Stripped: control characters (category Cc) other than newline and tab, lone surrogates (Cs), and the four
    invisible formatting characters in ``_STRIP_FORMAT``. Kept: every other format character (Cf: the zero-width
    joiner and non-joiner that emoji sequences and Persian and Indic spelling need, bidi marks, emoji tag characters),
    private-use characters (icon fonts in code) and codepoints this Python's Unicode tables do not yet assign (newer
    emoji).
    """

    def __missing__(self, cp: int) -> int | None:
        cat = unicodedata.category(chr(cp))
        strip = (cat == "Cc" and cp not in (0x0A, 0x09)) or cat == "Cs" or cp in _STRIP_FORMAT
        verdict = None if strip else cp
        self[cp] = verdict
        return verdict


_STRIP_CONTROL = _StripControl()


def normalize_unicode(text: str) -> str:
    """NFC-normalize, turn carriage returns and form feeds into newlines (``\\r\\n``, a lone ``\\r`` and ``\\f`` each
    become one ``\\n``, so lines from old Mac files and page breaks stay separate), then strip the characters
    ``_StripControl`` names."""
    return _LINE_BREAK_RE.sub("\n", unicodedata.normalize("NFC", text)).translate(_STRIP_CONTROL)


# Per-source repairs (SourceSpec.repairs names them; ingest applies them after cleaning, before the filters).
# Patent text whose reference numerals lost their spaces: "the device100returns to operation S1003to" (us_patents).
_WORD_TOKEN_RE = re.compile(r"#?\w+")
_GLUED_RE = re.compile(r"([A-Za-z]+?)(\d{2,4})([A-Za-z]*)")
_HEXISH_RE = re.compile(r"[0-9a-f]+")
# Technical stems that legitimately carry a number: base64, sha256, int32, float16, utf16, win32, dev01, user11 ...
_NUMBERED_STEMS = frozenset((
    "base", "sha", "md", "int", "uint", "float", "bfloat", "utf", "ucs", "win", "dev", "user", "users", "test",
    "ipv", "iso", "rfc", "mpeg", "jpeg", "mp", "av", "avx", "sse", "arm", "amd", "rtx", "gtx", "dx", "gen", "ver",
    "version", "rev", "release", "python", "java", "es", "ecma", "cp", "latin", "ieee", "covid",
))
_FIG_RE = re.compile(r"(?<=[a-z]{2})(FIGS?\.)")


def _respace_token(m: re.Match[str]) -> str:
    tok, text, i, j = m.group(0), m.string, m.start(), m.end()
    if tok.startswith("#") or "_" in tok or _HEXISH_RE.fullmatch(tok):
        return tok
    if (i and text[i - 1] in ".\\") or text[j:j + 1] == "(":   # a method, a call, a LaTeX command or a path
        return tok
    g = _GLUED_RE.fullmatch(tok)
    if g is None:
        return tok
    left, num, right = g.groups()
    if right and not (len(right) >= 2 and right.islower()):
        return tok
    if len(left) == 1 and left.isupper():                 # a step or part label: "S1003to" -> "S1003 to"
        return f"{left}{num} {right}" if right else tok
    # reference numerals glue to lowercase common nouns (mover101, display212); names keep their numbers (Arg14,
    # Tcf12, Erc20, System32, GoMobile5115)
    if len(left) < 3 or not left.islower() or left in _NUMBERED_STEMS:
        return tok
    if (i and text[i - 1] in "-/") or text[j:j + 1] == "/":       # URL paths and package names (ubuntu20.04)
        return tok
    return f"{left} {num} {right}" if right else f"{left} {num}"


# USPTO legacy character names in older patent text: ".degree." for the degree sign, ".alpha." for alpha, and so on.
_USPTO_ENTITIES = {
    "degree": "°", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "theta": "θ",
    "lambda": "λ", "mu": "μ", "pi": "π", "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω", "times": "×",
    "ltoreq": "≤", "gtoreq": "≥", "about": "~", "+-": "±", "div": "÷", "infin": "∞",
}
_USPTO_RE = re.compile(r"\.(" + "|".join(re.escape(k) for k in _USPTO_ENTITIES) + r")\.")


def respace_patent_numerals(text: str) -> str:
    """Put back the spaces around reference numerals glued to words ("device100returns" -> "device 100 returns",
    "S1003to" -> "S1003 to", "ofFIG." -> "of FIG."), one word token at a time. Tokens that carry a number on purpose
    stay: hex strings and #colours, identifiers with underscores, names with a capital (Arg14, Tcf12, System32),
    LaTeX commands and paths after a backslash, and technical stems (base64, sha256, int32, dev01, user11)."""
    return _WORD_TOKEN_RE.sub(_respace_token, _FIG_RE.sub(r" \1", text))


def uspto_entities(text: str) -> str:
    """Map USPTO legacy character names (".degree.", ".alpha.", ".+-.") to the characters they stand for."""
    return _USPTO_RE.sub(lambda m: _USPTO_ENTITIES[m.group(1)], text)


REPAIRS = {"patent_numerals": respace_patent_numerals, "uspto_entities": uspto_entities}


def apply_repairs(text: str, names: tuple[str, ...]) -> tuple[str, list[str]]:
    """Apply the named repairs in order; returns the text and the names of the repairs that changed it."""
    changed = []
    for name in names:
        new = REPAIRS[name](text)
        if new != text:
            changed.append(name)
        text = new
    return text, changed


def clean_document(text: str, min_chars: int = 100, max_chars: int | None = None,
                   scrub: bool = False) -> str | None:
    """Clean one document; None means drop it.

    Normalizes Unicode and whitespace, applies the length bounds to the cleaned
    text (``max_chars=None`` = no upper bound), then scrubs PII when ``scrub``.
    """
    text = normalize_whitespace(normalize_unicode(text))
    if len(text) < min_chars or (max_chars is not None and len(text) > max_chars):
        return None
    return scrub_pii(text) if scrub else text
