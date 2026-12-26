"""Cleaning and the quality-filter battery (kotodama.data.curation.clean / .filters)."""

from __future__ import annotations

import pytest

from kotodama.data.curation.clean import (
    apply_repairs, clean_document, normalize_unicode, normalize_whitespace, respace_patent_numerals, scrub_pii,
    uspto_entities,
)
from kotodama.data.curation.filters import (
    Action, FilterThresholds, SourceClass, apply_filters, doc_metrics, repair_html, script_of,
)

PROSE = ("The river ran quietly past the old mill, where the miller kept his ledgers in a "
         "wooden chest and counted sacks of grain each evening before supper. ") * 4


def test_normalize_unicode_strips_controls_keeps_newline_and_tab():
    s = "a\u0000b\tc\nd\x1be\u200bf\u00adg\ufeffh"
    assert normalize_unicode(s) == "ab\tc\ndefgh"
    assert normalize_unicode("e\u0301") == "\u00e9"     # NFC


def test_normalize_unicode_turns_carriage_returns_and_form_feeds_into_newlines():
    assert normalize_unicode("a\r\nb") == "a\nb"
    assert normalize_unicode("line one.\rline two.") == "line one.\nline two."   # an old Mac file keeps its lines
    assert normalize_unicode("page\fbreak") == "page\nbreak"


def test_normalize_unicode_keeps_joiners_bidi_marks_private_use_and_new_codepoints():
    family = "\U0001F468\u200d\U0001F469\u200d\U0001F467"
    assert normalize_unicode(family) == family                       # ZWJ emoji sequence
    assert normalize_unicode("\u0645\u06cc\u200c\u062e") == "\u0645\u06cc\u200c\u062e"   # Persian ZWNJ
    assert normalize_unicode("a\u200fb\u202ec") == "a\u200fb\u202ec"   # bidi marks
    flag = "\U0001F3F4\U000E0067\U000E0062\U000E0073\U000E0063\U000E0074\U000E007F"
    assert normalize_unicode(flag) == flag                           # emoji tag sequence (Scotland)
    assert normalize_unicode("\ue0b0 git") == "\ue0b0 git"             # private use (Powerline glyph)
    assert normalize_unicode("x\U0003FFFDy") == "x\U0003FFFDy"       # unassigned here: kept


def test_normalize_whitespace_keeps_indentation_and_inner_runs():
    assert normalize_whitespace("\n\n  a \t  b  \n\n\n\nc  \n") == "  a \t  b\n\nc"
    code = "def f(x):\n    if x:\n\t\treturn x   \n    return 0\n"
    assert normalize_whitespace(code) == "def f(x):\n    if x:\n\t\treturn x\n    return 0"


def test_clean_document_keeps_code_indentation():
    code = "def f(x):\n" + "    if x:\n        return x + 1\n" * 10
    out = clean_document(code, min_chars=10, scrub=False)
    assert "\n        return x + 1" in out and "\n    if x:" in out


def test_scrub_pii_placeholders():
    s = "mail me at jo.doe+x@example.org or 555-123-4567; ssn 123-45-6789 from 93.184.216.34"
    out = scrub_pii(s)
    assert out == "mail me at [email] or [phone]; ssn [ssn] from [ip]"
    assert scrub_pii("call (415) 555-0100 or +1 415.555.0100") == "call [phone] or [phone]"


@pytest.mark.parametrize("text", [
    "pi = 3.1415926535",                                   # a decimal, not a phone
    '"created_at": 1609459200',                            # a Unix time
    "ISBN 0306406152",
    "fromtimestamp(1609459200)",
    "123\n456\n7890",                                      # digit groups across lines
    "requests==2.31.0.1",                                  # a version
    "Section 4.2.1.3 and OID 1.3.6.1.4.1.311",
    "listen 127.0.0.1:8080; allow 192.168.1.0/24; gw 10.0.0.1",   # loopback and private ranges
    "git@github.com:torvalds/linux.git",                   # a git remote
    "ssh root@server.example.org",
    "logo@2x.png",
    "part no. 123-45-6789-B",
])
def test_scrub_pii_leaves_technical_text_alone(text):
    assert scrub_pii(text) == text


def test_clean_document_bounds_and_scrub_flag():
    assert clean_document("short", min_chars=10) is None
    assert clean_document("x" * 50, min_chars=10, max_chars=20) is None
    text = "contact: a@b.co " + "word " * 30
    assert "a@b.co" in clean_document(text, min_chars=10)                 # scrubbing is opt-in
    assert "[email]" in clean_document(text, min_chars=10, scrub=True)


def test_script_buckets_are_ordered_lookups():
    assert script_of("a") == "latin"
    assert script_of("Ж") == "cyrillic"
    assert script_of("漢") == "cjk"
    assert script_of("☀") == "emoji_symbols"
    assert script_of("1") is None


def test_clean_prose_is_kept_untouched():
    v = apply_filters(PROSE, SourceClass.PROSE)
    assert v.action is Action.KEEP and v.text == PROSE and v.reasons == []


def test_html_soup_dropped_for_web_and_prose_but_code_exempt():
    soup = "<div><span>x</span><b>y</b></div> " * 200
    assert apply_filters(soup, SourceClass.WEB).reasons == ["html_soup"]
    assert apply_filters(soup, SourceClass.PROSE).action is Action.DROP
    assert apply_filters(soup, SourceClass.CODE).action is Action.KEEP


def test_stray_tags_stripped_and_entities_unescaped():
    text = PROSE * 6 + " <b>bold</b> <i>it</i> &amp; &quot;q&quot; " + "&lt;x&gt; " * 3
    m = doc_metrics(text)
    assert FilterThresholds().tags_strip_per_10k <= m.tags_per_10k < FilterThresholds().tags_drop_per_10k
    v = apply_filters(text, SourceClass.PROSE)
    assert v.action is Action.REPAIR
    assert set(v.reasons) == {"tags_stripped", "entities_unescaped"}
    assert "<b>" not in v.text and '"q"' in v.text


def test_html_repair_class_converts_comment_markup():
    raw = "First point.<p>Second &amp; <i>third</i> <a href=\"https://x\">link</a>."
    assert repair_html(raw) == "First point.\n\nSecond & third link."
    v = apply_filters(raw + " " + PROSE, SourceClass.HTML_REPAIR)
    assert "html_repair" in v.reasons and "<p>" not in v.text


def test_nonlatin_drop_and_langid_midband():
    cyr = "Привет мир это тест " * 20
    assert apply_filters(cyr, SourceClass.PROSE).reasons == ["nonlatin"]
    mixed = "hello world this is " * 12 + "Привет мир это " * 8
    frac = doc_metrics(mixed).nonlatin_letter_frac
    assert 0.30 <= frac < 0.50
    assert apply_filters(mixed, SourceClass.PROSE).action is not Action.DROP   # no langid: midband passes
    assert apply_filters(mixed, SourceClass.PROSE, langid=lambda t: 0.1).reasons == ["nonlatin_langid"]
    assert apply_filters(mixed, SourceClass.PROSE, langid=lambda t: 0.9).action is not Action.DROP


def test_repetition_rules_only_for_web():
    rep = "\n".join(["Buy cheap widgets now"] * 40 + ["unique line %d here" % i for i in range(10)])
    assert apply_filters(rep, SourceClass.WEB).reasons == ["repetition"]
    assert apply_filters(rep, SourceClass.PROSE).action is Action.KEEP


def test_fffd_scrub_and_drop_and_class_length_caps():
    few = PROSE + "�"
    v = apply_filters(few, SourceClass.PROSE)
    assert v.reasons == ["fffd_scrubbed"] and "�" not in v.text
    many = "ab�" * 500
    assert apply_filters(many, SourceClass.PROSE).reasons == ["fffd"]
    long_text = "word " * 70_000   # 350k characters
    assert apply_filters(long_text, SourceClass.WEB).reasons == ["max_chars"]
    assert apply_filters(long_text, SourceClass.PROSE).action is not Action.DROP


def test_empty_is_dropped():
    assert apply_filters("", SourceClass.PROSE).reasons == ["empty"]


def test_respace_patent_numerals_on_glued_reference_numerals():
    glued = ("in operation S1009ofFIG. 10, the wearable device100returns to operation S1003to repeatedly perform; "
             "the information702on the display212is shown by the display212.")
    assert respace_patent_numerals(glued) == (
        "in operation S1009 of FIG. 10, the wearable device 100 returns to operation S1003 to repeatedly perform; "
        "the information 702 on the display 212 is shown by the display 212.")


@pytest.mark.parametrize("text", [
    "a support 12 comprises means 13 and an aperture 14",   # already spaced
    "H2O at 25 degrees, mp3 files, x86 code, 1080p",        # short or leading digits
    "SHA256 and IPv6 addresses",                            # uppercase or single-digit glue
    "FIG. 2 shows the layout",
    "Base64.encode64(data) with sha256 and int32 on win32",  # technical stems
    "color: #fbcd11; env = dev01; id: user11; my_var12x",    # hex, a colour, numbered names, identifiers
    "between Arg14 and Asp316 in Tcf12 rats; Erc20 tokens",  # residue, gene and token names
    "$6.5\\times10^8$ and C:\\Windows\\system32",           # LaTeX and a path
    "github.com/awalker89/openxlsx and cudnn8-devel-ubuntu20.04",   # URL and package fragments
])
def test_respace_patent_numerals_leaves_ordinary_text_alone(text):
    assert respace_patent_numerals(text) == text


def test_uspto_entities_and_apply_repairs():
    assert uspto_entities("an angle .alpha. equal to 60.degree. and 5 .+-. 0.1 .mu.m") == "an angle α equal to 60° and 5 ± 0.1 μm"
    text, changed = apply_repairs("device100returns at 60.degree.", ("patent_numerals", "uspto_entities"))
    assert text == "device 100 returns at 60°" and changed == ["patent_numerals", "uspto_entities"]
    assert apply_repairs("plain text", ("patent_numerals",)) == ("plain text", [])
