"""Tests for HTML -> plain text extraction.

Extraction is where the redundancy number is won or lost. A raw EDGAR
submission file is ~3% readable prose; the rest is XBRL, base64 images and
markup, all of which is near-identical across filers and would fake a huge
result. These tests assert the stripping is total, deterministic, and
idempotent.
"""

from __future__ import annotations

from stencil.extract import ExtractionStats, primary_html_to_text

SAMPLE = """
<html><head><title>10-K</title>
<style>.a{color:red}</style>
<script>var x = 'boilerplate';</script>
</head><body>
<div><p>Item&nbsp;1A. <b>Risk&nbsp;Factors</b></p>
<table><tr><td>Revenue</td><td>$1,234</td></tr></table>
<p>We&#8217;re subject to risks &amp; uncertainties.</p>
<!-- an HTML comment -->
</div></body></html>
"""


def test_strips_tags_script_style_and_comments():
    out = primary_html_to_text(SAMPLE)
    for forbidden in ("<", ">", "var x", "color:red", "HTML comment"):
        assert forbidden not in out, f"{forbidden!r} survived extraction"


def test_keeps_visible_prose():
    out = primary_html_to_text(SAMPLE)
    assert "Risk Factors" in out
    assert "Item 1A." in out
    assert "Revenue" in out and "$1,234" in out


def test_resolves_entities():
    out = primary_html_to_text(SAMPLE)
    assert "&nbsp;" not in out and "&#8217;" not in out and "&amp;" not in out
    assert "’" in out or "'" in out
    assert "risks & uncertainties" in out


def test_nbsp_becomes_a_normal_space():
    """A non-breaking space must normalise, or otherwise-identical boilerplate
    hashes differently between two filers and redundancy is undercounted."""
    assert "\xa0" not in primary_html_to_text("<p>Item&nbsp;1A</p>")


def test_whitespace_is_collapsed():
    out = primary_html_to_text("<p>a</p>\n\n\n   <p>b</p>\t\t<p>c</p>")
    assert "  " not in out
    assert out == out.strip()


def test_is_deterministic_and_idempotent():
    a = primary_html_to_text(SAMPLE)
    assert a == primary_html_to_text(SAMPLE)
    # Re-extracting already-plain text must be a no-op.
    assert primary_html_to_text(a) == a


def test_block_elements_do_not_glue_words_together():
    """<p>foo</p><p>bar</p> must not become 'foobar' -- that would forge
    token sequences that never appear in the filing."""
    assert "foobar" not in primary_html_to_text("<p>foo</p><p>bar</p>")
    assert "AB" not in primary_html_to_text("<td>A</td><td>B</td>")


def test_stats_report_what_was_discarded():
    stats = ExtractionStats.of(SAMPLE)
    assert isinstance(stats, ExtractionStats)
    assert stats.raw_bytes > stats.text_bytes > 0
    assert 0.0 < stats.kept_fraction < 1.0


def test_empty_and_degenerate_input():
    assert primary_html_to_text("") == ""
    assert primary_html_to_text("   \n  ") == ""
    assert primary_html_to_text("<html></html>") == ""
    assert primary_html_to_text("plain text, no markup") == "plain text, no markup"


# --------------------------------------------------------------------------
# inline XBRL
# --------------------------------------------------------------------------

IXBRL = """
<html><body>
<div style="display:none">
  <ix:header><ix:hidden>
    <xbrli:context><xbrli:identifier>0001770787</xbrli:identifier></xbrli:context>
    iso4217:USD xbrli:shares us-gaap:CommonClassAMember
  </ix:hidden></ix:header>
</div>
<p>Total revenue was
   <ix:nonFraction contextRef="c-1" unitRef="usd">610,825</ix:nonFraction>
   thousand.</p>
</body></html>
"""


def test_ixbrl_header_is_discarded():
    """The <ix:header> block is byte-identical across nearly every filer, so
    leaving it in would inflate the redundancy number with taxonomy metadata
    rather than measuring legal boilerplate."""
    out = primary_html_to_text(IXBRL)
    for marker in ("iso4217:USD", "xbrli:shares", "us-gaap:CommonClassAMember", "0001770787"):
        assert marker not in out, f"XBRL metadata {marker!r} leaked into extracted text"


def test_ixbrl_wrapped_values_are_kept():
    """<ix:nonFraction> WRAPS a real reported number. Dropping it would delete
    actual filing content -- it must be unwrapped, not discarded."""
    out = primary_html_to_text(IXBRL)
    assert "610,825" in out
    assert "Total revenue was" in out


def test_display_none_is_discarded():
    out = primary_html_to_text('<p>keep</p><div style="display: none">hide</div>')
    assert "keep" in out and "hide" not in out
