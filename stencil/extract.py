"""Extract readable prose from an EDGAR primary document. Deterministic.

Why this module exists (it is not in the original CLAUDE.md file list):

A complete EDGAR submission text file is mostly not the filing. Measured on
10x Genomics' FY2024 10-K (accession 0001770787-25-000013, 16,514,949 bytes,
102 <DOCUMENT> sections):

    XBRL XML                23.4%
    base64 GRAPHIC          23.3%
    ZIP blob                22.0%
    primary 10-K document   12.1%
    EX-101 taxonomy         10.8%
    other exhibits / JSON    8.4%

and after stripping HTML from that 12.1%, actual readable prose is 3.08% of
the file. Tokenising the raw submission would measure the redundancy of
us-gaap taxonomy linkbases and base64 padding -- enormous, identical across
filers, and completely meaningless as a claim about legal boilerplate.

So the fetcher pulls only the primary document (see :mod:`stencil.edgar`) and
this module reduces it to visible text.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from selectolax.parser import HTMLParser

_DISCARD = ("script", "style", "head", "noscript")

# Inline XBRL (iXBRL) header block. Modern 10-Ks embed an <ix:header> holding
# the XBRL context definitions -- unit refs, taxonomy members, period
# contexts. On the 10x Genomics FY2024 filing that is 17,288 characters of
# text such as "iso4217:USD xbrli:shares us-gaap:CommonClassAMember", which
# is byte-identical across essentially every filer in the corpus. Left in, it
# is not merely noise: it is MAXIMALLY redundant noise, so it would inflate
# the headline number and dominate the longest-repeated-spans report.
#
# Note the asymmetry: <ix:nonFraction> and <ix:nonNumeric> WRAP real reported
# values and must be unwrapped (which .text() does), never discarded. Only the
# header block and explicitly hidden nodes are dropped.
_DISCARD_NAMESPACED = ("ix:header", "ix:hidden")
_DISPLAY_NONE = re.compile(r"display\s*:\s*none", re.I)
_WS = re.compile(r"\s+")
_TAG_BOUNDARY = re.compile(r">\s*<")


def primary_html_to_text(html: str) -> str:
    """Reduce a filing's primary document to normalised visible text.

    Deterministic and idempotent: extracting already-plain text returns it
    unchanged. Both are asserted in the tests, because "deterministic" is the
    product claim and a silent nondeterminism here would poison every number
    downstream.
    """
    if not html or not html.strip():
        return ""

    # Defensive pre-pass: force a space at every close-tag/open-tag boundary
    # BEFORE parsing. EDGAR HTML is machine-generated and frequently invalid
    # (e.g. <td> outside <table>), and an invalid tag is silently dropped by
    # the parser's tree correction -- gluing "<td>A</td><td>B</td>" into "AB".
    # Glued tokens are sequences that appear in no real filing, so they inflate
    # apparent uniqueness. Over-splitting is the safe direction here: it can
    # only undercount redundancy, never invent it.
    tree = HTMLParser(_TAG_BOUNDARY.sub("> <", html))
    for tag in _DISCARD:
        for node in tree.css(tag):
            node.decompose()

    # Namespaced tags are not reachable via css(), so match on tag name.
    # Collected first, then decomposed, to avoid mutating during traversal.
    doomed = [n for n in tree.root.traverse(include_text=False) if n.tag in _DISCARD_NAMESPACED]
    doomed += [
        n
        for n in tree.root.traverse(include_text=False)
        if (style := n.attributes.get("style")) and _DISPLAY_NONE.search(style)
    ]
    for node in doomed:
        node.decompose()

    # separator=" " is load-bearing: without it <p>foo</p><p>bar</p> becomes
    # "foobar", forging token sequences that appear in no real filing.
    text = tree.body.text(separator=" ") if tree.body else tree.text(separator=" ")

    # NFKC folds non-breaking spaces and typographic variants to canonical
    # forms, so otherwise-identical boilerplate from two filers hashes the
    # same. Without it, redundancy is undercounted.
    text = unicodedata.normalize("NFKC", text)
    return _WS.sub(" ", text).strip()


@dataclass(frozen=True)
class ExtractionStats:
    """Audit trail for one document, so extraction is itself checkable."""

    raw_bytes: int
    text_bytes: int

    @property
    def kept_fraction(self) -> float:
        return self.text_bytes / self.raw_bytes if self.raw_bytes else 0.0

    @classmethod
    def of(cls, html: str) -> ExtractionStats:
        return cls(
            raw_bytes=len(html.encode("utf-8")),
            text_bytes=len(primary_html_to_text(html).encode("utf-8")),
        )
