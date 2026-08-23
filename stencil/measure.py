"""Two-pass cross-document redundancy measurement.

Corpus-agnostic: it takes an iterable of (doc_id, tokens) and knows nothing
about EDGAR. That is what lets the same code run the negative control.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np

from stencil.shingle import (
    DEFAULT_STRIDE,
    DEFAULT_W,
    DocFrequency,
    coverage_mask_from_hashes,
    max_df_per_token,
    repeated_spans,
    shingle_hashes,
)


@dataclass
class DocCoverage:
    doc_id: str
    n_tokens: int
    covered: dict[int, int] = field(default_factory=dict)

    def fraction(self, k: int) -> float:
        return self.covered.get(k, 0) / self.n_tokens if self.n_tokens else 0.0


@dataclass
class Span:
    """One contiguous repeated run, kept for the eyeball report."""

    doc_id: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class Measurement:
    n_docs: int
    total_tokens: int
    per_doc: list[DocCoverage]
    spans: dict[int, list[Span]]
    n_distinct_shingles: int
    w: int
    stride: int
    df_histogram: dict[int, int] = field(default_factory=dict)
    """``{document_frequency: total tokens corpus-wide at that frequency}``.

    Drives the cost model. A token at df=2 is shared by two filings; a token
    at df=400 by four hundred. Those are worth wildly different amounts under
    cache pricing, so the headline dollar figure cannot be computed from a
    single aggregate coverage percentage.
    """

    def covered_tokens(self, k: int) -> int:
        return sum(d.covered.get(k, 0) for d in self.per_doc)

    def coverage(self, k: int) -> float:
        return self.covered_tokens(k) / self.total_tokens if self.total_tokens else 0.0


def build_doc_frequency(
    docs: Iterable[tuple[str, np.ndarray]],
    w: int = DEFAULT_W,
    stride: int = DEFAULT_STRIDE,
) -> DocFrequency:
    """Pass 1: distinct-document count per shingle."""
    df = DocFrequency()
    for i, (_, tokens) in enumerate(docs):
        df.add(i, shingle_hashes(tokens, w, stride))
    return df


def measure(
    docs: Iterable[tuple[str, np.ndarray]],
    counts: dict[int, int],
    ks: tuple[int, ...] = (2, 10, 100),
    w: int = DEFAULT_W,
    stride: int = DEFAULT_STRIDE,
    keep_spans_at_k: int = 2,
    n_distinct_shingles: int = 0,
) -> Measurement:
    """Pass 2: coverage per document at each K."""
    per_doc: list[DocCoverage] = []
    spans: dict[int, list[Span]] = {k: [] for k in ks}
    df_hist: dict[int, int] = {}
    total = 0

    for doc_id, tokens in docs:
        cov = DocCoverage(doc_id=doc_id, n_tokens=len(tokens))
        total += len(tokens)
        # Hashed once per document, not once per K: hashing dominates pass 2
        # and does not depend on the threshold.
        hashes = shingle_hashes(tokens, w, stride)

        dfs = max_df_per_token(len(tokens), hashes, counts, w, stride)
        for df_value, n in zip(*np.unique(dfs[dfs >= 2], return_counts=True), strict=True):
            df_hist[int(df_value)] = df_hist.get(int(df_value), 0) + int(n)

        for k in ks:
            mask = coverage_mask_from_hashes(len(tokens), hashes, counts, k, w, stride)
            cov.covered[k] = int(mask.sum())
            if k == keep_spans_at_k:
                spans[k].extend(Span(doc_id, s, e) for s, e in repeated_spans(mask))
        per_doc.append(cov)

    return Measurement(
        n_docs=len(per_doc),
        total_tokens=total,
        per_doc=per_doc,
        spans=spans,
        n_distinct_shingles=n_distinct_shingles,
        w=w,
        stride=stride,
        df_histogram=df_hist,
    )


def coverage_vs_n(
    docs: list[tuple[str, np.ndarray]],
    sizes: Iterable[int],
    k: int = 2,
    w: int = DEFAULT_W,
    stride: int = DEFAULT_STRIDE,
) -> Iterator[tuple[int, float]]:
    """Coverage at K as a function of corpus size.

    This exists because coverage at K >= 2 is a FUNCTION OF N: a shingle needs
    to appear in K distinct documents, and that is mechanically easier in a
    bigger corpus. Comparing a 500-document corpus against a 100-document
    control would therefore flatter the result no matter what the text says.
    Reporting the curve for both corpora is what makes the control honest.
    """
    for n in sizes:
        subset = docs[:n]
        if not subset:
            continue
        df = build_doc_frequency(subset, w, stride)
        m = measure(subset, df.counts(), ks=(k,), w=w, stride=stride, keep_spans_at_k=-1)
        yield n, m.coverage(k)


def prefix_to_tokens(
    docs: list[tuple[str, np.ndarray]], token_budget: int
) -> list[tuple[str, np.ndarray]]:
    """The shortest document prefix whose total token count reaches the budget."""
    out, total = [], 0
    for doc in docs:
        if total >= token_budget:
            break
        out.append(doc)
        total += len(doc[1])
    return out


def coverage_vs_tokens(
    docs: list[tuple[str, np.ndarray]],
    budgets: Iterable[int],
    k: int = 2,
    w: int = DEFAULT_W,
    stride: int = DEFAULT_STRIDE,
) -> Iterator[tuple[int, int, float]]:
    """Coverage at K as a function of CORPUS SIZE IN TOKENS.

    Token count, not document count, is the right x-axis for comparing two
    corpora: 10-K filings average ~88k tokens and Wikipedia articles ~800, so
    equal document counts would compare wildly unequal amounts of text. Equal
    token counts is the only comparison where a difference in the result means
    a difference in the text.

    Yields ``(n_docs, n_tokens, coverage)``.
    """
    for budget in budgets:
        subset = prefix_to_tokens(docs, budget)
        if not subset:
            continue
        df = build_doc_frequency(subset, w, stride)
        m = measure(subset, df.counts(), ks=(k,), w=w, stride=stride, keep_spans_at_k=-1)
        yield len(subset), m.total_tokens, m.coverage(k)
