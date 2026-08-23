"""End-to-end tests for the two-pass measurement on corpora with known answers."""

from __future__ import annotations

import numpy as np

from stencil.measure import build_doc_frequency, coverage_vs_n, measure


def _corpus(n_docs: int, header_len: int, body_len: int) -> list[tuple[str, np.ndarray]]:
    header = list(range(header_len))
    return [
        (
            f"doc{i}",
            np.asarray(
                header + list(range(10_000 + i * body_len, 10_000 + (i + 1) * body_len)),
                dtype=np.uint32,
            ),
        )
        for i in range(n_docs)
    ]


def test_shared_header_recovers_expected_coverage():
    """100 docs, 500-token shared header, 500-token unique body -> ~50%."""
    docs = _corpus(100, 500, 500)
    df = build_doc_frequency(docs)
    m = measure(docs, df.counts())
    assert m.n_docs == 100
    assert m.total_tokens == 100_000
    assert 0.45 <= m.coverage(2) <= 0.50
    assert 0.45 <= m.coverage(100) <= 0.50


def test_no_shared_content_gives_near_zero_coverage():
    """The negative-control shape: nothing repeats, so nothing is covered."""
    docs = [
        (f"doc{i}", np.arange(i * 5_000, i * 5_000 + 1_000, dtype=np.uint32)) for i in range(50)
    ]
    df = build_doc_frequency(docs)
    assert measure(docs, df.counts()).coverage(2) == 0.0


def test_coverage_is_monotonic_in_k():
    """Raising the threshold can never increase coverage."""
    docs = _corpus(50, 400, 600)
    m = measure(docs, build_doc_frequency(docs).counts(), ks=(2, 10, 50))
    assert m.coverage(2) >= m.coverage(10) >= m.coverage(50)


def test_coverage_rises_with_corpus_size():
    """The artefact the negative control must be matched against.

    A shingle needs K distinct documents to qualify, so the SAME text yields
    more measured redundancy in a bigger corpus. Modelled with tiered sharing,
    which is what real corpora look like: a universal block every filing
    carries, plus a block shared with only every fifth peer.

      N=2  -> only the universal block has reached df>=2
      N=10 -> the tiered blocks reach df>=2 as well, so coverage jumps

    Comparing a 500-document corpus against a 100-document control would
    therefore flatter the result regardless of what the text actually says.
    """
    universal = list(range(200))
    docs = []
    for i in range(40):
        tier = list(range(1_000 + (i % 5) * 200, 1_000 + (i % 5) * 200 + 200))
        unique = list(range(50_000 + i * 200, 50_000 + (i + 1) * 200))
        docs.append((f"d{i}", np.asarray(universal + tier + unique, dtype=np.uint32)))

    curve = dict(coverage_vs_n(docs, sizes=[1, 2, 10, 40], k=2))
    assert curve[1] == 0.0, "a single document cannot repeat across documents"
    assert curve[10] > curve[2] > 0.0, f"coverage did not rise with N: {curve}"

    # And K=10 is simply unreachable below 10 documents, whatever the text.
    assert dict(coverage_vs_n(docs, sizes=[2, 9], k=10)) == {2: 0.0, 9: 0.0}


def test_spans_are_recorded_for_the_report():
    docs = _corpus(20, 500, 500)
    m = measure(docs, build_doc_frequency(docs).counts(), ks=(2,), keep_spans_at_k=2)
    assert m.spans[2]
    assert max(s.length for s in m.spans[2]) > 400


def test_empty_corpus_does_not_divide_by_zero():
    m = measure([], {}, ks=(2,))
    assert m.coverage(2) == 0.0 and m.total_tokens == 0


def test_prefix_to_tokens_reaches_the_budget():
    from stencil.measure import prefix_to_tokens

    docs = [(f"d{i}", np.zeros(100, dtype=np.uint32)) for i in range(10)]
    assert sum(len(t) for _, t in prefix_to_tokens(docs, 250)) >= 250
    assert len(prefix_to_tokens(docs, 250)) == 3
    assert prefix_to_tokens(docs, 0) == []
    assert len(prefix_to_tokens(docs, 10_000)) == 10  # budget beyond corpus


def test_coverage_vs_tokens_compares_corpora_on_equal_text():
    """Equal token counts, not equal document counts: 10-Ks average ~88k
    tokens and Wikipedia articles ~800, so doc-matching compares wildly
    unequal amounts of text."""
    from stencil.measure import coverage_vs_tokens

    shared = list(range(400))
    repetitive = [
        (f"r{i}", np.asarray(shared + list(range(9000 + i * 400, 9400 + i * 400)), dtype=np.uint32))
        for i in range(20)
    ]
    unrelated = [
        (f"u{i}", np.arange(100_000 + i * 800, 100_000 + (i + 1) * 800, dtype=np.uint32))
        for i in range(20)
    ]
    budget = 8_000
    rep = list(coverage_vs_tokens(repetitive, [budget]))[0]
    unr = list(coverage_vs_tokens(unrelated, [budget]))[0]
    assert rep[1] == unr[1] == 8_000, "corpora were not token-matched"
    assert rep[2] > 0.3 and unr[2] == 0.0
