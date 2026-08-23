"""Tests for the shingling + coverage core.

The property test in `test_known_synthetic_corpus` is the one that matters:
it builds a corpus whose answer we know by construction, and asserts we
recover it. If that ever fails, no number this repo produces is trustworthy.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from stencil.shingle import (
    DocFrequency,
    coverage_mask,
    repeated_spans,
    shingle_hashes,
)

W = 32
STRIDE = 8


def _tokens(seq) -> np.ndarray:
    return np.asarray(seq, dtype=np.uint32)


# --------------------------------------------------------------------------
# hashing
# --------------------------------------------------------------------------


def test_hashing_is_deterministic_within_process():
    toks = _tokens(range(200))
    assert np.array_equal(shingle_hashes(toks, W, STRIDE), shingle_hashes(toks, W, STRIDE))


def test_hashing_is_deterministic_across_processes():
    """Guards against Python's PYTHONHASHSEED-randomised built-in hash().

    'Deterministic' is the product claim, so this is asserted across a real
    process boundary with a randomised seed, not just inside one interpreter.
    """
    code = (
        "import numpy as np;from stencil.shingle import shingle_hashes;"
        "print(int(shingle_hashes(np.arange(200,dtype=np.uint32),32,8)[0]))"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin"},
        ).stdout.strip()
        for seed in (0, 1, 12345)
    }
    assert len(runs) == 1, f"hash varies with PYTHONHASHSEED: {runs}"


def test_identical_windows_hash_identically():
    a = shingle_hashes(_tokens([7] * 64), W, STRIDE)
    assert len(set(a.tolist())) == 1


def test_different_windows_hash_differently():
    h = shingle_hashes(_tokens(range(64)), W, STRIDE)
    assert len(set(h.tolist())) == len(h)


def test_shingle_count_and_short_doc():
    # 100 tokens, W=32, stride=8 -> starts at 0,8,...,64 => 9 windows
    assert len(shingle_hashes(_tokens(range(100)), W, STRIDE)) == 9
    # documents shorter than one window produce nothing at all
    assert len(shingle_hashes(_tokens(range(10)), W, STRIDE)) == 0


# --------------------------------------------------------------------------
# document frequency
# --------------------------------------------------------------------------


def test_intra_document_repeats_do_not_inflate_doc_count():
    """A span repeated 50x inside ONE document is still df == 1."""
    df = DocFrequency()
    df.add(0, shingle_hashes(_tokens([3] * 500), W, STRIDE))
    assert max(df.counts().values()) == 1


def test_cross_document_repeats_do_count():
    df = DocFrequency()
    shared = list(range(100))
    for doc_id in range(5):
        df.add(doc_id, shingle_hashes(_tokens(shared), W, STRIDE))
    assert max(df.counts().values()) == 5


# --------------------------------------------------------------------------
# coverage
# --------------------------------------------------------------------------


def test_coverage_is_empty_when_nothing_repeats():
    df = DocFrequency()
    for doc_id in range(5):
        df.add(
            doc_id, shingle_hashes(_tokens(range(doc_id * 1000, doc_id * 1000 + 300)), W, STRIDE)
        )
    counts = df.counts()
    toks = _tokens(range(300))
    assert coverage_mask(toks, counts, k=2, w=W, stride=STRIDE).sum() == 0


@pytest.mark.parametrize("k", [2, 10, 100])
def test_known_synthetic_corpus(k):
    """100 docs sharing an identical 500-token header, per CLAUDE.md 4.4.

    Header is 500 tokens, body is 500 unique tokens per doc. Expected coverage
    is ~50%: every header position should be marked, no body position should.
    """
    n_docs, header_len, body_len = 100, 500, 500
    header = list(range(header_len))

    docs = [
        _tokens(header + list(range(10_000 + i * body_len, 10_000 + (i + 1) * body_len)))
        for i in range(n_docs)
    ]

    df = DocFrequency()
    for doc_id, toks in enumerate(docs):
        df.add(doc_id, shingle_hashes(toks, W, STRIDE))
    counts = df.counts()

    mask = coverage_mask(docs[0], counts, k=k, w=W, stride=STRIDE)

    # Every covered position must lie in the header, never the body.
    assert mask[header_len:].sum() == 0, "body tokens marked as repeated"

    # Header coverage is near-total. It cannot be exactly 500: the window
    # straddling the header/body boundary is unique to each doc, so the tail
    # of the header is not covered. W=32, stride=8 -> up to W-stride short.
    covered = int(mask.sum())
    assert header_len - (W - STRIDE) <= covered <= header_len
    assert 0.45 <= covered / len(docs[0]) <= 0.50


def test_coverage_threshold_is_respected():
    """A span shared by exactly 5 docs is covered at k<=5 and not at k=6."""
    shared = list(range(200))
    df = DocFrequency()
    for doc_id in range(5):
        df.add(doc_id, shingle_hashes(_tokens(shared), W, STRIDE))
    for doc_id in range(5, 20):
        df.add(
            doc_id, shingle_hashes(_tokens(range(doc_id * 1000, doc_id * 1000 + 200)), W, STRIDE)
        )
    counts = df.counts()
    toks = _tokens(shared)
    assert coverage_mask(toks, counts, k=5, w=W, stride=STRIDE).sum() > 0
    assert coverage_mask(toks, counts, k=6, w=W, stride=STRIDE).sum() == 0


# --------------------------------------------------------------------------
# spans
# --------------------------------------------------------------------------


def test_repeated_spans_extracts_contiguous_runs():
    mask = np.array([0, 0, 1, 1, 1, 0, 1, 1, 0], dtype=bool)
    assert repeated_spans(mask) == [(2, 5), (6, 8)]


def test_repeated_spans_handles_edges():
    assert repeated_spans(np.array([1, 1, 0, 1], dtype=bool)) == [(0, 2), (3, 4)]
    assert repeated_spans(np.zeros(5, dtype=bool)) == []
    assert repeated_spans(np.ones(5, dtype=bool)) == [(0, 5)]


def test_token_cache_roundtrip(tmp_path):
    """Regression: np.save() appends .npy unless written through a handle,
    which silently broke the atomic rename in encode_cached."""
    from stencil.tokenize import encode, encode_cached

    text = "Item 1A. Risk Factors. We are subject to risks and uncertainties."
    first = encode_cached(text, tmp_path, "doc-1")
    assert (tmp_path / "doc-1.npy").exists()
    assert not list(tmp_path.glob("*.tmp*")), "temp file left behind"
    # Second call must hit the cache and return identical tokens.
    assert np.array_equal(first, encode_cached(text, tmp_path, "doc-1"))
    assert np.array_equal(first, encode(text))
