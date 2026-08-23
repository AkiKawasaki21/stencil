"""Shingle hashing and cross-document coverage. Pure functions, no I/O.

The measurement is two passes over the corpus:

  Pass 1  For every document, hash its sliding token windows and record, per
          distinct hash, how many DISTINCT documents contain it. The
          ``last_doc_id`` guard means a span repeated 50 times inside a single
          filing still counts once -- we are measuring cross-document
          redundancy, not within-document boilerplate.

  Pass 2  For every document, mark each token position that falls inside at
          least one window whose document-frequency is >= K.

Determinism note: windows are hashed with ``blake2b(digest_size=8)``, NOT
Python's built-in ``hash()``, which is randomised per process by
``PYTHONHASHSEED``. Deterministic output is the product claim, so it is
asserted across a process boundary in the tests.
"""

from __future__ import annotations

from hashlib import blake2b

import numpy as np

DEFAULT_W = 32
DEFAULT_STRIDE = 8


def shingle_hashes(
    tokens: np.ndarray,
    w: int = DEFAULT_W,
    stride: int = DEFAULT_STRIDE,
) -> np.ndarray:
    """Hash every ``w``-token window at ``stride`` spacing to 64 bits.

    Only complete windows are emitted. A document shorter than ``w`` yields an
    empty array, and the ragged tail of a document -- the final ``< stride``
    tokens that no complete window starts on -- is deliberately not hashed.
    That biases coverage very slightly downward, which is the safe direction
    for a redundancy claim.
    """
    starts, buf = _window_starts(tokens, w, stride)
    out = np.empty(len(starts), dtype=np.uint64)
    for i, s in enumerate(starts):
        out[i] = _hash_window(buf, s, w)
    return out


def _window_starts(tokens: np.ndarray, w: int, stride: int) -> tuple[range, np.ndarray]:
    """Complete-window start offsets, plus the tokens as fixed-width bytes."""
    n = len(tokens)
    if n < w:
        return range(0), np.empty(0, dtype="<u4")
    return range(0, n - w + 1, stride), tokens.astype("<u4", copy=False)


def _hash_window(buf: np.ndarray, start: int, w: int) -> int:
    return int.from_bytes(
        blake2b(buf[start : start + w].tobytes(), digest_size=8).digest(), "little"
    )


class DocFrequency:
    """Pass-1 accumulator: distinct-document count per shingle hash.

    Memory note: this holds one dict entry per DISTINCT shingle. At the 500
    filings this repo measures that is roughly 8M entries (~1 GB), which is
    fine. It is NOT bounded in any useful sense beyond that -- at 5,000
    filings it would need ~10 GB and should be replaced with a sort-based
    numpy count. CLAUDE.md 4.2 claims this structure "keeps memory bounded";
    that is true only at the scale we actually run.
    """

    __slots__ = ("_last_doc", "_count")

    def __init__(self) -> None:
        self._last_doc: dict[int, int] = {}
        self._count: dict[int, int] = {}

    def add(self, doc_id: int, hashes: np.ndarray) -> None:
        last_doc = self._last_doc
        count = self._count
        for h in hashes.tolist():
            if last_doc.get(h) != doc_id:
                last_doc[h] = doc_id
                count[h] = count.get(h, 0) + 1

    def counts(self) -> dict[int, int]:
        return self._count

    def __len__(self) -> int:
        return len(self._count)


def coverage_mask(
    tokens: np.ndarray,
    counts: dict[int, int],
    k: int,
    w: int = DEFAULT_W,
    stride: int = DEFAULT_STRIDE,
) -> np.ndarray:
    """Boolean mask: which token positions sit inside a window with df >= k.

    A position is covered if ANY window containing it repeats across at least
    ``k`` distinct documents. Windows overlap (stride < w), so a covered run
    is the union of overlapping qualifying windows.
    """
    return coverage_mask_from_hashes(
        len(tokens), shingle_hashes(tokens, w, stride), counts, k, w, stride
    )


def coverage_mask_from_hashes(
    n_tokens: int,
    hashes: np.ndarray,
    counts: dict[int, int],
    k: int,
    w: int = DEFAULT_W,
    stride: int = DEFAULT_STRIDE,
) -> np.ndarray:
    """As :func:`coverage_mask`, reusing hashes already computed for this doc.

    Coverage is reported at several values of K. Hashing is the expensive part
    and does not depend on K, so pass 2 hashes each document once and derives
    every mask from that.
    """
    mask = np.zeros(n_tokens, dtype=bool)
    for i, h in enumerate(hashes.tolist()):
        if counts.get(h, 0) >= k:
            start = i * stride
            mask[start : start + w] = True
    return mask


def repeated_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous covered runs as half-open ``(start, end)`` pairs."""
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def max_df_per_token(
    n_tokens: int,
    hashes: np.ndarray,
    counts: dict[int, int],
    w: int = DEFAULT_W,
    stride: int = DEFAULT_STRIDE,
) -> np.ndarray:
    """Per token position, the highest document-frequency of any window over it.

    Coverage answers "does this token repeat at all". Pricing needs "how WIDELY
    does it repeat", because a span shared by 2 documents and one shared by 400
    are worth completely different amounts under cache pricing: the shared
    content is written once either way, but read once versus 399 times.
    """
    out = np.zeros(n_tokens, dtype=np.int32)
    for i, h in enumerate(hashes.tolist()):
        df = counts.get(h, 0)
        if df >= 2:
            start = i * stride
            window = out[start : start + w]
            np.maximum(window, df, out=window)
    return out
