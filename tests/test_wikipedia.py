"""Tests for the control fetcher's rate limiting and backoff.

Wikipedia is a free public resource. A research script hammering it is a real
problem, not a style issue, so the politeness behaviour is asserted.
"""

from __future__ import annotations

import time

from stencil.wikipedia import _RateLimiter


def test_rate_limiter_spaces_requests():
    limiter = _RateLimiter(per_second=20.0)  # 50ms apart
    start = time.monotonic()
    for _ in range(5):
        limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.15, f"5 acquires finished in {elapsed:.3f}s; not spacing requests"


def test_rate_limiter_is_shared_across_threads():
    from concurrent.futures import ThreadPoolExecutor

    limiter = _RateLimiter(per_second=20.0)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: limiter.acquire(), range(8)))
    elapsed = time.monotonic() - start
    assert elapsed >= 0.3, f"8 concurrent acquires took {elapsed:.3f}s; limiter not shared"


def test_articles_are_cached_under_their_source_url(tmp_path, monkeypatch):
    """Regression: extracts arrive in batches keyed by API query, but the
    manifest records one row per article and load_corpus resolves documents by
    source_url. Without a per-article cache entry the whole control reloads as
    zero documents -- silently, since an empty corpus is not an error."""
    from stencil import wikipedia as wk

    fetcher = wk.WikipediaFetcher.__new__(wk.WikipediaFetcher)
    fetcher.cache = wk.DiskCache(tmp_path, "wikipedia")
    fetcher.concurrency = 1
    monkeypatch.setattr(fetcher, "_titles", lambda n: ["Some Article"])
    monkeypatch.setattr(fetcher, "_extracts", lambda titles: {"Some Article": "x" * 900})

    docs = list(fetcher.fetch_until_tokens(10, lambda t: [0] * len(t)))
    assert len(docs) == 1
    assert fetcher.cache.get(docs[0].source_url) == b"x" * 900
