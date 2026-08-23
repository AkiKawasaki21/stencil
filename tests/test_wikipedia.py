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
