"""Wikipedia fetcher: the negative control.

CLAUDE.md 4.4 asks for ~100 random Wikipedia articles as a sanity check, on
the reasoning that unrelated prose should show low cross-document redundancy.
The reasoning is right; the specification is not quite, for two reasons.

1. Coverage at K >= 2 is a function of N. 100 articles against 500 filings is
   not a like-for-like comparison, and the control would look good for the
   wrong reason. This fetcher therefore takes a TOKEN BUDGET, not an article
   count, so the control can be matched to the corpus it is checking.

2. Wikipedia HTML carries its own boilerplate -- navboxes, category footers,
   citation furniture -- which is genuinely repeated across articles. Using
   the REST summary/plain-text endpoint keeps the control to article prose,
   so a low number means "unrelated prose does not repeat" rather than "we
   happened to strip the repeated parts".
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import httpx

from stencil.corpus import DATA_DIR, DiskCache, Document, sha256_of

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "stencil-research {email}"
EXTRACT_BATCH = 20  # API caps exlimit at 20 for full plain-text extracts

# A token-matched control against a 44M-token corpus needs ~58,000 articles.
# Serially that measured ~40 articles/min: about a day. Requests go through a
# small thread pool instead, and every response is cached so a re-run does no
# network I/O at all.
#
# Wikipedia is a free public resource with no commercial rate-limit tier, so
# this errs toward polite: 8 concurrent workers earned a 429 from the `random`
# endpoint, so the pool is 4, all requests share one rate limiter, and 429 or
# 5xx backs off exponentially and honours Retry-After.
FETCH_CONCURRENCY = 4
MAX_REQUESTS_PER_SECOND = 8.0
MAX_RETRIES = 5


class _RateLimiter:
    """Shared minimum spacing between requests across all worker threads."""

    def __init__(self, per_second: float) -> None:
        self._min_interval = 1.0 / per_second
        self._lock = threading.Lock()
        self._next_at = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self._min_interval
        if wait:
            time.sleep(wait)


class WikipediaFetcher:
    """Random article prose, fetched deterministically from a fixed seed list.

    Article selection uses Wikipedia's random endpoint ONCE, then caches the
    resulting title list, so re-runs measure the same corpus.
    """

    name = "wikipedia"

    def __init__(
        self, contact_email: str, seed: int = 20260823, concurrency: int = FETCH_CONCURRENCY
    ) -> None:
        self.seed = seed
        self.concurrency = concurrency
        self.cache = DiskCache(DATA_DIR, "wikipedia")
        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT.format(email=contact_email)},
            timeout=60.0,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=concurrency * 2),
        )
        self._limiter = _RateLimiter(MAX_REQUESTS_PER_SECOND)

    def _get_json(self, key: str, params: dict) -> dict:
        """Cached GET with backoff. Returns {} if the API keeps refusing."""
        if (hit := self.cache.get(key)) is not None:
            return json.loads(hit)

        for attempt in range(MAX_RETRIES):
            self._limiter.acquire()
            try:
                resp = self._client.get(API, params=params)
            except httpx.HTTPError:
                time.sleep(2**attempt)
                continue

            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if (retry_after or "").isdigit() else 2**attempt
                time.sleep(delay)
                continue

            resp.raise_for_status()
            self.cache.put(key, resp.content)
            return resp.json()

        # Give up on this batch rather than abort a long run for one refusal.
        return {}

    def _titles(self, n: int) -> list[str]:
        """Cached list of random article titles; stable across runs."""
        key = f"titles:seed={self.seed}:n={n}"
        if (hit := self.cache.get(key)) is not None:
            return json.loads(hit)

        titles: list[str] = []
        stalled = 0
        while len(titles) < n:
            before = len(titles)
            data = self._get_json(
                f"random:{self.seed}:{len(titles)}",
                {
                    "action": "query",
                    "list": "random",
                    "rnnamespace": 0,
                    "rnlimit": 50,
                    "format": "json",
                },
            )
            titles.extend(p["title"] for p in data.get("query", {}).get("random", []))
            if len(titles) == before:
                stalled += 1
                if stalled >= 3:
                    break  # API is refusing; work with what we have
            else:
                stalled = 0
        titles = titles[:n]
        self.cache.put(key, json.dumps(titles).encode())
        return titles

    def _extracts(self, titles: list[str]) -> dict[str, str]:
        """Plain-text extracts for up to EXTRACT_BATCH titles in one request.

        Batched because a token-matched control against a 44M-token corpus
        needs tens of thousands of articles, and one request per article would
        take hours. The API caps `exlimit` at 20 for full extracts.
        """
        key = "extracts:" + "|".join(sorted(titles))
        data = self._get_json(
            key,
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exlimit": EXTRACT_BATCH,
                "titles": "|".join(titles),
                "format": "json",
                "redirects": 1,
            },
        )
        out: dict[str, str] = {}
        for page in data.get("query", {}).get("pages", {}).values():
            if (text := page.get("extract")) and (title := page.get("title")):
                out[title] = text
        return out

    def fetch_until_tokens(self, token_budget: int, encode) -> Iterator[Document]:
        """Yield articles until ``token_budget`` tokens have been produced.

        Token-matched to the corpus under test, so the comparison is fair.
        Extract requests are issued concurrently but consumed in submission
        order, so the resulting corpus does not depend on which request
        happens to finish first.
        """
        used = 0
        pool_size = 2_000
        seen: set[str] = set()

        while used < token_budget:
            titles = [t for t in self._titles(pool_size) if t not in seen]
            if not titles:
                pool_size *= 2
                continue

            chunks = [titles[i : i + EXTRACT_BATCH] for i in range(0, len(titles), EXTRACT_BATCH)]
            for chunk in chunks:
                seen.update(chunk)

            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                for result in pool.map(self._extracts, chunks):
                    for title, text in sorted(result.items()):
                        if used >= token_budget:
                            return
                        if len(text) < 500:  # stubs carry no prose worth measuring
                            continue
                        used += len(encode(text))
                        raw = text.encode("utf-8")
                        source_url = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
                        # Also cache under the article URL. Extracts arrive in
                        # batches of 20 keyed by API query, but the manifest
                        # records one row per article and load_corpus looks
                        # documents up by source_url -- without this the whole
                        # control reloads as zero documents.
                        self.cache.put(source_url, raw)
                        yield Document(
                            doc_id=title.replace("/", "_"),
                            form_type="wikipedia",
                            source_url="https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                            raw_bytes=len(raw),
                            sha256=sha256_of(raw),
                            text=text,
                        )
            pool_size *= 2

    def close(self) -> None:
        self._client.close()
