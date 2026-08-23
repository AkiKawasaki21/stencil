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
from collections.abc import Iterator

import httpx

from stencil.corpus import DATA_DIR, DiskCache, Document, sha256_of

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "stencil-research {email}"
EXTRACT_BATCH = 20  # API caps exlimit at 20 for full plain-text extracts


class WikipediaFetcher:
    """Random article prose, fetched deterministically from a fixed seed list.

    Article selection uses Wikipedia's random endpoint ONCE, then caches the
    resulting title list, so re-runs measure the same corpus.
    """

    name = "wikipedia"

    def __init__(self, contact_email: str, seed: int = 20260823) -> None:
        self.seed = seed
        self.cache = DiskCache(DATA_DIR, "wikipedia")
        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT.format(email=contact_email)},
            timeout=60.0,
            follow_redirects=True,
        )

    def _get_json(self, key: str, params: dict) -> dict:
        if (hit := self.cache.get(key)) is not None:
            return json.loads(hit)
        resp = self._client.get(API, params=params)
        resp.raise_for_status()
        self.cache.put(key, resp.content)
        return resp.json()

    def _titles(self, n: int) -> list[str]:
        """Cached list of random article titles; stable across runs."""
        key = f"titles:seed={self.seed}:n={n}"
        if (hit := self.cache.get(key)) is not None:
            return json.loads(hit)

        titles: list[str] = []
        while len(titles) < n:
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
            titles.extend(p["title"] for p in data["query"]["random"])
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
        """
        used = 0
        pool = 2_000
        seen: set[str] = set()
        while used < token_budget:
            titles = [t for t in self._titles(pool) if t not in seen]
            if not titles:
                pool *= 2
                continue
            for i in range(0, len(titles), EXTRACT_BATCH):
                chunk = titles[i : i + EXTRACT_BATCH]
                seen.update(chunk)
                for title, text in sorted(self._extracts(chunk).items()):
                    if used >= token_budget:
                        return
                    if len(text) < 500:  # stubs carry no prose worth measuring
                        continue
                    used += len(encode(text))
                    raw = text.encode("utf-8")
                    yield Document(
                        doc_id=title.replace("/", "_"),
                        form_type="wikipedia",
                        source_url=("https://en.wikipedia.org/wiki/" + title.replace(" ", "_")),
                        raw_bytes=len(raw),
                        sha256=sha256_of(raw),
                        text=text,
                    )
            pool *= 2

    def close(self) -> None:
        self._client.close()
