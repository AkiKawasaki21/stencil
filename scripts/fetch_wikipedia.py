#!/usr/bin/env python3
"""Fetch the negative control: unrelated Wikipedia prose, token-matched.

    python scripts/fetch_wikipedia.py --match-corpus --email you@example.com

CLAUDE.md 4.4 asks for ~100 random articles. This takes a TOKEN BUDGET
instead, defaulting to the EDGAR corpus's own token count, because coverage at
K >= 2 rises with corpus size -- so a smaller control would look clean for the
wrong reason. See stencil/measure.py::coverage_vs_n.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stencil.corpus import RESULTS_DIR  # noqa: E402
from stencil.tokenize import encode  # noqa: E402
from stencil.wikipedia import WikipediaFetcher  # noqa: E402

FIELDS = [
    "doc_id",
    "form_type",
    "entity_id",
    "filed_date",
    "source_url",
    "raw_bytes",
    "text_bytes",
    "n_tokens",
    "sha256",
]


def edgar_token_total() -> int:
    manifest = RESULTS_DIR / "corpus_manifest.csv"
    if not manifest.exists():
        raise SystemExit("run scripts/fetch_edgar.py first, or pass --tokens")
    with manifest.open(encoding="utf-8") as fh:
        return sum(int(r["n_tokens"]) for r in csv.DictReader(fh))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, default=0, help="token budget")
    ap.add_argument(
        "--match-corpus", action="store_true", help="match the EDGAR corpus token count exactly"
    )
    ap.add_argument("--email", default=os.environ.get("STENCIL_CONTACT_EMAIL", ""))
    args = ap.parse_args()

    if not args.email:
        ap.error("pass --email or set $STENCIL_CONTACT_EMAIL")
    budget = edgar_token_total() if args.match_corpus else args.tokens
    if budget <= 0:
        ap.error("pass --tokens N or --match-corpus")

    print(f"token budget: {budget:,}", file=sys.stderr)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fetcher = WikipediaFetcher(contact_email=args.email)
    out = RESULTS_DIR / "control_manifest.csv"
    n = total = 0
    try:
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for doc in fetcher.fetch_until_tokens(budget, encode):
                nt = len(encode(doc.text))
                n += 1
                total += nt
                w.writerow(
                    {
                        "doc_id": doc.doc_id,
                        "form_type": doc.form_type,
                        "entity_id": "",
                        "filed_date": "",
                        "source_url": doc.source_url,
                        "raw_bytes": doc.raw_bytes,
                        "text_bytes": doc.text_bytes,
                        "n_tokens": nt,
                        "sha256": doc.sha256,
                    }
                )
                if n % 250 == 0:
                    print(
                        f"  {n} articles, {total:,}/{budget:,} tokens", file=sys.stderr, flush=True
                    )
    finally:
        fetcher.close()
    print(f"{n} articles, {total:,} tokens -> {out}", file=sys.stderr)
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())
