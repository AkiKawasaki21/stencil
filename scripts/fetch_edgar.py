#!/usr/bin/env python3
"""Fetch 10-K primary documents from SEC EDGAR into the local cache.

Writes results/corpus_manifest.csv -- the provenance record that makes
"reproduce it yourself" a real claim rather than a hopeful one. Every row
carries the source URL and the SHA-256 of the exact bytes measured.

    python scripts/fetch_edgar.py --limit 500 --email you@example.com

SEC requires a descriptive User-Agent with a contact email. Downloads are
cached under data/, so re-running is free and offline.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import tiktoken

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stencil.corpus import RESULTS_DIR  # noqa: E402
from stencil.edgar import EdgarFetcher  # noqa: E402

MANIFEST_FIELDS = [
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=500, help="number of filings (default: 500)")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--quarter", type=int, default=1)
    ap.add_argument("--form", default="10-K")
    ap.add_argument(
        "--email",
        default=os.environ.get("STENCIL_CONTACT_EMAIL", ""),
        help="contact email for the SEC User-Agent header (or $STENCIL_CONTACT_EMAIL)",
    )
    args = ap.parse_args()

    if not args.email:
        ap.error("SEC requires a contact email: pass --email or set $STENCIL_CONTACT_EMAIL")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("o200k_base")
    fetcher = EdgarFetcher(
        contact_email=args.email, year=args.year, quarter=args.quarter, form_type=args.form
    )

    manifest = RESULTS_DIR / "corpus_manifest.csv"
    n = 0
    try:
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            for doc in fetcher.fetch(args.limit):
                n += 1
                writer.writerow(
                    {
                        "doc_id": doc.doc_id,
                        "form_type": doc.form_type,
                        "entity_id": doc.entity_id,
                        "filed_date": doc.filed_date,
                        "source_url": doc.source_url,
                        "raw_bytes": doc.raw_bytes,
                        "text_bytes": doc.text_bytes,
                        "n_tokens": len(enc.encode(doc.text)),
                        "sha256": doc.sha256,
                    }
                )
                if n % 25 == 0:
                    print(f"  {n}/{args.limit} fetched", file=sys.stderr, flush=True)
    finally:
        fetcher.close()

    print(f"{n} documents -> {manifest}", file=sys.stderr)
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())
