#!/usr/bin/env python3
"""Measure cross-document verbatim redundancy and price it.

    python scripts/measure_redundancy.py

Reads the corpus cached by scripts/fetch_edgar.py and writes every number this
repo claims into results/ as CSV. Nothing is reported that is not in a file.

Outputs:
    results/coverage_by_form.csv        totals and % covered at K=2,10,100
    results/span_length_distribution.csv
    results/top_50_spans.txt            longest repeated spans, for eyeballing
    results/cost_summary.csv            naive / ideal-cache / addressable
    results/df_histogram.csv            how widely each repeated token repeats
    results/coverage_vs_n.csv           coverage as a function of corpus size
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stencil import pricing  # noqa: E402
from stencil.corpus import DATA_DIR, RESULTS_DIR, DiskCache  # noqa: E402
from stencil.extract import primary_html_to_text  # noqa: E402
from stencil.measure import build_doc_frequency, coverage_vs_n, measure  # noqa: E402
from stencil.shingle import DEFAULT_STRIDE, DEFAULT_W  # noqa: E402
from stencil.tokenize import decode, encode_cached  # noqa: E402

KS = (2, 10, 100)
TOKEN_CACHE = DATA_DIR / "tokens"


def load_corpus(manifest: Path, namespace: str, is_html: bool) -> list[tuple[str, np.ndarray]]:
    """Rebuild the corpus from the manifest and the on-disk cache. No network.

    The token cache is consulted BEFORE extraction, not after. Extraction is
    the expensive step -- stripping HTML and inline XBRL from 500 filings of
    ~2 MB each costs about two minutes -- and it is pure overhead once the
    tokens it produced are already on disk.
    """
    cache = DiskCache(DATA_DIR, namespace)
    token_dir = TOKEN_CACHE / namespace
    docs: list[tuple[str, np.ndarray]] = []

    with manifest.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            doc_id = row["doc_id"]
            cached = token_dir / f"{doc_id}.npy"
            if cached.exists():
                docs.append((doc_id, np.load(cached)))
                continue

            raw = cache.get(row["source_url"])
            if not raw:
                continue
            text = raw.decode("utf-8", errors="replace")
            if is_html:
                text = primary_html_to_text(text)
            docs.append((doc_id, encode_cached(text, token_dir, doc_id)))
    return docs


def write_coverage(m, path: Path, label: str) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["corpus", "n_docs", "total_tokens", "distinct_shingles", "window_w", "stride"]
            + [f"pct_covered_k{k}" for k in KS]
            + [f"covered_tokens_k{k}" for k in KS]
        )
        w.writerow(
            [label, m.n_docs, m.total_tokens, m.n_distinct_shingles, m.w, m.stride]
            + [f"{100 * m.coverage(k):.4f}" for k in KS]
            + [m.covered_tokens(k) for k in KS]
        )


def write_span_distribution(m, path: Path) -> None:
    lengths = Counter(s.length for s in m.spans[2])
    buckets = [
        (0, 32),
        (32, 64),
        (64, 128),
        (128, 256),
        (256, 512),
        (512, 1024),
        (1024, 4096),
        (4096, 1 << 30),
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["min_tokens", "max_tokens", "n_spans", "total_tokens"])
        for lo, hi in buckets:
            sel = {length: c for length, c in lengths.items() if lo <= length < hi}
            w.writerow(
                [
                    lo,
                    hi if hi < (1 << 30) else "",
                    sum(sel.values()),
                    sum(length * c for length, c in sel.items()),
                ]
            )


def write_top_spans(m, docs, path: Path, n: int = 50) -> None:
    by_doc = dict(docs)
    top = sorted(m.spans[2], key=lambda s: s.length, reverse=True)[:n]
    with path.open("w", encoding="utf-8") as fh:
        fh.write(f"# {n} longest verbatim spans repeated across >= 2 documents\n")
        fh.write("# Read these. If they are XML attributes, base64 or navigation\n")
        fh.write("# furniture rather than legal prose, extraction has failed even\n")
        fh.write("# though the pipeline ran.\n\n")
        for i, s in enumerate(top, 1):
            text = decode(by_doc[s.doc_id][s.start : s.end])
            head = f"[{i}] {s.length} tokens  doc={s.doc_id}  pos={s.start}:{s.end}"
            fh.write(f"{'=' * 78}\n{head}\n")
            fh.write(f"{'=' * 78}\n{text}\n\n")


def write_costs(m, path: Path) -> None:
    """Price the corpus per document-frequency bucket.

    K is a reporting threshold, not a pricing input: the cost model consumes
    the full df histogram, because a span shared by 2 filings and one shared
    by 400 are written to cache once each but read once versus 399 times.
    """
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "model",
                "vendor",
                "cache_window",
                "total_tokens",
                "repeated_tokens",
                "n_docs",
                "usd_naive",
                "usd_ideal_cache",
                "usd_addressable_saving",
                "pct_saving",
                "usd_gross_redundancy_do_not_quote",
                "prices_checked",
                "source",
            ]
        )
        repeated = sum(m.df_histogram.values())
        for name in (
            "claude-sonnet-5",
            "claude-opus-5",
            "claude-haiku-4.5",
            "gpt-5.6-terra",
            "gpt-5.6-sol",
            "gpt-5",
        ):
            p = pricing.MODELS[name]
            src = pricing.SOURCE_ANTHROPIC if p.vendor == "anthropic" else pricing.SOURCE_OPENAI
            for window in ("5m", "1h"):
                naive = pricing.cost_naive(m.total_tokens, name)
                ideal = pricing.cost_ideal_cache(m.total_tokens, m.df_histogram, name, window)
                saving = pricing.addressable_saving(m.total_tokens, m.df_histogram, name, window)
                w.writerow(
                    [
                        name,
                        p.vendor,
                        window,
                        m.total_tokens,
                        repeated,
                        m.n_docs,
                        f"{naive:.2f}",
                        f"{ideal:.2f}",
                        f"{saving:.2f}",
                        f"{100 * saving / naive:.2f}" if naive else "0.00",
                        f"{pricing.cost_gross_redundancy(repeated, name):.2f}",
                        pricing.PRICES_CHECKED,
                        src,
                    ]
                )


def write_df_histogram(m, path: Path) -> None:
    """How WIDELY each repeated token repeats -- the input to the cost model."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["document_frequency", "tokens_corpus_wide", "distinct_shared_tokens"])
        for d in sorted(m.df_histogram):
            n = m.df_histogram[d]
            w.writerow([d, n, round(n / d)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--w", type=int, default=DEFAULT_W)
    ap.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = RESULTS_DIR / "corpus_manifest.csv"
    if not manifest.exists():
        print("no corpus: run scripts/fetch_edgar.py first", file=sys.stderr)
        return 1

    print("loading corpus...", file=sys.stderr)
    docs = load_corpus(manifest, "edgar", is_html=True)
    if not docs:
        print("corpus empty", file=sys.stderr)
        return 1
    print(f"  {len(docs)} docs, {sum(len(t) for _, t in docs):,} tokens", file=sys.stderr)

    print("pass 1: document frequency...", file=sys.stderr)
    df = build_doc_frequency(docs, args.w, args.stride)
    print(f"  {len(df):,} distinct shingles", file=sys.stderr)

    print("pass 2: coverage...", file=sys.stderr)
    m = measure(docs, df.counts(), ks=KS, w=args.w, stride=args.stride, n_distinct_shingles=len(df))

    write_coverage(m, RESULTS_DIR / "coverage_by_form.csv", "edgar-10k")
    write_span_distribution(m, RESULTS_DIR / "span_length_distribution.csv")
    write_top_spans(m, docs, RESULTS_DIR / "top_50_spans.txt")
    write_costs(m, RESULTS_DIR / "cost_summary.csv")
    write_df_histogram(m, RESULTS_DIR / "df_histogram.csv")

    print("coverage vs N...", file=sys.stderr)
    sizes = [n for n in (10, 25, 50, 100, 200, 350, 500) if n <= len(docs)]
    with (RESULTS_DIR / "coverage_vs_n.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["corpus", "n_docs", "k", "pct_covered"])
        for n, cov in coverage_vs_n(docs, sizes, k=2, w=args.w, stride=args.stride):
            w.writerow(["edgar-10k", n, 2, f"{100 * cov:.4f}"])

    for k in KS:
        print(f"  K={k:<4} {100 * m.coverage(k):6.2f}% of tokens repeated", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
