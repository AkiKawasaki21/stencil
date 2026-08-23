#!/usr/bin/env python3
"""Compare EDGAR against the negative control at MATCHED TOKEN COUNTS.

    python scripts/measure_control.py

The tripwire from CLAUDE.md 4.4: unrelated prose must show low cross-document
redundancy. If 100 random Wikipedia articles came back at 40%, the measurement
would be broken and every number in this repo void.

Matched on tokens rather than documents. A 10-K averages ~88,000 tokens and a
Wikipedia article ~800, so equal document counts would compare two wildly
different volumes of text -- and since coverage at K >= 2 rises with corpus
size, that alone would make the control look clean.

One asymmetry survives token-matching and is worth naming: at equal token
counts the control has ~100x MORE documents than the corpus, and more
documents means more chances for a shingle to appear in K distinct ones. The
bias therefore runs in the control's favour -- it should over-report, not
under-report. A low control number despite that handicap is a stronger result,
not a weaker one.

Writes results/control_comparison.csv.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stencil.corpus import RESULTS_DIR  # noqa: E402
from stencil.measure import coverage_vs_tokens  # noqa: E402

BUDGETS = [100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 20_000_000, 43_796_134]

# The sweep matters more than any single point. At W=32 a verbatim 32-token
# match between unrelated articles is essentially impossible by chance, so the
# control is near-zero whatever the corpus says -- it confirms the pipeline is
# not broken, but it cannot tell us the EDGAR number is meaningful. At W=8 it
# can: an 8-token window is about six words, short enough that ordinary
# English ("in accordance with the terms of") recurs across any large body of
# prose. Whatever the control scores at a given W is the generic-language
# floor; only the gap above it is corpus-specific boilerplate.
WINDOWS = [(8, 4), (16, 8), (32, 8), (64, 8)]


def main() -> int:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mr", Path(__file__).with_name("measure_redundancy.py")
    )
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)

    control_manifest = RESULTS_DIR / "control_manifest.csv"
    if not control_manifest.exists():
        print("run scripts/fetch_wikipedia.py first", file=sys.stderr)
        return 1

    edgar = mr.load_corpus(RESULTS_DIR / "corpus_manifest.csv", "edgar", is_html=True)
    control = mr.load_corpus(control_manifest, "wikipedia", is_html=False)
    edgar_tokens = sum(len(t) for _, t in edgar)
    control_tokens = sum(len(t) for _, t in control)
    print(f"edgar   : {len(edgar):>6} docs  {edgar_tokens:>12,} tokens", file=sys.stderr)
    print(f"control : {len(control):>6} docs  {control_tokens:>12,} tokens", file=sys.stderr)

    ceiling = min(edgar_tokens, control_tokens)
    budgets = [b for b in BUDGETS if b <= ceiling] or [ceiling]
    if budgets[-1] < ceiling:
        budgets.append(ceiling)

    out = RESULTS_DIR / "control_comparison.csv"
    matched = budgets[-1]
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["corpus", "window_w", "stride", "n_docs", "n_tokens", "k", "pct_covered"])

        # Curve at the default window, so the corpora can be compared at every
        # token count they share.
        print("\ncoverage vs corpus size (W=32, stride=8):", file=sys.stderr)
        for label, docs in (("edgar-10k", edgar), ("wikipedia-control", control)):
            for n_docs, n_tokens, cov in coverage_vs_tokens(docs, budgets, k=2):
                w.writerow([label, 32, 8, n_docs, n_tokens, 2, f"{100 * cov:.4f}"])
                print(
                    f"  {label:<18} {n_tokens:>12,} tokens  {100 * cov:6.2f}%",
                    file=sys.stderr,
                    flush=True,
                )

        # Window sweep at the largest matched size. This is the comparison
        # that separates corpus boilerplate from ordinary English.
        print(f"\nwindow sweep, both corpora at {matched:,} tokens:", file=sys.stderr)
        print(f"  {'W':>4} {'stride':>7} {'edgar':>9} {'control':>9} {'gap':>9}", file=sys.stderr)
        for win, stride in WINDOWS:
            scores = {}
            for label, docs in (("edgar-10k", edgar), ("wikipedia-control", control)):
                n_docs, n_tokens, cov = next(
                    iter(coverage_vs_tokens(docs, [matched], k=2, w=win, stride=stride))
                )
                scores[label] = cov
                w.writerow([label, win, stride, n_docs, n_tokens, 2, f"{100 * cov:.4f}"])
            gap = scores["edgar-10k"] - scores["wikipedia-control"]
            print(
                f"  {win:>4} {stride:>7} {100 * scores['edgar-10k']:>8.2f}% "
                f"{100 * scores['wikipedia-control']:>8.2f}% {100 * gap:>8.2f}%",
                file=sys.stderr,
                flush=True,
            )

    if control_tokens < edgar_tokens:
        print(
            f"\nNOTE: control is smaller than the corpus ({control_tokens:,} vs "
            f"{edgar_tokens:,} tokens); comparison capped at {ceiling:,}.",
            file=sys.stderr,
        )
    print(f"-> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
