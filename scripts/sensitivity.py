#!/usr/bin/env python3
"""Sensitivity of the headline number to the shingle window W.

W is a floor on what counts as repetition: nothing shorter than W tokens can
ever be detected. In the W=32 run the span-length distribution PEAKS in the
32-64 bucket, i.e. against the floor -- strong evidence that the distribution
is being truncated and that shorter boilerplate is going uncounted.

A single headline number chosen at one W is therefore not a fact about the
corpus, it is a fact about the corpus AND the parameter. This sweep makes that
dependence explicit rather than burying it.

    python scripts/sensitivity.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stencil.corpus import RESULTS_DIR  # noqa: E402
from stencil.measure import build_doc_frequency, measure  # noqa: E402

WINDOWS = [(8, 4), (16, 4), (16, 8), (32, 8), (64, 8), (128, 16)]
KS = (2, 10, 100)


def main() -> int:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mr", Path(__file__).with_name("measure_redundancy.py")
    )
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)

    docs = mr.load_corpus(RESULTS_DIR / "corpus_manifest.csv", "edgar", is_html=True)
    print(f"{len(docs)} docs, {sum(len(t) for _, t in docs):,} tokens", file=sys.stderr)

    out = RESULTS_DIR / "sensitivity_w.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["window_w", "stride", "distinct_shingles"] + [f"pct_covered_k{k}" for k in KS])
        for win, stride in WINDOWS:
            df = build_doc_frequency(docs, win, stride)
            m = measure(docs, df.counts(), ks=KS, w=win, stride=stride, keep_spans_at_k=-1)
            row = [win, stride, len(df)] + [f"{100 * m.coverage(k):.4f}" for k in KS]
            w.writerow(row)
            print(
                f"  W={win:<4} stride={stride:<3} "
                + "  ".join(f"K={k}:{100 * m.coverage(k):6.2f}%" for k in KS),
                file=sys.stderr,
                flush=True,
            )
    print(f"-> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
