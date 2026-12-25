# stencil

**In 500 SEC 10-K filings (43.8M tokens), 5.39% of input tokens sit inside
spans repeated verbatim across at least two other filings. Arranged perfectly
into a cached prefix, that is worth $2.53 of an $87.59 bill — a 2.9% saving.**

That is a smaller number than the idea deserves, and this README explains both
why it is small and the one condition under which it stops being small.

[Move the slider in the browser](https://aleksav.tech/papers/stencil) to see how
the share changes with the length of a match.

Every figure here traces to a CSV in [`results/`](results/). Reproduce it with
`python scripts/fetch_edgar.py && python scripts/measure_redundancy.py`.

---

## The headline, with its caveats attached

| | value | source |
|---|---|---|
| Corpus | 500 10-K filings, 2025 QTR1 | [`corpus_manifest.csv`](results/corpus_manifest.csv) |
| Tokens (`o200k_base`) | 43,796,134 | [`coverage_by_form.csv`](results/coverage_by_form.csv) |
| Repeated across ≥ 2 docs | **5.39%** | [`coverage_by_form.csv`](results/coverage_by_form.csv) |
| Repeated across ≥ 10 docs | 1.32% | " |
| Repeated across ≥ 100 docs | 0.01% | " |
| Cost, no caching (Sonnet 5) | $87.59 | [`cost_summary.csv`](results/cost_summary.csv) |
| Cost, ideal provider caching (5m) | $85.06 | " |
| **Addressable saving** | **$2.53 (2.89%)** | " |
| Same, 1-hour cache window | $1.41 (1.61%) | " |

Prices checked 2026-08-23 against
[Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) and
[OpenAI](https://developers.openai.com/api/docs/pricing); see
[`stencil/pricing.py`](stencil/pricing.py). Sonnet 5 and gpt-5.6-terra both
bill $2.00/MTok input and $0.20/MTok cached, but they are not interchangeable:
Anthropic charges a 1.25x premium to *write* a 5-minute cache entry and OpenAI
publishes no separate write price, so OpenAI comes out slightly ahead at 3.32%.

### Why the saving is so much smaller than the redundancy

Two reasons, and the second is the interesting one.

**Cache hits are already cheap.** Both providers price a cache hit at 0.1x base
input, so eliminating a repeated token is worth at most 0.9x its input price —
and only if it was not already being cached. A write-up claiming "5.4% of
tokens are boilerplate, worth $4.72" would be overstating the achievable win.

**The repetition is pairwise, not universal.** Cache economics depend entirely
on how *widely* a span repeats: shared content is written once whether two
documents or four hundred use it, but it is read once versus 399 times. In this
corpus ([`df_histogram.csv`](results/df_histogram.csv)) **68.8% of repeated
tokens are shared by five documents or fewer**, 46% by exactly two, and the
most widely shared span reaches only 101 of 500 filings. There is no universal
prefix to hoist.

This distinction is worth stating because the obvious cost model gets it wrong.
Treating all repeated tokens as one shared prefix read by every document — the
natural simplification — gave $4.24 (4.84%) on this same data. Pricing each
span by its actual document frequency gives **$2.53 (2.89%)**. The simplified
model overstated the saving by 68%.

**stencil does not beat provider prompt caching. stencil is a way of reaching
it.** The claim worth making is that the ideal prefix arrangement is unreachable
by hand at corpus scale — not that there is a cheaper billing path. See
[`PRIOR_ART.md`](PRIOR_ART.md) §3.

Even $2.53 is a ceiling, not a forecast. The model does not charge for the
minimum cacheable prefix length providers enforce (roughly a thousand tokens —
most spans here are shorter, so they are not individually cacheable at all), nor
for the fact that a cache entry must be a contiguous exact prefix, which in a
corpus of small filer families means many distinct prefixes each read by few
documents. Both push the real number down.

---

## Three findings that matter more than the headline number

### 1. The number is a parameter choice as much as a measurement

A shingle window `W` is a floor on detectable repetition: nothing shorter than
`W` tokens can ever be found. At the brief's default `W=32` the span-length
distribution *peaks against that floor*, which means the distribution is being
truncated. Sweeping `W` ([`sensitivity_w.csv`](results/sensitivity_w.csv)):

| W | stride | ≥2 docs | ≥10 docs | ≥100 docs |
|---:|---:|---:|---:|---:|
| 8 | 4 | **28.34%** | 10.43% | 3.87% |
| 16 | 4 | 15.55% | 4.09% | 1.04% |
| 16 | 8 | 10.09% | 2.48% | 0.12% |
| 32 | 8 | **5.39%** | 1.32% | 0.01% |
| 64 | 8 | 3.07% | 0.84% | 0.00% |
| 128 | 16 | 1.31% | 0.14% | 0.00% |

**The headline moves 21x across reasonable parameter choices.** Anyone quoting
a single redundancy percentage without stating `W` is quoting nothing.

Stride matters too, and separately: it is a *recall* parameter, since a span is
only detected when a window start lands inside it. `W=16` scores 15.55% at
stride 4 but 10.09% at stride 8 — same text, same window, 1.5x apart. Both of
the brief's defaults sit at the conservative end, so **5.39% is a lower bound.**

Which end of that range is real is not a question the corpus can answer alone.
That is what the negative control is for — see *Validity* below.

### 2. Coverage has not saturated at 500 documents

[`coverage_vs_n.csv`](results/coverage_vs_n.csv), at `K=2`:

| docs | 10 | 25 | 50 | 100 | 200 | 350 | 500 |
|---|---|---|---|---|---|---|---|
| covered | 0.65% | 1.54% | 2.01% | 2.58% | 2.98% | 4.04% | **5.39%** |

Still climbing, and steepening. 500 filings is one-tenth of the 5,261 10-Ks in
2025 QTR1 alone. The measured redundancy of a corpus is partly a fact about its
size, so this figure is a floor for anyone operating at real corpus scale — and
the honest way to read it is "5.39% *at N=500*", never "5.39% for 10-K filings".

### 3. The redundancy is concentrated in filer families, not spread evenly

Reading [`top_50_spans.txt`](results/top_50_spans.txt), the longest repeated
spans are not generic SEC language. They are:

- **1,472 tokens** shared across eight AmeriCredit / GM Financial auto-loan ABS
  trusts — an identical cover page, differing only in trust number.
- **2,304 tokens** of CMBS pooling-and-servicing-agreement language shared
  between Wachovia and COBALT commercial mortgage trusts.

This reframes the opportunity. Averaged over all 10-K filers the win is 4.8%;
concentrated within a single sponsor's shelf program it is far larger. **A
corpus-aware compressor is worth much more to one ABS issuer with 400
near-identical trust filings than to a diversified 500-filing portfolio.** That
is a narrower product than "compress SEC filings", and a better one.

---

## Validity

Two controls, because a redundancy measurement that cannot be falsified is
worthless.

- **Synthetic property test.** 100 documents sharing an identical 500-token
  header must recover ~50% coverage. Asserted at K=2, 10 and 100 in
  [`tests/test_shingle.py`](tests/test_shingle.py).
- **Negative control.** Unrelated Wikipedia prose, matched on *token count*
  rather than article count, because coverage rises with corpus size and a
  smaller control would look clean for the wrong reason. Full results in
  [`control_comparison.csv`](results/control_comparison.csv).

Both corpora at 1,780,196 tokens (1,994 articles vs 21 filings):

| W | stride | EDGAR | control | gap | ratio |
|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 12.07% | 2.33% | 9.73pp | 5.2x |
| 16 | 8 | 2.96% | 0.62% | 2.35pp | 4.8x |
| 32 | 8 | 1.43% | 0.35% | 1.08pp | 4.1x |
| 64 | 8 | 0.80% | 0.20% | 0.60pp | 4.0x |

Two things follow.

**The tripwire passes.** Unrelated prose scores 0.35% at the default window,
nowhere near the ~40% that would mean the measurement was broken. The control
is not *zero*, and should not be — ordinary English does recur verbatim.

**The window sensitivity is a property of the method, not of SEC filings.** The
EDGAR-to-control ratio holds at 4–5x across a 15x swing in the raw percentages.
So the 21x range in the sensitivity table above is mostly the shingle window
behaving as shingle windows do on any prose; the corpus-specific signal is a
stable multiple above that floor. That is a more useful thing to know than any
single percentage, and it is why the control matters more at `W=8` — where an
eight-token window is about six words and ordinary phrasing recurs freely —
than at `W=32`, where a verbatim collision between unrelated articles is
essentially impossible.

Two limits on this comparison, both stated rather than buried. The control is
1.78M tokens against the corpus's 43.8M, so it caps the matched comparison at
21 filings rather than 500 — it validates the method, not the magnitude of the
headline. And at equal token counts the control holds ~100x more documents than
the corpus (a 10-K averages ~88,000 tokens, a Wikipedia article ~800), and more
documents means more chances for a shingle to reach `K` distinct ones. **That
bias runs in the control's favour** — it should over-report. A low control
number despite the handicap is a stronger result, not a weaker one.

### Determinism

Windows are hashed with `blake2b`, never Python's `hash()`, which is randomised
per process by `PYTHONHASHSEED`. This is asserted across a real process
boundary in [`tests/test_shingle.py`](tests/test_shingle.py). Re-running the
measurement over the same cache produces byte-identical CSVs.

---

## What had to be fixed for the number to mean anything

Three data-quality problems, each of which would have inflated the result:

**The obvious fetch path measures the wrong thing.** A complete EDGAR
submission text file is mostly not the filing. On one 10-K (16,514,949 bytes,
102 `<DOCUMENT>` sections): XBRL XML 23.4%, base64 GRAPHIC 23.3%, ZIP blob
22.0%, the actual 10-K 12.1%. After stripping HTML, **readable prose is 3.08%
of the file.** Tokenising that measures us-gaap taxonomy redundancy — which is
near-identical across filers — and would have produced a large, meaningless
number. stencil resolves the primary document through the submissions API
instead: 2.0 MB per filing rather than 16.5 MB.

**Inline XBRL hides more of the same inside the primary document.** Modern
10-Ks carry an `<ix:header>` block of taxonomy metadata — 17,288 characters on
the filing above, byte-identical across essentially every filer. Discarded in
[`stencil/extract.py`](stencil/extract.py), while `<ix:nonFraction>` wrappers
around real reported values are unwrapped rather than dropped.

**EDGAR lists the same document more than once.** A combined filing (American
Electric Power and its utility subsidiaries) is one 10-K covering several
registrants, with one `form.idx` row per CIK. Before deduplication a 456-row
sample held 13 duplicate hashes, and one CIK appeared six times. A duplicate is
trivially 100% redundant against itself; the first trial run reported 8.12%
where the deduplicated corpus reports 5.39%. Deduplicated by accession and by
SHA-256 in [`stencil/edgar.py`](stencil/edgar.py).

---

## Reproducing

```bash
uv sync --extra dev
python scripts/fetch_edgar.py --limit 500 --email you@example.com
python scripts/measure_redundancy.py
python scripts/sensitivity.py
python scripts/fetch_wikipedia.py --tokens 1780000 --email you@example.com
python scripts/measure_control.py
```

SEC requires a descriptive `User-Agent` carrying a contact email, and the
format is strict: `name email` works, `name (https://project.url) email`
returns 403 on every request. Downloads are cached under `data/` (gitignored,
~1.7 GB for 500 filings), so re-runs do no network I/O.

## Architecture

```
stencil/
  pricing.py     input-token prices, checked 2026-08-23, with sources
  shingle.py     blake2b window hashing + coverage        (pure, no I/O)
  measure.py     two-pass measurement                     (corpus-agnostic)
  extract.py     HTML + inline-XBRL -> plain text
  corpus.py      CorpusFetcher protocol + content cache
  edgar.py       SEC EDGAR fetcher
  wikipedia.py   negative-control fetcher
  tokenize.py    tiktoken with an on-disk cache
```

Adding a corpus (CourtListener, ACRIS, USPTO) means writing one module that
yields `Document` objects. Nothing downstream changes.

CPU only. No GPU, no model inference anywhere in the measurement path.

## Scope

Phase 0 (measurement) only. The compressor is not built, and on this evidence
the case for building it rests on the concentration finding above rather than
on the corpus-wide average. See [`CLAUDE.md`](CLAUDE.md) for the full brief and
[`PRIOR_ART.md`](PRIOR_ART.md) for what is and is not novel here.

MIT licensed. Made by [Aleksa Vujosevic](https://aleksav.tech).
