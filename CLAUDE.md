# stencil

Lossless, deterministic, corpus-aware context compression for high-volume US
document + LLM pipelines.

Owner: Aleksa (github: AkiKawasaki21). This file is the standing brief. Read it
before doing anything. If a decision contradicts this file, stop and ask.

---

## 1. The thesis, in one paragraph

Sending business documents to an LLM API is expensive, and most of what you're
paying for is text you already sent. SEC filings, commercial leases, loan
documents, title reports and court filings are full of legal boilerplate that
repeats **verbatim** across thousands of documents in the same corpus. Existing
prompt-compression tools ignore this: they look at one prompt at a time and
delete words they guess are unimportant. stencil takes the opposite approach —
it mines the spans that repeat across the whole corpus, sends each one once into
a cacheable prefix, and sends only the per-document delta afterward. Nothing is
deleted. Reconstruction is byte-exact.

**The one-line differentiator: the unit of compression is the corpus, not the
prompt.**

---

## 2. Prior art, and why this isn't it

| Method | What it does | Why it fails for regulated documents |
|---|---|---|
| LLMLingua / LongLLMLingua / LLMLingua-2 (Microsoft) | Small LM scores token perplexity, deletes low-perplexity tokens | Lossy, non-deterministic, needs GPU inference, corrupts structured content |
| Selective Context | Drops whole low-information sentences | Lossy; can't drop a clause from a lease |
| RECOMP | Trains a summarizer to compress retrieved context | Lossy and task-specific |
| Provider prompt caching | Caches a repeated prefix, bills it cheaper | Only helps if you already arranged the repeated text into a stable prefix — nobody does this at corpus scale. **This is the honest baseline we must beat.** |

stencil is **lossless, deterministic, CPU-only, model-agnostic**. In legal,
lending, insurance and real estate, "the compressor decided that clause was
unimportant" is a liability event, not a feature. That constraint is the moat.

Write a `PRIOR_ART.md` early with real citations. Do not overstate novelty.

---

## 3. Phases

**Phase 0 — Measure. This is the entire current scope.**
Quantify how much verbatim redundancy actually exists in public US document
corpora, and what it costs. Nothing else gets built until this produces a number.

**Phase 1 — Compressor.** Template mining, delta encoding, cacheable prefix
packing. Only if Phase 0's number is large.

**Phase 2 — Benchmark.** Four arms against real extraction tasks.

**Do not start Phase 1 or 2. Do not scaffold them. Phase 0 only.**

---

## 4. Phase 0 spec

### 4.1 Corpora
All free, all public, all US. Start with SEC EDGAR only.

- **SEC EDGAR** (start here): pull the quarterly form index from
  `https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{q}/form.idx`,
  filter to `10-K`, then fetch each filing from `https://www.sec.gov/Archives/{filename}`.
  SEC requires a descriptive `User-Agent` header with a contact email or they
  will block you. Rate limit to under 10 requests/second; sleep 0.15s between
  requests. Cache every download to `data/` so we never re-fetch.
- Later, same pipeline, different fetcher: CourtListener/RECAP, NYC ACRIS,
  USPTO full text. Build the fetcher interface so adding one is a new file, not
  a refactor.

### 4.2 The measurement
`scripts/measure_redundancy.py`

1. Tokenize each document with `tiktoken` (`o200k_base`). Keep token offsets so
   we can map back to character spans.
2. Shingle: sliding windows of W tokens (default W=32, stride 8). Hash each
   shingle to 64 bits.
3. Pass 1 — document frequency: build `hash -> (last_doc_id, doc_count)`.
   Increment `doc_count` only when `last_doc_id != current_doc_id`, so repeats
   inside one document don't inflate it. One entry per distinct shingle keeps
   memory bounded.
4. Pass 2 — coverage: for each document, mark every token position covered by a
   shingle whose `doc_count >= K`. Report coverage at K = 2, 10, 100.
5. Report, broken out by form type:
   - total tokens
   - % of tokens inside spans repeated across >= K documents
   - length distribution of repeated spans
   - the 50 longest repeated spans, with text, dumped for eyeballing

### 4.3 The dollar figure
`stencil/pricing.py` — a small config module holding input-token prices per
model, **with a comment stating the date the prices were checked and a link to
the provider's pricing page**. Do not hardcode prices into scripts. Do not guess
prices — look them up and cite where they came from. Compute:

> "For a corpus of N documents, X% of input tokens are verbatim-repeated
> boilerplate, costing $Y at {model} pricing."

### 4.4 Sanity checks
- Property test: shingling + coverage on a synthetic corpus where you *know* the
  answer (e.g. 100 docs sharing an identical 500-token header) must recover
  ~the right coverage. Use `hypothesis` or plain parametrized pytest.
- Sanity test: on 100 random Wikipedia articles, cross-document coverage should
  be low. If a corpus of unrelated prose shows 40% redundancy, the measurement
  is broken.

---

## 5. Repo structure

```
stencil/
  CLAUDE.md              <- this file
  README.md              <- headline number first, architecture last
  PRIOR_ART.md
  LICENSE                <- MIT
  pyproject.toml
  stencil/
    __init__.py
    pricing.py
    shingle.py           <- hashing + coverage, pure functions, no I/O
  scripts/
    fetch_edgar.py
    measure_redundancy.py
  tests/
    test_shingle.py
  results/               <- committed CSVs + figures
  data/                  <- gitignored, cached downloads
```

---

## 6. Rules of engagement

- **Plan before code.** Propose the plan, wait for approval, then build.
- **Small first.** 500 filings end-to-end before 5,000. Never start with the
  full corpus.
- **Every number in the README traces to a committed CSV in `results/`.** No
  claim without a file behind it.
- **Byte-exactness is non-negotiable** once Phase 1 starts. Bake it into the
  tests now.
- **Report bad news.** If EDGAR 10-Ks turn out to be only 8% redundant, the
  README says 8% and explains what that means. A repo with an honest negative
  result beats a repo with a fake win.
- CPU only. No GPU, no model inference in the measurement or compression path —
  that's a selling point, not a limitation.
- Commit per logical step with real messages. Push often.
- Python 3.12, `uv` or venv, ruff for lint, pytest for tests.

## 7. Definition of done for Phase 0

A pushed public repo where a stranger can read the README, see one large
number in the first two sentences, click through to the CSV that produced it,
and run `python scripts/measure_redundancy.py` to reproduce it themselves.
