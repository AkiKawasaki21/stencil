# Prior art

stencil is a small idea with a lot of neighbours. This file states what is
already known, so that the README's claim can be narrow and defensible rather
than broad and wrong.

**Short version.** Nothing here is a new algorithm. Cross-document
deduplication, shingling and shared-dictionary compression are decades old.
What is unusual is the *application*: pointing corpus-scale exact
deduplication at LLM prompt construction, and refusing to delete anything.

---

## 1. Prompt compression (the closest neighbours, and lossy)

| Work | Method | Why it does not fit regulated documents |
|---|---|---|
| **LLMLingua** — Jiang, Wu, Lin, Yang, Qiu. *Compressing Prompts for Accelerated Inference of Large Language Models*, EMNLP 2023. [arXiv:2310.05736](https://arxiv.org/abs/2310.05736) | Small LM scores token perplexity; a budget controller and iterative token-level compression drop low-information tokens. Reports up to 20x compression. | Lossy and non-deterministic. Requires GPU inference in the compression path. |
| **LongLLMLingua** — Jiang et al., ACL 2024. [arXiv:2310.06839](https://arxiv.org/abs/2310.06839) | Question-aware compression and document reordering for long-context RAG. | Lossy; compression depends on the query, so the same document compresses differently per request. |
| **LLMLingua-2** — Pan et al., ACL 2024 Findings. [arXiv:2403.12968](https://arxiv.org/abs/2403.12968) | Distils GPT-4 compression into a BERT-scale token classifier. Faster and task-agnostic. | Still lossy, still learned, still deletes tokens. |
| **Selective Context** — Li et al., EMNLP 2023. [arXiv:2310.06201](https://arxiv.org/abs/2310.06201) | Drops whole low-self-information lexical units. | Cannot drop a clause from a lease. |
| **RECOMP** — Xu, Shi, Choi. ICLR 2024. [arXiv:2310.04408](https://arxiv.org/abs/2310.04408) | Trains extractive and abstractive compressors for retrieved documents. | Lossy and task-specific; abstractive summaries are unverifiable against the source. |

All five share one property that rules them out here: **the compressor decides
what matters.** In legal, lending, insurance and real estate work, a tool that
silently drops a clause is a liability event, not a feature. That constraint is
the reason stencil is restricted to exact, reversible transformations — and it
is also why stencil cannot claim their compression ratios.

## 2. Deduplication and shingling (where the actual technique comes from)

stencil's measurement is textbook near-duplicate detection. It should not be
presented as novel.

- **Broder**, *On the resemblance and containment of documents*, SEQUENCES
  1997 — w-shingling and MinHash. The shingle-and-hash pass in
  `stencil/shingle.py` is this, with an exact document-frequency count in place
  of a similarity estimate.
- **Muthitacharoen, Chen, Mazières**, *A Low-Bandwidth Network File System*,
  SOSP 2001 — content-defined chunking: send chunk hashes, transmit only chunks
  the peer lacks. This is structurally the same trade stencil proposes, one
  layer up.
- **Lee, Ippolito, Nystrom, Zhang, Eck, Callison-Burch, Carlini**,
  *Deduplicating Training Data Makes Language Models Better*, ACL 2022.
  [arXiv:2107.06499](https://arxiv.org/abs/2107.06499) — finds long verbatim
  substrings repeated across a training corpus and removes them. **This is the
  nearest ancestor.** The mining problem is essentially identical; only the
  purpose differs (they delete duplicates from training data, stencil hoists
  them into a reusable prefix at inference time).
- **Zstandard dictionary compression** — training one dictionary over a corpus
  so that each small file compresses against shared context. The same insight,
  in a domain where it is completely standard: *the corpus is the unit of
  compression, not the file.*

If stencil has a contribution, it is not the mining. It is noticing that LLM
billing makes this old trade newly valuable, and that the lossless constraint
is what a regulated pipeline actually requires.

## 3. Provider prompt caching (the honest baseline)

This is what stencil must be compared against, and it is strong.

Prices checked **2026-08-23** —
[Anthropic](https://platform.claude.com/docs/en/about-claude/pricing),
[OpenAI](https://developers.openai.com/api/docs/pricing).

| Operation | Anthropic multiplier | Example (Claude Sonnet 5) |
|---|---|---|
| Base input | 1x | $2.00 / MTok |
| 5-minute cache write | 1.25x | $2.50 / MTok |
| 1-hour cache write | 2x | $4.00 / MTok |
| **Cache read (hit)** | **0.1x** | **$0.20 / MTok** |

OpenAI's GPT-5.x line prices cached input at the same 1/10 ratio (gpt-5.6-sol
$4.00 input / $0.40 cached; gpt-5.6-terra $2.00 / $0.20).

Three consequences that the README must not paper over:

1. **A cache hit already costs 10% of base input.** So the value of eliminating
   a repeated token is *not* its full input price — it is the 0.9x difference,
   and only if the token was not already being cached. Any write-up quoting
   "X% of tokens are repeated, worth $Y" as a saving overstates it by roughly
   an order of magnitude.
2. **A 1-hour cached prefix costs 2x to write and must be read twice inside the
   hour to break even.** Batch pipelines with poor prefix locality can pay
   *more* with caching than without. This is a genuine, measurable gap.
3. **stencil does not beat provider caching. stencil is a way of reaching it.**
   The claim is that the ideal arrangement is unreachable by hand at corpus
   scale, not that there is a cheaper billing path.

## 4. An unresolved risk, stated before anyone has to find it

Provider caches require a **contiguous, exact prefix** above a minimum length.
Verbatim spans in real filings are scattered through the document, interleaved
with per-filing text. Hoisting them into a prefix therefore **reorders what the
model reads**.

Reconstruction stays byte-exact — that is a property of the bytes, and it is
testable. But "the model behaves the same on a reordered prompt" is a different
claim, it is *not* implied by byte-exactness, and it is currently unproven.
Measuring it is the entire job of Phase 2. Until then, stencil should be
described as lossless **with respect to reconstruction**, and nothing stronger.
