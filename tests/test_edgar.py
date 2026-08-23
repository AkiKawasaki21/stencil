"""Tests for EDGAR index parsing and submission splitting (no network)."""

from __future__ import annotations

import pytest

from stencil.edgar import IndexRow, parse_form_idx, split_submission_text

# Real lines from 2025/QTR1/form.idx, byte-for-byte.
IDX = (
    "Form Type   Company Name                                                  "
    "CIK         Date Filed  File Name\n"
    "----------------------------------------------------------------------"
    "--------------------------------------------------------\n"
    "10-K             10x Genomics, Inc.                                            "
    "1770787     2025-02-13  edgar/data/1770787/0001770787-25-000013.txt         \n"
    "10-K             1606 CORP.                                                    "
    "1877461     2025-03-31  edgar/data/1877461/0001477932-25-002206.txt         \n"
    "10-K/A           Amended Filing Co, Inc.                                       "
    "1234567     2025-03-01  edgar/data/1234567/0001234567-25-000001.txt         \n"
    "NT 10-K          Late Filer LLC                                                "
    "7654321     2025-03-02  edgar/data/7654321/0007654321-25-000002.txt         \n"
    "10-KT            Transition Co                                                 "
    "1111111     2025-03-03  edgar/data/1111111/0001111111-25-000003.txt         \n"
)


def test_parses_fixed_width_columns():
    rows = parse_form_idx(IDX)
    assert len(rows) == 2
    assert rows[0].cik == "1770787"
    assert rows[0].filed_date == "2025-02-13"
    assert rows[0].filename == "edgar/data/1770787/0001770787-25-000013.txt"


def test_exact_form_match_excludes_amendments_and_notices():
    """10-K/A, NT 10-K and 10-KT are different documents with different
    boilerplate. A prefix match would silently pull them into the corpus."""
    forms = {r.form_type for r in parse_form_idx(IDX)}
    assert forms == {"10-K"}
    assert len(parse_form_idx(IDX, "10-K/A")) == 1
    assert len(parse_form_idx(IDX, "NT 10-K")) == 1


def test_company_names_with_commas_do_not_break_parsing():
    """The reason this is parsed by column offset and not as CSV."""
    assert parse_form_idx(IDX)[0].cik == "1770787"


def test_accession_normalisation():
    row = IndexRow("10-K", "1770787", "2025-02-13", "edgar/data/1770787/0001770787-25-000013.txt")
    assert row.accession == "000177078725000013"
    assert row.accession_dashed == "0001770787-25-000013"


def test_accession_missing_raises():
    with pytest.raises(ValueError, match="no accession"):
        _ = IndexRow("10-K", "1", "2025-01-01", "edgar/data/1/garbage.txt").accession


def test_split_submission_picks_the_primary_document():
    raw = (
        "<SEC-HEADER>junk</SEC-HEADER>\n"
        "<DOCUMENT>\n<TYPE>10-K\n<TEXT><p>the filing</p></TEXT>\n</DOCUMENT>\n"
        "<DOCUMENT>\n<TYPE>EX-101.LAB\n<TEXT>taxonomy</TEXT>\n</DOCUMENT>\n"
    )
    block = split_submission_text(raw)
    assert block is not None and "the filing" in block and "taxonomy" not in block


def test_split_submission_returns_none_when_absent():
    raw = "<DOCUMENT>\n<TYPE>EX-21.1\n<TEXT>subsidiaries</TEXT>\n</DOCUMENT>\n"
    assert split_submission_text(raw) is None


# --------------------------------------------------------------------------
# deduplication
# --------------------------------------------------------------------------


class _FakeFetcher:
    """Exercises EdgarFetcher.fetch's dedup logic without touching the network."""

    def __init__(self, rows, payloads):
        self._rows, self._payloads = rows, payloads
        self.fetched = []

    def index_rows(self):
        return self._rows

    def _fetch_text(self, row):
        self.fetched.append(row.accession)
        body = self._payloads[row.accession]
        return f"url://{row.accession}", body, body.encode()


def _run(fake, limit):
    from stencil.edgar import EdgarFetcher

    return list(EdgarFetcher.fetch(fake, limit))


def test_combined_filing_is_counted_once():
    """One 10-K covering several registrants appears once per CIK in form.idx,
    all rows sharing an accession. Counting it N times would make it 100%
    redundant against copies of itself."""
    acc = "edgar/data/{}/0000004904-25-000027.txt"
    rows = [
        IndexRow("10-K", cik, "2025-02-25", acc.format(cik)) for cik in ("4904", "1702494", "18654")
    ]
    fake = _FakeFetcher(rows, {"000000490425000027": "AEP combined annual report"})
    docs = _run(fake, limit=10)
    assert len(docs) == 1
    assert len(fake.fetched) == 1, "duplicate accession was re-fetched over the network"


def test_byte_identical_documents_are_deduplicated():
    """Distinct accessions whose primary document is byte-identical."""
    rows = [
        IndexRow("10-K", "1", "2025-01-01", "edgar/data/1/0000000001-25-000001.txt"),
        IndexRow("10-K", "2", "2025-01-02", "edgar/data/2/0000000002-25-000002.txt"),
        IndexRow("10-K", "3", "2025-01-03", "edgar/data/3/0000000003-25-000003.txt"),
    ]
    same = "identical annual report text"
    fake = _FakeFetcher(
        rows,
        {
            "000000000125000001": same,
            "000000000225000002": same,
            "000000000325000003": "a genuinely different filing",
        },
    )
    docs = _run(fake, limit=10)
    assert len(docs) == 2
    assert len({d.sha256 for d in docs}) == 2


def test_limit_counts_distinct_documents():
    """The limit must yield N distinct docs, not N index rows."""
    rows = [
        IndexRow("10-K", str(i), "2025-01-01", f"edgar/data/{i}/000000000{i}-25-00000{i}.txt")
        for i in range(1, 6)
    ]
    payloads = {r.accession: ("dupe" if i < 3 else f"unique {i}") for i, r in enumerate(rows)}
    fake = _FakeFetcher(rows, payloads)
    assert len(_run(fake, limit=3)) == 3
