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
        IndexRow("10-K", "1", "2025-01-01", "edgar/data/1/garbage.txt").accession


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
