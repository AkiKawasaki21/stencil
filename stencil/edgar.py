"""SEC EDGAR fetcher: quarterly form index -> primary 10-K document.

Deviation from CLAUDE.md 4.1, approved before implementation.

The brief says to fetch each filing from ``https://www.sec.gov/Archives/{filename}``.
That path returns the *complete submission text file*, which is mostly not the
filing. Measured on accession 0001770787-25-000013 (16,514,949 bytes, 102
<DOCUMENT> sections): XBRL XML 23.4%, base64 GRAPHIC 23.3%, ZIP blob 22.0%,
primary 10-K 12.1%, EX-101 taxonomy 10.8%. Readable prose is 3.08% of the file.
Tokenising that measures us-gaap linkbase redundancy, not legal boilerplate.

So this fetcher resolves the primary document instead:

    form.idx  ->  (cik, accession)
              ->  data.sec.gov/submissions/CIK##########.json   (cached per CIK)
              ->  explicit `primaryDocument` field
              ->  Archives/edgar/data/{cik}/{accession}/{primaryDocument}

2.0 MB instead of 16.5 MB, and the contamination never enters the pipeline.
Falls back to the filing-directory index.json, then to splitting the full
submission text file on <TYPE>10-K, for filings the submissions API misses.

SEC requires a descriptive User-Agent with a contact email and rate-limits to
10 req/s. We sleep 0.15s between requests (~6.7 req/s).
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass

import httpx

from stencil.corpus import DATA_DIR, DiskCache, Document, sha256_of
from stencil.extract import primary_html_to_text

ARCHIVES = "https://www.sec.gov/Archives"
SUBMISSIONS = "https://data.sec.gov/submissions"
FORM_IDX = ARCHIVES + "/edgar/full-index/{year}/QTR{quarter}/form.idx"

REQUEST_DELAY_S = 0.15
# Format is load-bearing: SEC wants "<name> <contact-email>" and nothing else.
# Adding a parenthesised project URL -- the shape most HTTP clients use -- gets
# a hard 403 on every Archives request. Verified: "name email" -> 200,
# "name (https://github.com/...) email" -> 403. Do not "improve" this string.
DEFAULT_USER_AGENT = "stencil-research {email}"

# form.idx is fixed-width, not CSV -- company names contain commas. But its
# HEADER columns do not align with its DATA rows (header "CIK" starts at 74,
# the data's CIK at 79), and that alignment is not guaranteed stable across
# quarters. So rows are anchored on the three unambiguous right-hand fields
# instead: CIK is digits, date is ISO, filename has no spaces. Verified
# against the real 2025 QTR1 index: 340,038 rows, 0 parse failures.
_ROW_RE = re.compile(
    r"^(?P<form>\S+(?: \S+)*?)\s{2,}(?P<company>.*?)\s{2,}"
    r"(?P<cik>\d+)\s+(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<file>\S+)\s*$"
)

_ACCESSION_RE = re.compile(r"(\d{10}-?\d{2}-?\d{6})")


@dataclass(frozen=True)
class IndexRow:
    form_type: str
    cik: str
    filed_date: str
    filename: str

    @property
    def accession(self) -> str:
        m = _ACCESSION_RE.search(self.filename)
        if not m:
            raise ValueError(f"no accession in {self.filename!r}")
        return m.group(1).replace("-", "")

    @property
    def accession_dashed(self) -> str:
        a = self.accession
        return f"{a[:10]}-{a[10:12]}-{a[12:]}"


def parse_form_idx(text: str, form_type: str = "10-K") -> list[IndexRow]:
    """Rows whose form type matches EXACTLY.

    The exact match matters: a prefix match would silently pull in 10-K/A
    (amendments), 10-KT (transition) and NT 10-K (late-filing notices), which
    are different documents with different boilerplate.
    """
    rows: list[IndexRow] = []
    for line in text.splitlines():
        m = _ROW_RE.match(line)
        if m is None or m["form"] != form_type:
            continue
        rows.append(
            IndexRow(
                form_type=m["form"],
                cik=m["cik"],
                filed_date=m["date"],
                filename=m["file"],
            )
        )
    return rows


def split_submission_text(raw: str, form_type: str = "10-K") -> str | None:
    """Last-resort fallback: pull <TYPE>10-K out of a complete submission file."""
    for block in raw.split("<DOCUMENT>")[1:]:
        m = re.search(r"<TYPE>([^\r\n]+)", block)
        if m and m.group(1).strip() == form_type:
            return block.split("</DOCUMENT>")[0]
    return None


class EdgarFetcher:
    """Fetches 10-K primary documents. Every response is cached to ``data/``."""

    name = "edgar"

    def __init__(
        self,
        contact_email: str,
        year: int = 2025,
        quarter: int = 1,
        form_type: str = "10-K",
        delay_s: float = REQUEST_DELAY_S,
    ) -> None:
        self.year, self.quarter, self.form_type = year, quarter, form_type
        self.delay_s = delay_s
        self.cache = DiskCache(DATA_DIR, "edgar")
        self._client = httpx.Client(
            headers={
                "User-Agent": DEFAULT_USER_AGENT.format(email=contact_email),
                "Accept-Encoding": "gzip, deflate",
            },
            timeout=60.0,
            follow_redirects=True,
        )
        self._last_request = 0.0

    # -- transport ---------------------------------------------------------

    def _get(self, url: str) -> bytes | None:
        """Cached GET. Returns None on 404 so one dead filing can't kill a run."""
        if (hit := self.cache.get(url)) is not None:
            return hit or None

        elapsed = time.monotonic() - self._last_request
        if elapsed < self.delay_s:
            time.sleep(self.delay_s - elapsed)
        self._last_request = time.monotonic()

        try:
            resp = self._client.get(url)
        except httpx.HTTPError:
            return None
        if resp.status_code == 404:
            self.cache.put(url, b"")  # negative-cache; do not retry next run
            return None
        resp.raise_for_status()
        self.cache.put(url, resp.content)
        return resp.content

    # -- resolution --------------------------------------------------------

    def _primary_document_name(self, row: IndexRow) -> str | None:
        """Resolve the primary document filename, cheapest source first."""
        subs = self._get(f"{SUBMISSIONS}/CIK{int(row.cik):010d}.json")
        if subs:
            try:
                recent = json.loads(subs)["filings"]["recent"]
                for acc, doc in zip(
                    recent["accessionNumber"], recent["primaryDocument"], strict=False
                ):
                    if acc.replace("-", "") == row.accession and doc:
                        return doc
            except (KeyError, json.JSONDecodeError):
                pass

        # Fallback: the filing directory listing.
        listing = self._get(f"{ARCHIVES}/edgar/data/{int(row.cik)}/{row.accession}/index.json")
        if listing:
            try:
                items = json.loads(listing)["directory"]["item"]
            except (KeyError, json.JSONDecodeError):
                return None
            htm = [
                i
                for i in items
                if i["name"].lower().endswith((".htm", ".html"))
                and "index" not in i["name"].lower()
            ]
            if htm:
                return max(htm, key=lambda i: int(i.get("size") or 0))["name"]
        return None

    def _fetch_text(self, row: IndexRow) -> tuple[str, str, bytes] | None:
        """Returns (source_url, extracted_text, raw_bytes)."""
        if name := self._primary_document_name(row):
            url = f"{ARCHIVES}/edgar/data/{int(row.cik)}/{row.accession}/{name}"
            if raw := self._get(url):
                html = raw.decode("utf-8", errors="replace")
                return url, primary_html_to_text(html), raw

        # Last resort: the full submission text file, split locally.
        url = f"{ARCHIVES}/{row.filename}"
        if raw := self._get(url):
            block = split_submission_text(raw.decode("utf-8", errors="replace"), self.form_type)
            if block:
                return url, primary_html_to_text(block), raw
        return None

    # -- public ------------------------------------------------------------

    def index_rows(self) -> list[IndexRow]:
        raw = self._get(FORM_IDX.format(year=self.year, quarter=self.quarter))
        if not raw:
            raise RuntimeError(f"could not fetch form.idx for {self.year} QTR{self.quarter}")
        return parse_form_idx(raw.decode("latin-1"), self.form_type)

    def fetch(self, limit: int) -> Iterator[Document]:
        """Yield up to ``limit`` documents, skipping any that fail to resolve.

        Rows are taken in index order, which is alphabetical by company name.
        That is deterministic and reproducible, which matters more here than
        statistical randomness: a stranger re-running this must get the same
        corpus. The sampling bias is recorded in the README.

        Deduplicated twice over, because EDGAR lists the same document more
        than once and a duplicate is trivially 100% redundant against itself:

          by accession -- a COMBINED filing (e.g. American Electric Power and
            its utility subsidiaries) is one 10-K covering several
            registrants, and form.idx carries one row per registrant CIK, all
            pointing at the same accession and the same document.

          by sha256 -- catches the remainder: distinct accessions whose
            primary document is byte-identical.

        Measured on a 456-row sample before this guard existed: 13 duplicate
        hashes, and one CIK appearing 6 times. Left in, those inflate the
        headline number with a document's similarity to a copy of itself.
        """
        seen_accessions: set[str] = set()
        seen_hashes: set[str] = set()

        for row in self.index_rows():
            if limit <= 0:
                return
            if row.accession in seen_accessions:
                continue
            seen_accessions.add(row.accession)

            got = self._fetch_text(row)
            if not got:
                continue
            url, text, raw = got
            if not text.strip():
                continue

            digest = sha256_of(raw)
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            limit -= 1
            yield Document(
                doc_id=row.accession_dashed,
                form_type=row.form_type,
                source_url=url,
                raw_bytes=len(raw),
                sha256=digest,
                text=text,
                filed_date=row.filed_date,
                entity_id=row.cik,
            )

    def close(self) -> None:
        self._client.close()
