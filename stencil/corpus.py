"""Corpus fetcher interface and the on-disk cache.

CLAUDE.md 4.1: "Build the fetcher interface so adding one is a new file, not a
refactor." Adding CourtListener/RECAP, NYC ACRIS or USPTO means writing a new
module that yields :class:`Document` objects. Nothing downstream changes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


@dataclass(frozen=True)
class Document:
    """One fetched document plus the provenance needed to reproduce it."""

    doc_id: str
    form_type: str
    source_url: str
    raw_bytes: int
    sha256: str
    text: str
    filed_date: str = ""
    entity_id: str = ""

    @property
    def text_bytes(self) -> int:
        return len(self.text.encode("utf-8"))


class CorpusFetcher(Protocol):
    """Anything that can yield documents. One implementation per corpus."""

    name: str

    def fetch(self, limit: int) -> Iterator[Document]: ...


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class DiskCache:
    """Content cache under ``data/``. Every download lands here exactly once.

    CLAUDE.md 4.1 requires that we never re-fetch. Re-running any script is
    therefore free and offline after the first pass, which is also what makes
    the determinism gate meaningful: the same bytes go in every time.
    """

    def __init__(self, root: Path, namespace: str) -> None:
        self.root = root / namespace
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: str) -> Path:
        # Shard by hash prefix; a flat directory of 500+ files on some
        # filesystems is slow, and EDGAR keys contain '/'.
        digest = hashlib.sha256(key.encode()).hexdigest()
        shard = self.root / digest[:2]
        shard.mkdir(parents=True, exist_ok=True)
        return shard / digest

    def get(self, key: str) -> bytes | None:
        p = self.path_for(key)
        return p.read_bytes() if p.exists() else None

    def put(self, key: str, data: bytes) -> None:
        # Atomic replace so an interrupted run never leaves a truncated entry
        # that a later run would treat as a valid cache hit.
        p = self.path_for(key)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
