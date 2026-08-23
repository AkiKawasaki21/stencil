"""Tokenisation with an on-disk cache, so pass 2 never re-tokenises.

tiktoken is fast but not free, and the measurement makes two full passes over
the corpus. Caching token arrays as .npy keeps the second pass to a memory-map
read and makes the determinism gate cheap to run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tiktoken

ENCODING = "o200k_base"

_enc: tiktoken.Encoding | None = None


def encoder() -> tiktoken.Encoding:
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding(ENCODING)
    return _enc


def encode(text: str) -> np.ndarray:
    return np.asarray(encoder().encode(text), dtype=np.uint32)


def encode_cached(text: str, cache_dir: Path, doc_id: str) -> np.ndarray:
    """Encode ``text``, memoised to ``cache_dir/{doc_id}.npy``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{doc_id}.npy"
    if path.exists():
        return np.load(path)
    tokens = encode(text)
    # np.save() appends ".npy" unless the name already ends in it, so the temp
    # file is written through an open handle -- otherwise the atomic rename
    # below has nothing to move.
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.save(fh, tokens)
    tmp.replace(path)
    return tokens


def decode(tokens: np.ndarray) -> str:
    return encoder().decode([int(t) for t in tokens])
