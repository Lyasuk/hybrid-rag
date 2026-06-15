"""Tiny, dependency-free chunker.

A sliding window over whitespace tokens with overlap. Word-approximate (not a
BPE tokenizer) on purpose — it keeps the dependency surface minimal and is
plenty for short markdown notes. Pure logic, covered by unit tests.
"""
from __future__ import annotations

from .config import settings


def chunk_text(
    text: str,
    size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    size = size or settings.chunk_tokens
    overlap = overlap if overlap is not None else settings.chunk_overlap
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    words = text.split()
    if not words:
        return []

    step = size - overlap
    chunks: list[str] = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i : i + size]))
        if i + size >= len(words):
            break
        i += step
    return chunks
