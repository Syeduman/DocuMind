"""Split document text into overlapping chunks suitable for retrieval."""

from __future__ import annotations

from dataclasses import dataclass

from documind.config import DEFAULT_CHUNK_OVERLAP_WORDS, DEFAULT_CHUNK_SIZE_WORDS
from documind.loaders import Document


@dataclass(frozen=True)
class Chunk:
    """A retrievable slice of a source document."""

    id: int
    text: str
    source: str
    chunk_index: int


def _split_words(text: str) -> list[str]:
    return text.split()


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE_WORDS,
    overlap: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """Split ``text`` into overlapping windows of ``chunk_size`` words.

    Overlap keeps context from being severed at a chunk boundary — a
    sentence split across two chunks still appears whole in at least one
    of them. Returns an empty list for empty/whitespace-only input.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    words = _split_words(text)
    if not words:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE_WORDS,
    overlap: int = DEFAULT_CHUNK_OVERLAP_WORDS,
) -> list[Chunk]:
    """Chunk every document and return a flat, globally-indexed list of Chunks."""
    chunks: list[Chunk] = []
    next_id = 0
    for doc in documents:
        pieces = chunk_text(doc.text, chunk_size=chunk_size, overlap=overlap)
        for idx, piece in enumerate(pieces):
            chunks.append(Chunk(id=next_id, text=piece, source=doc.source, chunk_index=idx))
            next_id += 1
    return chunks
