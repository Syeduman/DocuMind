"""An in-memory vector store with disk persistence.

For a personal document collection (tens to low-thousands of chunks) a
full-scan cosine similarity search is simpler than standing up FAISS/Chroma
and, at this scale, effectively as fast. If your collection grows into the
hundreds of thousands of chunks, swap ``VectorStore.search`` for an ANN
index — the rest of the codebase doesn't care how retrieval is implemented.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from documind.chunking import Chunk
from documind.embeddings import Embedder, get_embedder


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embedder: Embedder):
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunks and embeddings must have the same length")
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> VectorStore:
        """Fit ``embedder`` on the chunk texts and embed the whole corpus."""
        texts = [c.text for c in chunks]
        embedder.fit(texts)
        embeddings = embedder.embed(texts)
        return cls(chunks, embeddings, embedder)

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        if not self.chunks:
            return []
        query_vec = self.embedder.embed([query])[0]
        scores = _cosine_similarity(query_vec, self.embeddings)
        top_k = min(k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [SearchResult(chunk=self.chunks[i], score=float(scores[i])) for i in top_indices]

    def save(self, path: str | Path) -> None:
        """Persist the index.

        Rather than pickling the embedder's internal model state (fragile
        across library versions), we persist the embedder's *kind* and
        *config* plus the chunk texts, and rebuild the embedder on load by
        re-fitting it on those same texts. Fitting is deterministic given
        the same corpus and config, so this reproduces an equivalent
        embedder while keeping the saved file small and portable.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": self.chunks,
            "embeddings": self.embeddings,
            "embedder_kind": self.embedder.kind,
            "embedder_config": self.embedder.config(),
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"No index found at {path}. Run `documind ingest <folder>` first."
            )
        with path.open("rb") as f:
            payload = pickle.load(f)

        embedder = get_embedder(payload["embedder_kind"], **payload["embedder_config"])
        embedder.fit([c.text for c in payload["chunks"]])
        return cls(chunks=payload["chunks"], embeddings=payload["embeddings"], embedder=embedder)

    def __len__(self) -> int:
        return len(self.chunks)


def _cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vec)
    matrix_norms = np.linalg.norm(matrix, axis=1)
    denom = matrix_norms * query_norm
    # Avoid division by zero for all-zero vectors (e.g. an empty/stopword-only chunk).
    denom = np.where(denom == 0, 1e-10, denom)
    return (matrix @ query_vec) / denom
