"""Pluggable text-embedding strategies.

DocuMind ships with a zero-config TF-IDF embedder (scikit-learn, no
downloads, works instantly offline) and an optional neural embedder
(sentence-transformers) for people who want denser semantic matching and
don't mind a one-time model download. Both implement the same tiny
interface, so the rest of the codebase never needs to know which one is
in use.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Embedder(ABC):
    """Common interface every embedding strategy implements."""

    #: Human-readable identifier persisted alongside a saved index so it
    #: can be reconstructed on load.
    kind: str

    @abstractmethod
    def fit(self, texts: list[str]) -> None:
        """Fit any internal state (e.g. TF-IDF vocabulary) on a corpus."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n_texts, n_dims) float32 matrix of embeddings."""

    def config(self) -> dict[str, Any]:
        """Extra config needed to reconstruct this embedder on load."""
        return {}


class TfidfEmbedder(Embedder):
    """Default, zero-config embedder. No downloads, no API keys, no GPU.

    Good enough for keyword- and phrase-level retrieval over a personal
    document collection, and — unlike a neural encoder — it's exactly the
    same speed and quality on any machine, with nothing to download.
    """

    kind = "tfidf"

    def __init__(self, max_features: int = 20_000) -> None:
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        if not texts:
            raise ValueError("Cannot fit an embedder on an empty corpus")
        self.vectorizer.fit(texts)
        self._fitted = True

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder.fit() must be called before embed()")
        return self.vectorizer.transform(texts).toarray().astype(np.float32)

    def config(self) -> dict[str, Any]:
        return {"max_features": self.max_features}


class SentenceTransformerEmbedder(Embedder):
    """Optional neural embedder using sentence-transformers.

    Requires the ``neural`` extra (``pip install documind[neural]``) and
    downloads a small open-weight model (~80MB) the first time it runs.
    Captures semantic similarity beyond shared keywords, at the cost of a
    heavier dependency and a one-time download.
    """

    kind = "neural"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None  # lazily loaded

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - exercised only without the extra
                raise ImportError(
                    "SentenceTransformerEmbedder requires the optional 'neural' extra. "
                    "Install it with: pip install documind[neural]"
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: list[str]) -> None:
        # No fitting step needed — the model is pretrained. We still load
        # it here so failures surface at ingest time, not first query.
        self._load()

    def embed(self, texts: list[str]) -> np.ndarray:
        model = self._load()
        return np.asarray(model.encode(texts, show_progress_bar=False), dtype=np.float32)

    def config(self) -> dict[str, Any]:
        return {"model_name": self.model_name}


def get_embedder(kind: str, **kwargs: Any) -> Embedder:
    """Factory used both by the CLI and when reconstructing a saved index."""
    if kind == "tfidf":
        return TfidfEmbedder(**kwargs)
    if kind == "neural":
        return SentenceTransformerEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder kind: {kind!r} (expected 'tfidf' or 'neural')")
