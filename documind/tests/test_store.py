import numpy as np
import pytest

from documind.chunking import Chunk
from documind.embeddings import TfidfEmbedder
from documind.store import VectorStore


def _make_chunks() -> list[Chunk]:
    texts = [
        "the vacation policy grants twenty days of paid time off per year",
        "the remote work policy allows three days working from home per week",
        "expense reports must be submitted within thirty days of purchase",
    ]
    return [Chunk(id=i, text=t, source=f"doc{i}.txt", chunk_index=0) for i, t in enumerate(texts)]


def test_build_indexes_all_chunks():
    chunks = _make_chunks()
    store = VectorStore.build(chunks, TfidfEmbedder())

    assert len(store) == len(chunks)
    assert store.embeddings.shape[0] == len(chunks)


def test_search_ranks_most_relevant_chunk_first():
    chunks = _make_chunks()
    store = VectorStore.build(chunks, TfidfEmbedder())

    results = store.search("how many vacation days do I get", k=2)

    assert len(results) == 2
    assert results[0].chunk.source == "doc0.txt"
    # results should be sorted by descending relevance
    assert results[0].score >= results[1].score


def test_search_on_empty_store_returns_empty_list():
    # An empty store is constructed directly (VectorStore.build requires a
    # non-empty corpus, since TfidfEmbedder can't fit on zero documents).
    store = VectorStore([], np.zeros((0, 0), dtype=np.float32), TfidfEmbedder())

    assert store.search("anything", k=3) == []


def test_mismatched_chunk_and_embedding_lengths_raise():
    chunks = _make_chunks()
    bad_embeddings = np.zeros((len(chunks) - 1, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        VectorStore(chunks, bad_embeddings, TfidfEmbedder())


def test_save_and_load_roundtrip_preserves_search_results(tmp_path):
    chunks = _make_chunks()
    store = VectorStore.build(chunks, TfidfEmbedder())
    index_path = tmp_path / "index.pkl"

    store.save(index_path)
    reloaded = VectorStore.load(index_path)

    original_results = store.search("vacation days", k=2)
    reloaded_results = reloaded.search("vacation days", k=2)

    assert [r.chunk.source for r in original_results] == [r.chunk.source for r in reloaded_results]
    assert original_results[0].score == pytest.approx(reloaded_results[0].score, abs=1e-6)


def test_load_missing_index_raises_friendly_error(tmp_path):
    missing = tmp_path / "does_not_exist.pkl"
    with pytest.raises(FileNotFoundError):
        VectorStore.load(missing)
