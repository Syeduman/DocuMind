import numpy as np
import pytest

from documind.embeddings import TfidfEmbedder, get_embedder

CORPUS = [
    "the cat sat on the mat",
    "the dog played in the yard",
    "quarterly revenue increased significantly this year",
]


def test_tfidf_embed_shape_matches_corpus_size():
    embedder = TfidfEmbedder()
    embedder.fit(CORPUS)
    embeddings = embedder.embed(CORPUS)

    assert embeddings.shape[0] == len(CORPUS)
    assert embeddings.dtype == np.float32


def test_tfidf_embed_before_fit_raises():
    embedder = TfidfEmbedder()
    with pytest.raises(RuntimeError):
        embedder.embed(["anything"])


def test_tfidf_fit_on_empty_corpus_raises():
    embedder = TfidfEmbedder()
    with pytest.raises(ValueError):
        embedder.fit([])


def test_semantically_closer_texts_score_higher_similarity():
    embedder = TfidfEmbedder()
    embedder.fit(CORPUS)
    vectors = embedder.embed(CORPUS + ["a cat sleeping on a mat"])

    query = vectors[-1]
    cat_sim = _cosine(query, vectors[0])  # about cats/mats
    revenue_sim = _cosine(query, vectors[2])  # unrelated business text

    assert cat_sim > revenue_sim


def test_get_embedder_default_kind_is_tfidf():
    embedder = get_embedder("tfidf")
    assert isinstance(embedder, TfidfEmbedder)


def test_get_embedder_unknown_kind_raises():
    with pytest.raises(ValueError):
        get_embedder("not-a-real-embedder")


def test_tfidf_config_roundtrip_reconstructs_equivalent_embedder():
    original = TfidfEmbedder(max_features=500)
    config = original.config()

    rebuilt = get_embedder("tfidf", **config)

    assert rebuilt.max_features == 500


def test_neural_embedder_without_extra_raises_friendly_error():
    """Without `pip install documind[neural]`, using the neural embedder
    should fail with a clear, actionable message rather than a bare
    ModuleNotFoundError."""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("sentence-transformers is installed; nothing to assert here")

    embedder = get_embedder("neural")
    with pytest.raises(ImportError, match=r"documind\[neural\]"):
        embedder.fit(["some text"])


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-10
    return float(np.dot(a, b) / denom)
