import pytest

from documind.chunking import Chunk, chunk_documents, chunk_text
from documind.loaders import Document


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_text_shorter_than_chunk_size_is_a_single_chunk():
    text = "one two three four five"
    chunks = chunk_text(text, chunk_size=50, overlap=5)
    assert chunks == [text]


def test_long_text_is_split_into_multiple_overlapping_chunks():
    words = [f"word{i}" for i in range(100)]
    text = " ".join(words)

    chunks = chunk_text(text, chunk_size=30, overlap=10)

    assert len(chunks) > 1
    # every word in the source text should appear in at least one chunk
    covered = set(" ".join(chunks).split())
    assert covered == set(words)


def test_overlap_causes_shared_words_between_consecutive_chunks():
    words = [f"word{i}" for i in range(60)]
    text = " ".join(words)

    chunks = chunk_text(text, chunk_size=20, overlap=5)

    first_tail = set(chunks[0].split()[-5:])
    second_head = set(chunks[1].split()[:5])
    assert first_tail & second_head


@pytest.mark.parametrize("bad_chunk_size", [0, -1])
def test_non_positive_chunk_size_raises(bad_chunk_size):
    with pytest.raises(ValueError):
        chunk_text("some text here", chunk_size=bad_chunk_size, overlap=0)


@pytest.mark.parametrize("overlap,chunk_size", [(-1, 10), (10, 10), (20, 10)])
def test_invalid_overlap_raises(overlap, chunk_size):
    with pytest.raises(ValueError):
        chunk_text("some text here", chunk_size=chunk_size, overlap=overlap)


def test_chunk_documents_assigns_sequential_global_ids_and_tracks_source():
    docs = [
        Document(source="a.txt", path="/tmp/a.txt", text=" ".join(["a"] * 50)),
        Document(source="b.txt", path="/tmp/b.txt", text=" ".join(["b"] * 50)),
    ]

    chunks = chunk_documents(docs, chunk_size=20, overlap=5)

    assert all(isinstance(c, Chunk) for c in chunks)
    # ids are unique and sequential across *all* documents, not per-document
    assert [c.id for c in chunks] == list(range(len(chunks)))
    sources = {c.source for c in chunks}
    assert sources == {"a.txt", "b.txt"}
    # chunk_index restarts at 0 for each new source document
    a_indices = [c.chunk_index for c in chunks if c.source == "a.txt"]
    assert a_indices[0] == 0
