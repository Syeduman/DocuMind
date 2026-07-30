"""DocuMind — a local-first RAG assistant for chatting with your own documents.

Public API re-exports for convenient imports, e.g.:

    from documind import load_documents, chunk_text, TfidfEmbedder, VectorStore
"""

from documind.chunking import Chunk, chunk_documents, chunk_text
from documind.embeddings import Embedder, TfidfEmbedder, get_embedder
from documind.loaders import Document, load_documents
from documind.store import SearchResult, VectorStore

__all__ = [
    "Chunk",
    "Document",
    "Embedder",
    "SearchResult",
    "TfidfEmbedder",
    "VectorStore",
    "chunk_documents",
    "chunk_text",
    "get_embedder",
    "load_documents",
]

__version__ = "0.1.0"
