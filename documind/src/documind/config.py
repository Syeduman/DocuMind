"""Shared configuration and defaults for DocuMind."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a local .env file, if present, without overriding
# any variables already set in the real environment.
load_dotenv(override=False)

# --- Chunking ---
DEFAULT_CHUNK_SIZE_WORDS = 220
DEFAULT_CHUNK_OVERLAP_WORDS = 40

# --- Retrieval ---
DEFAULT_TOP_K = 4

# --- Storage ---
DEFAULT_INDEX_DIR = Path(".documind_index")
DEFAULT_INDEX_FILE = DEFAULT_INDEX_DIR / "index.pkl"

# --- Embeddings ---
DEFAULT_EMBEDDER_KIND = "tfidf"  # "tfidf" (zero-config) or "neural" (sentence-transformers)
DEFAULT_NEURAL_MODEL_NAME = "all-MiniLM-L6-v2"

# --- Optional generative answers (Groq's free tier — no credit card required) ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_DEFAULT_MODEL = "llama-3.1-8b-instant"
GROQ_TIMEOUT_SECONDS = 30

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}
