"""Command-line interface for DocuMind.

    documind ingest ./sample_docs
    documind ask "How many vacation days do employees get?"
    documind chat
"""

from __future__ import annotations

import argparse
import sys

from documind.chunking import chunk_documents
from documind.config import (
    DEFAULT_CHUNK_OVERLAP_WORDS,
    DEFAULT_CHUNK_SIZE_WORDS,
    DEFAULT_EMBEDDER_KIND,
    DEFAULT_INDEX_FILE,
    DEFAULT_TOP_K,
)
from documind.embeddings import get_embedder
from documind.generator import extractive_answer, groq_answer
from documind.loaders import load_documents
from documind.store import VectorStore


def _cmd_ingest(args: argparse.Namespace) -> int:
    documents = load_documents(args.folder)
    if not documents:
        print(f"No supported documents (.txt, .md, .pdf) found under {args.folder}")
        return 1

    chunks = chunk_documents(
        documents, chunk_size=args.chunk_size, overlap=args.chunk_overlap
    )
    if not chunks:
        print("Documents were found but produced no text to index.")
        return 1

    embedder = get_embedder(args.embedder)
    store = VectorStore.build(chunks, embedder)
    store.save(args.index)

    print(
        f"Indexed {len(documents)} document(s) into {len(chunks)} chunks "
        f"using the '{args.embedder}' embedder.\nSaved index to {args.index}"
    )
    return 0


def _answer(query: str, store: VectorStore, k: int, llm: str) -> str:
    results = store.search(query, k=k)
    if llm == "groq":
        answer = groq_answer(query, results)
    else:
        answer = extractive_answer(query, results)
    return answer.text


def _cmd_ask(args: argparse.Namespace) -> int:
    store = VectorStore.load(args.index)
    print(_answer(args.question, store, k=args.k, llm=args.llm))
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    store = VectorStore.load(args.index)
    print(f"DocuMind chat — {len(store)} chunks indexed. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        print(f"\nDocuMind: {_answer(question, store, k=args.k, llm=args.llm)}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="documind",
        description="Chat with your own documents — local-first, no API key required.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser("ingest", help="Index a folder of documents")
    ingest_p.add_argument("folder", help="Folder containing .txt, .md, or .pdf files")
    ingest_p.add_argument("--index", default=str(DEFAULT_INDEX_FILE), help="Where to save the index")
    ingest_p.add_argument(
        "--embedder",
        choices=["tfidf", "neural"],
        default=DEFAULT_EMBEDDER_KIND,
        help="'tfidf' works instantly offline (default); 'neural' needs the [neural] extra",
    )
    ingest_p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE_WORDS)
    ingest_p.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP_WORDS)
    ingest_p.set_defaults(func=_cmd_ingest)

    ask_p = subparsers.add_parser("ask", help="Ask a single question")
    ask_p.add_argument("question")
    ask_p.add_argument("--index", default=str(DEFAULT_INDEX_FILE))
    ask_p.add_argument("--k", type=int, default=DEFAULT_TOP_K, help="Number of passages to retrieve")
    ask_p.add_argument(
        "--llm",
        choices=["none", "groq"],
        default="none",
        help="'none' (default) returns cited passages directly; 'groq' asks a free LLM to synthesize an answer",
    )
    ask_p.set_defaults(func=_cmd_ask)

    chat_p = subparsers.add_parser("chat", help="Interactive question/answer loop")
    chat_p.add_argument("--index", default=str(DEFAULT_INDEX_FILE))
    chat_p.add_argument("--k", type=int, default=DEFAULT_TOP_K)
    chat_p.add_argument("--llm", choices=["none", "groq"], default="none")
    chat_p.set_defaults(func=_cmd_chat)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
