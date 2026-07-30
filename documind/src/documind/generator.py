"""Turn retrieved chunks into an answer.

Two modes:

* ``extractive`` (default): no API key, no internet call, works instantly
  everywhere. Returns the most relevant passages verbatim with source
  citations — honest and always available.
* ``groq``: an optional upgrade that sends the question and retrieved
  context to a free Groq LLM (no credit card required — see
  console.groq.com) for a fluent, synthesized answer. Falls back to the
  extractive answer if no API key is set or the request fails, so the
  CLI never breaks for someone without a key.
"""

from __future__ import annotations

from dataclasses import dataclass

import requests

from documind.config import (
    GROQ_API_KEY,
    GROQ_API_URL,
    GROQ_DEFAULT_MODEL,
    GROQ_TIMEOUT_SECONDS,
)
from documind.store import SearchResult


@dataclass(frozen=True)
class Answer:
    text: str
    mode: str  # "extractive" or "groq"
    sources: list[str]


def extractive_answer(query: str, results: list[SearchResult]) -> Answer:
    """Build an answer directly from the retrieved passages, no LLM involved."""
    if not results:
        return Answer(
            text="I couldn't find anything relevant in the indexed documents.",
            mode="extractive",
            sources=[],
        )

    lines = [f'Here is what your documents say about: "{query}"\n']
    sources = []
    for rank, result in enumerate(results, start=1):
        sources.append(result.chunk.source)
        lines.append(
            f"{rank}. (from {result.chunk.source}, relevance {result.score:.2f})\n"
            f"   {result.chunk.text.strip()}\n"
        )
    return Answer(text="\n".join(lines), mode="extractive", sources=sources)


def _build_prompt(query: str, results: list[SearchResult]) -> tuple[str, str]:
    context_blocks = "\n\n".join(
        f"[Source: {r.chunk.source}]\n{r.chunk.text}" for r in results
    )
    system = (
        "You are a careful assistant answering questions using ONLY the "
        "provided document excerpts. If the excerpts don't contain the "
        "answer, say so plainly instead of guessing. Cite which source "
        "file each part of your answer comes from."
    )
    user = f"Document excerpts:\n\n{context_blocks}\n\nQuestion: {query}"
    return system, user


def groq_answer(
    query: str,
    results: list[SearchResult],
    api_key: str | None = None,
    model: str = GROQ_DEFAULT_MODEL,
) -> Answer:
    """Generate a fluent answer via Groq's free-tier API, with a safe fallback.

    Get a free key (no credit card) at https://console.groq.com/keys and
    set it as the GROQ_API_KEY environment variable (or in a local .env
    file). Without a key, or if the request fails for any reason, this
    transparently falls back to the extractive answer.
    """
    key = api_key or GROQ_API_KEY
    fallback = extractive_answer(query, results)
    if not key or not results:
        return fallback

    system, user = _build_prompt(query, results)
    try:
        response = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.2,
            },
            timeout=GROQ_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"]
        sources = sorted({r.chunk.source for r in results})
        return Answer(text=text, mode="groq", sources=sources)
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return fallback
