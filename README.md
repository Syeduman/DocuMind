# 🔦 DocuMind

**Chat with your own documents — local-first, no API key required.**

DocuMind indexes a folder of `.txt`, `.md`, or `.pdf` files and lets you ask
them questions in plain English. It works completely offline out of the
box (no signup, no API key, no cost), and can optionally hand off to a
free, no-credit-card LLM for more fluent, synthesized answers.

[![CI](https://github.com/YOUR_USERNAME/documind/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/documind/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-informational)
![Tests](https://img.shields.io/badge/tests-43%20passing-brightgreen)
![Zero paid dependencies](https://img.shields.io/badge/cost-%240%20forever-success)

> Replace `YOUR_USERNAME` above with your GitHub username after you push
> this repo — see [Publishing this to your own GitHub](#publishing-this-to-your-own-github) at the bottom.

---

## Why this exists

Retrieval-Augmented Generation (RAG) is one of the most practical patterns
in applied AI right now — it's how tools like "chat with your PDF" or
internal knowledge-base assistants actually work under the hood. Most
tutorials wire one together with a paid API and call it done. DocuMind is
a small but *complete* version of that pattern: it retrieves real answers
from your own files, runs entirely for free, and is built the way a
production tool would be — tested, documented, and structured as an
installable package rather than one long script.

## How it works

```mermaid
flowchart LR
    A["Your documents<br/>(.txt / .md / .pdf)"] --> B[Loader]
    B --> C["Chunker<br/>(overlapping word windows)"]
    C --> D["Embedder<br/>TF-IDF (default) or neural"]
    D --> E[("Vector store<br/>saved to disk")]
    Q["Your question"] --> R["Retriever<br/>(cosine similarity)"]
    E --> R
    R --> M{Answer mode}
    M -->|"default — always free"| X["Extractive answer<br/>cited source passages"]
    M -->|"optional upgrade"| G["Groq LLM<br/>free tier, no card"]
```

1. **Load** every supported file in a folder.
2. **Chunk** each document into overlapping word windows, so a sentence
   split across a chunk boundary still appears whole in at least one chunk.
3. **Embed** each chunk. The default embedder is TF-IDF (scikit-learn) —
   zero downloads, zero config, identical behavior on every machine. An
   optional neural embedder (sentence-transformers) is available for
   denser semantic matching.
4. **Store** the chunk embeddings in a small on-disk index.
5. **Retrieve** the most relevant chunks for a question via cosine similarity.
6. **Answer** either by returning the cited passages directly (default,
   always free, always available) or — if you've set a free Groq API key
   — by asking an LLM to synthesize a fluent answer grounded in those same
   passages. If the key is missing or the request fails for any reason,
   it silently falls back to the extractive answer, so the tool never
   breaks for someone who hasn't set up a key.

## Features

- 📄 **Multi-format ingestion** — plain text, Markdown, and PDF
- ✂️ **Overlapping chunking** so context isn't severed at boundaries
- 🔌 **Pluggable embeddings** — instant TF-IDF by default, optional neural embeddings
- 💾 **Persistent index** — ingest once, ask questions across many sessions
- 🆓 **Optional free LLM upgrade** via Groq (no credit card, generous free tier)
- 🖥️ **Two interfaces** — a scriptable CLI and an optional Streamlit web UI
- ✅ **43 passing tests**, ruff-linted, CI on every push (Python 3.10–3.12)
- 📦 **Real Python packaging** — installable, with a console-script entry point

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/documind.git
cd documind
pip install -e .

# Try it instantly on the bundled demo documents — no setup needed
documind ingest ./sample_docs
documind ask "How many vacation days do employees get?"
```

```
Indexed 4 document(s) into 5 chunks using the 'tfidf' embedder.
Saved index to .documind_index/index.pkl

Here is what your documents say about: "How many vacation days do employees get?"

1. (from benefits.txt, relevance 0.23)
   Nimbus Robotics — Employee Benefits Overview Paid time off: Full-time
   employees accrue 20 days of paid vacation per year, plus 8 company
   holidays. ...
```

The `sample_docs/` folder contains a small fictional company's handbook
(onboarding, remote work, expenses, benefits) so you can see real,
sensible answers before pointing DocuMind at your own files.

## Usage

### Index your own documents

```bash
documind ingest ./path/to/your/documents
```

Options: `--index PATH` (where to save the index), `--embedder tfidf|neural`,
`--chunk-size N`, `--chunk-overlap N`.

### Ask a single question

```bash
documind ask "What's the policy on working from abroad?"
```

Add `--llm groq` to get a synthesized answer instead of raw passages (see
[Optional: free LLM-generated answers](#optional-free-llm-generated-answers)).

### Interactive chat

```bash
documind chat
```

Starts a REPL against the most recently built index. Type `exit` to quit.

## Optional: semantic (neural) embeddings

TF-IDF matches shared words and phrases. For matching by *meaning* instead
(e.g. a question about "time off" matching a passage about "vacation"),
install the neural extra:

```bash
pip install "documind[neural]"
documind ingest ./sample_docs --embedder neural
```

This downloads a small (~80MB) open-weight model
([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2))
the first time it runs, then works offline afterward.

## Optional: free LLM-generated answers

By default, answers are the retrieved passages themselves — always free,
always available, and easy to trust because nothing is paraphrased. If
you'd like fluent, synthesized answers instead:

1. Get a free API key (no credit card required) at
   [console.groq.com/keys](https://console.groq.com/keys).
2. Copy `.env.example` to `.env` and paste your key in, or export it directly:
   ```bash
   export GROQ_API_KEY=your_key_here
   ```
3. Pass `--llm groq` to `ask` or `chat`.

Without a key, or if a request ever fails, DocuMind transparently falls
back to the extractive answer — this mode is a pure upgrade, never a
dependency.

## Optional: web UI

```bash
pip install "documind[ui]"
streamlit run src/documind/ui/app.py
```

Upload your own files or use the bundled sample documents, pick an
embedder and answer mode from the sidebar, and ask questions in the
browser.

## Design notes

A few decisions worth calling out, since they're the kind of thing that
comes up in a code review:

- **TF-IDF as the default, not an afterthought.** Neural embeddings are
  trendier, but they add a heavy dependency and a model download for a
  tool that's meant to work in thirty seconds on a fresh clone. TF-IDF
  with bigrams is a strong baseline for a personal document collection,
  and the neural option is one flag away for anyone who wants it.
- **Index persistence without pickling model internals.** Saving a
  fitted `TfidfVectorizer` directly ties the index file to a specific
  scikit-learn version. Instead, `VectorStore.save` persists the chunk
  texts and embedder config, and `VectorStore.load` re-fits the
  vectorizer on load — fitting is deterministic given the same corpus and
  config, so this reproduces an equivalent embedder while keeping the
  saved file small and portable. See `store.py`.
- **The Groq integration is a pure upgrade, never a dependency.**
  `groq_answer()` degrades to the extractive answer on a missing key, a
  network error, or a malformed response — there's no code path where a
  missing API key breaks the tool.
- **A full-scan cosine similarity search**, not FAISS/Chroma. For a
  personal document collection (tens to low-thousands of chunks) this is
  simpler to read and, at this scale, effectively as fast. `store.py`
  notes where you'd swap in an ANN index if a collection grew much larger.

## Project structure

```
documind/
├── src/documind/
│   ├── loaders.py       # read .txt / .md / .pdf files
│   ├── chunking.py      # split text into overlapping chunks
│   ├── embeddings.py    # pluggable TF-IDF / neural embedders
│   ├── store.py         # vector store: search + save/load
│   ├── generator.py     # extractive answers + optional Groq LLM
│   ├── cli.py           # `documind ingest|ask|chat`
│   └── ui/app.py        # optional Streamlit web UI
├── tests/               # 43 tests covering every module above
├── sample_docs/         # demo documents so it works out of the box
├── .github/workflows/   # CI: lint + test on Python 3.10–3.12
└── pyproject.toml
```

## Running the tests

```bash
pip install -e ".[dev]"
pytest -v --cov=documind
ruff check src tests
```

## Roadmap

Ideas for extending this further:

- [ ] Swap the full-scan search for FAISS once a collection grows large
- [ ] Add a `documind serve` command exposing a small HTTP API
- [ ] Support `.docx` and `.html` ingestion
- [ ] Conversation memory in `chat` mode (follow-up questions)
- [ ] Additional free LLM backends (Cerebras, Gemini) alongside Groq

## Publishing this to your own GitHub

```bash
cd documind
git init
git add .
git commit -m "Initial commit: DocuMind, a local-first RAG assistant"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/documind.git
git push -u origin main
```

Then replace `YOUR_USERNAME` in the badges near the top of this README so
the CI badge points at your repo, and check the **Actions** tab on GitHub
— the workflow in `.github/workflows/ci.yml` will run automatically.

## License

MIT — see [LICENSE](LICENSE).
