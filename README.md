# month2-rag-manual

Manual Retrieval-Augmented Generation (RAG) pipeline built from scratch in Python as part of Month 2 of an 8-month AI Orchestration study plan (technical groundwork for [SNAIL](https://github.com/rubengarcianieto/snail)).

Instead of relying on high-level orchestration frameworks, this repository implements the retrieval pipeline explicitly—document loading, chunking, embedding generation, lightweight vector indexing/search, and context injection before generation—and compares embedding providers (such as Voyage AI and local models via Ollama) while supporting optional local source folders without duplicating files.

## Context in the Study Plan

- **Scope:** Hand-built RAG pipeline (`loading` -> `chunking` -> `embeddings` -> `vector store` -> `retrieval` -> `generation`) and controlled comparisons across embedding providers.
- **Local-first design:** Built for Python 3.14, `uv`, FAISS, and Ollama on a local machine (such as an 8 GB VRAM GPU) without requiring Docker for this module (Docker belongs to the CLI agent stage of Month 2).

## Project Layout

```text
month2-rag-manual/
├── data/
│   ├── raw/            # Downloaded public sample files (ignored in Git)
│   └── index/          # Generated vector indexes and metadata (ignored in Git)
├── scripts/
│   └── fetch_corpus.py # Script to download public sample files into data/raw/
├── src/
│   └── month2_rag_manual/
│       ├── config.py       # Settings, paths, chunking defaults, provider config
│       ├── loader.py       # Document discovery and metadata extraction
│       ├── chunker.py      # Text and code-aware chunking
│       ├── embedder.py     # Embedding interface + Voyage and Ollama providers
│       ├── store.py        # Vector index persistence and similarity search
│       ├── retriever.py    # Top-k retrieval and prompt context formatting
│       └── pipeline.py     # End-to-end retrieval + generation orchestration
├── tests/
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## Prerequisites

- **Python 3.14** and **[uv](https://docs.astral.sh/uv/)** for dependency and environment management.
- **FAISS** (`faiss-cpu`, installed automatically via `uv sync`) for local vector indexing and similarity search.
- **[Ollama](https://ollama.com/)** running locally (`http://localhost:11434` by default) if using local embedding models (for example, `nomic-embed-text`) or local generation models (for example, `llama3.1:8b`).
- Optional: a **Voyage AI** API key (`VOYAGE_API_KEY`) if you want to compare cloud embeddings against local Ollama embeddings.
- **Docker is not needed** for this manual RAG project.

## Setup

```bash
uv sync
cp .env.example .env
```

## Corpus & Local Sources

Downloaded external files (`data/raw/`) and generated vector indexes (`data/index/`) are excluded via `.gitignore` so upstream repositories keep their original licenses and private local paths stay out of version control.

### 1. Download public sample files
Run `scripts/fetch_corpus.py` to populate `data/raw/` with sample documentation and Python code from public reference repositories (`liyedanpdx/llm-python-patterns`, `hemantsingh443/blackboard-core`, and `rishabbahal9/local-RAG-FAISS`):

```bash
uv run python scripts/fetch_corpus.py
```

### 2. Optional local folders (no file duplication)
You can point the configuration to existing local directories or files (for example via `RAG_SOURCE_PATHS` in `.env` or CLI options) to index personal notes and code directly in place without copying them into `data/raw/`.

## Linting & Tests

```bash
uv run ruff check .
uv run pytest -v
```

