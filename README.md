# month2-rag-manual

Manual Retrieval-Augmented Generation (RAG) pipeline built from scratch in Python as part of Month 2 of an 8-month AI Orchestration study plan (technical groundwork for [SNAIL](https://github.com/rubengarcianieto/snail))[cite: 5, 6].

Instead of relying on high-level orchestration frameworks, this repository is designed to implement the retrieval pipeline explicitly—document loading, chunking, embedding generation, lightweight vector indexing/search, and context injection before generation—and compare embedding providers (local models via Ollama and `sentence-transformers`) while supporting optional local source folders without duplicating files[cite: 5].

## Status

- **Implemented:** `src/month2_rag_manual/config.py`, `src/month2_rag_manual/embedder.py`, `src/month2_rag_manual/claude/` (copied from `month2-cli-agent`), `scripts/fetch_corpus.py`, project configuration (`pyproject.toml`, `.env.example`, `.gitignore`, `.python-version`, `uv.lock`), and documentation (`README.md`)[cite: 5, 8].
- **Planned / In progress:** `loader.py`, `chunker.py`, `store.py`, `retriever.py`, `pipeline.py`, `tests/`, and provider benchmark comparisons between Ollama and `sentence-transformers`[cite: 5].

## Context in the Study Plan

- **Scope:** Hand-built RAG pipeline (`loading` -> `chunking` -> `embeddings` -> `vector store` -> `retrieval` -> `generation`) and controlled comparisons across embedding providers[cite: 5].
- **Local-first design:** Built for Python 3.14, `uv`, FAISS, and Ollama on a local machine (such as an 8 GB VRAM GPU) without requiring Docker for this module (Docker belongs to the CLI agent stage of Month 2)[cite: 5, 8].

## Project Layout

```text
month2-rag-manual/
├── data/
│   ├── raw/            # Downloaded public sample files (ignored in Git)[cite: 5]
│   └── index/          # Generated vector indexes and metadata (ignored in Git; planned)[cite: 5]
├── scripts/
│   └── fetch_corpus.py # Script to download public sample files into data/raw/[cite: 5]
├── src/
│   └── month2_rag_manual/
│       ├── __init__.py[cite: 5]
│       ├── claude/       # Copied Anthropic/Claude HTTP client (from month2-cli-agent)[cite: 8]
│       ├── config.py       # Settings, paths, chunking defaults, provider config[cite: 5]
│       ├── loader.py       # Document discovery and metadata extraction (planned)[cite: 5]
│       ├── chunker.py      # Text and code-aware chunking (planned)[cite: 5]
│       ├── embedder.py     # Embedding interface + Ollama and sentence-transformers providers[cite: 5]
│       ├── store.py        # Vector index persistence and similarity search (planned)[cite: 5]
│       ├── retriever.py    # Top-k retrieval and prompt context formatting (planned)[cite: 5]
│       └── pipeline.py     # End-to-end retrieval + generation orchestration (planned)[cite: 5]
├── tests/              # Unit and integration tests (planned)[cite: 5]
│   └── claude/         # Copied client tests and isolated conftest.py[cite: 8]
├── .env.example[cite: 5]
├── .gitignore[cite: 5]
├── .python-version[cite: 5]
├── pyproject.toml[cite: 5]
├── uv.lock[cite: 5]
└── README.md[cite: 5]
```

## Prerequisites

- **Python 3.14** and **[uv](https://docs.astral.sh/uv/)** for dependency and environment management[cite: 5].
- **FAISS** (`faiss-cpu`, installed automatically via `uv sync`) for local vector indexing and similarity search[cite: 5].
- **[Ollama](https://ollama.com/)** running locally (`http://localhost:11434` by default) for local embedding models (such as `nomic-embed-text`) and local generation models (such as `llama3.1:8b`)[cite: 5].
- **`sentence-transformers`** (installed via `uv`) for local embedding comparisons (such as `BAAI/bge-small-en-v1.5` or `BAAI/bge-m3`).
- Optional: an **Anthropic** API key (`ANTHROPIC_API_KEY`) if you want to run cloud generation comparisons against local Ollama models[cite: 5].
- **Docker is not needed** for this manual RAG project[cite: 5].

## Setup

```bash
uv sync
cp .env.example .env
```

## Corpus & Local Sources

Downloaded external files (`data/raw/`) and generated vector indexes (`data/index/`) are excluded via `.gitignore` so upstream repositories keep their original licenses and private local paths stay out of version control[cite: 5].

### 1. Download public sample files
Run `scripts/fetch_corpus.py` to populate `data/raw/` with sample documentation and Python code from public reference repositories (`liyedanpdx/llm-python-patterns`, `hemantsingh443/blackboard-core`, and `rishabbahal9/local-RAG-FAISS`)[cite: 5]:

```bash
uv run python scripts/fetch_corpus.py
```

### 2. Optional local folders (no file duplication)
Planned support in the pipeline will allow pointing configuration to existing local directories or files (for example via `RAG_SOURCE_PATHS`) to index personal notes and code directly in place without copying them into `data/raw/`[cite: 5].

## Linting & Tests

```bash
uv run ruff check .
uv run pytest -v
```

