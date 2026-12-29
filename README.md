# month2-rag-manual

Manual Retrieval-Augmented Generation (RAG) pipeline built from scratch in Python as part of Month 2 of an 8-month AI Orchestration study plan (technical groundwork for [SNAIL](https://github.com/rubengarcianieto/snail)).

Instead of relying on high-level orchestration frameworks, this repository implements the retrieval pipeline explicitly—document loading, chunking, embedding generation, FAISS vector indexing/search, retrieval, generation, CLI access, and evaluation—while comparing embedding providers (local models via Ollama and `sentence-transformers`) and generation providers (Ollama and Claude).

## Status

- **Implemented:** config, document loader, chunker, embedders (Ollama and `sentence-transformers`), FAISS vector store with manifest, retriever, generators (Ollama and Claude), pipeline, CLI (`rag-manual`), retrieval evaluation with failure dumps, blind grading workflow, test suite, and `docs/BENCHMARK.md`.
- **Notes / exclusions:** local environment files (`.env`, `.venv/`), raw/index data (`data/`), sensitive/local grading keys (`eval/grading_key.json`), run logs/failure dumps (`reports/`), and local editor/agent settings (`.claude/`) are kept out of version control via `.gitignore`.

## Context in the Study Plan

- **Scope:** Hand-built RAG pipeline (`loading` -> `chunking` -> `embeddings` -> `vector store` -> `retrieval` -> `generation`), controlled comparisons across embedding providers, and blind-graded generation benchmarks.
- **Local-first design:** Built for Python 3.14, `uv`, FAISS, and Ollama on a local machine (such as an 8 GB VRAM GPU) without requiring Docker for this module (Docker belongs to the CLI agent stage of Month 2).

## Project Layout

```text
month2-rag-manual/
├── docs/
│   └── BENCHMARK.md
├── eval/
│   ├── answers_anthropic.jsonl
│   ├── answers_ollama_1.jsonl
│   ├── answers_ollama_2.jsonl
│   ├── grading_key.json          # Ignored in Git
│   ├── grading_sheet.json
│   ├── questions_public.json
│   ├── results_ollama_nomic-embed-text.json
│   ├── results_sentence_transformers_BAAI_bge-small-en-v1.5.json
│   └── results_sentence_transformers_BAAI_bge-small-en-v1.5_instr.json
├── reports/
│   ├── failures_ollama.jsonl       # Ignored in Git
│   ├── failures_st.jsonl           # Ignored in Git
│   ├── ollama.json
│   ├── ollama.raw.txt
│   ├── ollama.stderr.log           # Ignored in Git
│   ├── st.json
│   ├── st.raw.txt
│   └── st.stderr.log               # Ignored in Git
├── scripts/
│   ├── blind_grading.py
│   ├── evaluate_retrieval.py
│   ├── fetch_corpus.py
│   └── generate_answers.py
├── src/
│   └── month2_rag_manual/
│       ├── __init__.py
│       ├── chunker.py
│       ├── cli.py
│       ├── config.py
│       ├── embedder.py
│       ├── evaluation.py
│       ├── generator.py
│       ├── loader.py
│       ├── models.py
│       ├── pipeline.py
│       ├── retriever.py
│       ├── store.py
│       └── claude/
│           ├── __init__.py
│           ├── client.py
│           ├── exceptions.py
│           ├── models.py
│           ├── settings.py
│           └── trace.py
├── tests/
│   ├── claude/
│   │   ├── conftest.py
│   │   ├── test_client.py
│   │   └── test_client_helpers.py
│   ├── test_chunker.py
│   ├── test_config.py
│   ├── test_embedder.py
│   ├── test_evaluation.py
│   ├── test_fetch_corpus.py
│   ├── test_generator.py
│   ├── test_loader.py
│   ├── test_pipeline.py
│   ├── test_retriever.py
│   └── test_store.py
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock
```

## Prerequisites

- **Python 3.14** and **[uv](https://docs.astral.sh/uv/)** for dependency and environment management.
- **FAISS** (`faiss-cpu`, installed automatically via `uv sync`) for local vector indexing and similarity search.
- **[Ollama](https://ollama.com/)** running locally (`http://localhost:11434` by default) for local embedding models (such as `nomic-embed-text`) and local generation models (such as `llama3.1:8b`).
- **`sentence-transformers`** (installed via `uv`) for local embedding comparisons (such as `BAAI/bge-small-en-v1.5` or `BAAI/bge-m3`).
- Optional: an **Anthropic** API key (`ANTHROPIC_API_KEY`) if you want to run cloud generation comparisons against local Ollama models.
- **Docker is not needed** for this manual RAG project.

## Setup

```bash
uv sync
cp .env.example .env
```

## Corpus & Local Sources

Downloaded external files (`data/raw/`) and generated vector indexes (`data/index/`) are excluded via `.gitignore` so upstream repositories keep their original licenses and private local paths stay out of version control.

### 1. Download public sample files

```bash
uv run python scripts/fetch_corpus.py
```

### 2. Optional local folders
Configure source paths in `RagConfig` / environment variables (see `src/month2_rag_manual/config.py`) to point at local directories without duplicating files into `data/raw/`.

## Usage

### CLI (`rag-manual`)

```bash
# Build or reuse the vector index
uv run rag-manual index

# Force index rebuild
uv run rag-manual index --rebuild

# Query the index and display retrieved sources
uv run rag-manual ask "¿Qué hace el pipeline?" --top-k 5 --show-sources
```

### Evaluation & Benchmarking

- Retrieval evaluation scripts live in `scripts/evaluate_retrieval.py` (with failure dump support into `reports/`).
- Answer generation and blind grading workflows live in `scripts/generate_answers.py` and `scripts/blind_grading.py`.
- Finalized metrics, provider comparisons, and limitations are documented in `docs/BENCHMARK.md`.

## Linting & Tests

```bash
uv run ruff check .
uv run pytest -v
```
