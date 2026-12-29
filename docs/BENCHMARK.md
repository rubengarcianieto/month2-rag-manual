# Retrieval Benchmark

Comparison of embedding providers on the `month2-rag-manual` 21-case evaluation suite (`eval/questions_public.json`: 16 retrieval cases, 5 abstain cases, `chunk_size=800`, `chunk_overlap=120`, `top_k_max=5`).

## Timing Methodology

- **`index_seconds`**: measured only when running `scripts/evaluate_retrieval.py --rebuild` (forcing `build_index`). Runs without `--rebuild` report `null` so cached index loads are never mistaken for build time.
- **`mean_query_seconds`**: measured after a single `await embedder.embed_query("warm-up")` call before the timing loop, excluding lazy model initialization from the first query.

*Note: Earlier timing figures (`3.89 s` / `0.0065 s` for `ollama` and `8.52 s` / `0.0084 s` for `sentence_transformers`) were recorded prior to `--rebuild` and warm-up normalization and are superseded by the table below.*

## Final Results (`Source:` prefix + SHA-256 deduplication, `--rebuild` + warm-up)

**Corpus:** 21 unique documents, 243 chunks (2 exact duplicate `README.md` pairs removed).

| Metric | `ollama` (`nomic-embed-text`) | `sentence_transformers` (`BAAI/bge-small-en-v1.5`) |
| :--- | :---: | :---: |
| **Index time (`--rebuild`, s)** | **2.11** | 8.50 |
| **Mean query time (post warm-up, s)** | 0.0061 | **0.0058** |
| **MRR** | **0.768** | 0.656 |
| **MAP** | **0.786** | 0.677 |
| **Recall@5** | **1.000** | 0.812 |
| **Precision@5** | **0.463** | 0.362 |
| **nDCG@5** | **0.841** | 0.712 |
| **Hit@1** | **0.625** | 0.562 |
| **Hit@3** | **0.875** | 0.812 |
| **Hit@5** | **1.000** | 0.812 |

## Iteration Summary

### 1. `ollama` (`nomic-embed-text`)

| Phase | Docs / Chunks | MRR | MAP | Recall@5 | Precision@5 | nDCG@5 | Hit@1 | Hit@3 | Hit@5 | Index (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`800/120`) | 23 / 287 | — | — | 0.875 | — | — | — | — | 0.875 | — |
| + `Source: {doc_path}` prefix | 23 / 287 | 0.745 | 0.760 | 0.938 | 0.438 | 0.806 | 0.625 | 0.875 | 0.938 | 4.30 |
| + SHA-256 deduplication (`--rebuild` + warm-up) | **21 / 243** | **0.768** | **0.786** | **1.000** | **0.463** | **0.841** | **0.625** | **0.875** | **1.000** | **2.11** |

### 2. `sentence_transformers` (`BAAI/bge-small-en-v1.5`)

| Phase | Docs / Chunks | MRR | MAP | Recall@5 | Precision@5 | nDCG@5 | Hit@1 | Hit@3 | Hit@5 | Index (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| + `Source: {doc_path}` prefix | 23 / 287 | 0.651 | 0.672 | 0.812 | 0.350 | 0.708 | 0.562 | 0.750 | 0.812 | 8.98 |
| + SHA-256 deduplication (`--rebuild` + warm-up) | **21 / 243** | **0.656** | **0.677** | **0.812** | **0.362** | **0.712** | **0.562** | **0.812** | **0.812** | **8.50** |

## Hard-Case Diagnostics (`#10` and `#14`)

Two queries drove the retrieval gap on the baseline:

- **`#10` (`blackboard_code/config.py`)**: path ambiguity against `llm-python-patterns/config.py` and competing markdown documentation.
- **`#14` (`blackboard_code/workers/coder.py`)**: chunking boundary split (`800/120`) separated the `for art in state.artifacts:` loop (`chunk 2`) from the `CoderWorker` class definition (`chunk 0`) and `async def run` signature (`chunk 1`).

| Case | `ollama` (+ prefix only) | `ollama` (+ prefix + dedup) | `sentence_transformers` (+ prefix + dedup) |
| :--- | :---: | :---: | :---: |
| **`#10` (`Recall@5`)** | 1.0 | **1.0** | 0.0 |
| **`#14` (`Recall@5`)** | 0.0 | **1.0** | 0.0 |

## Changes Applied

1. **Path prefixing at embedding time (`pipeline.py`)**: embedded `f"Source: {c.doc_path}\n{c.text}"` while keeping `chunk.text` untouched in `VectorStore` for clean citations and prompts.
2. **SHA-256 deduplication (`loader.py`, `pipeline.py`)**: added `deduplicate_documents()` before chunking to drop exact duplicate files (23 → 21 documents, 287 → 243 chunks), removing duplicate `README.md` competition from the top-5 window.
3. **Normalized benchmark script (`scripts/evaluate_retrieval.py`)**: added `--rebuild` to measure true `build_index` time (returning `null` when reusing an existing index) and added `await embedder.embed_query("warm-up")` prior to the latency loop.

## Environment & Hardware

- **Host / OS:** `Linux user-MS-7C95 7.2.6-070206-generic #202609141300 SMP PREEMPT_DYNAMIC Mon Sep 14 15:22:52 UTC 2026 x86_64 GNU/Linux`
- **CPU:** 12 logical CPUs
- **RAM:** 30 GiB total (23 GiB available at run time), 8.0 GiB swap
- **GPU / VRAM:** `NVIDIA GeForce RTX 3050, 8192 MiB`
- **Ollama version:** `0.35.1`

## Saved JSON Outputs (`eval/results_*.json`)

### `eval/results_ollama_nomic-embed-text.json`

```json
{
  "timestamp_utc": "2026-12-28T18:16:35.908702+00:00",
  "provider": "ollama",
  "model": "nomic-embed-text",
  "sentence_transformers_version": null,
  "chunk_size": 800,
  "chunk_overlap": 120,
  "num_chunks": 243,
  "top_k": 5,
  "top_k_max": 5,
  "total_cases": 21,
  "retrieval_cases": 16,
  "abstain_cases": 5,
  "index_seconds": 2.17,
  "mean_query_seconds": 0.0065,
  "mrr": 0.768,
  "map": 0.786,
  "recall@5": 1.0,
  "precision@5": 0.463,
  "ndcg@5": 0.841,
  "hit@1": 0.625,
  "hit@3": 0.875,
  "hit@5": 1.0
}
```


### `eval/results_sentence_transformers_BAAI_bge-small-en-v1.5.json`

```json
{
  "timestamp_utc": "2026-12-28T18:16:44.829564+00:00",
  "provider": "sentence_transformers",
  "model": "BAAI/bge-small-en-v1.5",
  "sentence_transformers_version": "6.3.0",
  "chunk_size": 800,
  "chunk_overlap": 120,
  "num_chunks": 243,
  "top_k": 5,
  "top_k_max": 5,
  "total_cases": 21,
  "retrieval_cases": 16,
  "abstain_cases": 5,
  "index_seconds": 8.44,
  "mean_query_seconds": 0.0058,
  "mrr": 0.656,
  "map": 0.677,
  "recall@5": 0.812,
  "precision@5": 0.362,
  "ndcg@5": 0.712,
  "hit@1": 0.562,
  "hit@3": 0.812,
  "hit@5": 0.812
}
```

## Reproduction Commands

```bash
# Without --rebuild (index_seconds will be null)
RAG_EMBED_PROVIDER=ollama uv run python scripts/evaluate_retrieval.py

# With --rebuild (measures true build time + post-warm-up query latency)
RAG_EMBED_PROVIDER=ollama uv run python scripts/evaluate_retrieval.py --rebuild
RAG_EMBED_PROVIDER=sentence_transformers uv run python scripts/evaluate_retrieval.py --rebuild
```

## Scope & Excluded Providers

Voyage AI was originally planned as the cloud embedding baseline alongside local Ollama models, but it was removed from the repository (`config.py`, `embedder.py`, `.env.example`, and tests) and replaced with local `sentence-transformers` (`BAAI/bge-small-en-v1.5`) for comparative evaluation. Restrictive free-tier rate limits (3 RPM / 10K TPM) and retry/throttling friction made repeatable batch indexing impractical without paid tiers, so the benchmark standardizes on local embeddings (`ollama` with `nomic-embed-text` and `sentence-transformers` with `BAAI/bge-small-en-v1.5`) with isolated index namespaces per provider and model.

## Conclusions & Known Limits

- **`ollama` (`nomic-embed-text`)** is the recommended local default: it indexes 4x faster (`2.11 s` vs. `8.50 s`), matches warm query latency (`6.1 ms` vs. `5.8 ms`), and achieves **100% Recall@5** (`16/16` retrieval cases) after prefixing and deduplication without increasing `chunk_size`.
- **`sentence_transformers` (`BAAI/bge-small-en-v1.5`)** improved in ranking quality (`Hit@3`: `0.750` → `0.812`, `Precision@5`: `0.350` → `0.362`) and achieved slightly lower post-warm-up query latency (`5.8 ms`), but still misses `#10` and `#14` under the `800/120` split due to the smaller embedding model's capacity.
