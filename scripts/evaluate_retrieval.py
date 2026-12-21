"""Measure retrieval quality on the public question set."""

import asyncio
import json
import time
from pathlib import Path

from month2_rag_manual.config import RagConfig
from month2_rag_manual.embedder import create_embedder
from month2_rag_manual.evaluation import EvalCase, summarize_results
from month2_rag_manual.pipeline import load_or_build_index
from month2_rag_manual.retriever import retrieve

QUESTIONS_FILE = Path("eval/questions_public.json")
KS = (1, 3, 5)


async def main() -> None:
    """Run the evaluation set, aggregate metrics, and save the JSON summary."""
    config = RagConfig.from_env()
    raw = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    cases_inputs: list[tuple[str, set[str]]] = [
        (item["question"], set(item["expected_sources"]))
        for item in raw
    ]

    ranked_lists: list[list[str]] = []
    latencies: list[float] = []

    async with create_embedder(config) as embedder:
        started = time.perf_counter()
        store = await load_or_build_index(config, embedder)
        index_seconds = time.perf_counter() - started

        for question, _expected in cases_inputs:
            begin = time.perf_counter()
            results = await retrieve(question, embedder, store, max(KS))
            latencies.append(time.perf_counter() - begin)
            ranked_lists.append([r.chunk.doc_path for r in results])

    eval_cases = [
        EvalCase(
            question=question,
            expected_sources=expected,
            ranked_sources=ranked,
        )
        for (question, expected), ranked in zip(cases_inputs, ranked_lists, strict=True)
    ]

    report_k = max(KS)
    report = summarize_results(eval_cases, k=report_k)

    mean_query_seconds = (
        round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    )

    summary: dict[str, object] = {
        "provider": config.embedding_provider,
        "model": config.active_embed_model(),
        "chunk_size": config.chunk_size,
        "top_k_max": report_k,
        "total_cases": report.total_cases,
        "retrieval_cases": report.retrieval_cases,
        "abstain_cases": report.abstain_cases,
        "index_seconds": round(index_seconds, 2),
        "mean_query_seconds": mean_query_seconds,
        "mrr": round(report.mrr, 3),
        "map": round(report.map_score, 3),
        f"recall@{report_k}": round(report.recall_at_k, 3),
        f"precision@{report_k}": round(report.precision_at_k, 3),
        f"ndcg@{report_k}": round(report.ndcg_at_k, 3),
    }

    for k in KS:
        k_report = summarize_results(eval_cases, k=k)
        summary[f"hit@{k}"] = round(k_report.hit_rate_at_k, 3)

    output_dir = Path("eval")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"results_{config.index_subdir().name}.json"

    print(json.dumps(summary, indent=2))
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
