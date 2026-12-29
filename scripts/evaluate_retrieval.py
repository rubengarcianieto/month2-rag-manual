"""Measure retrieval quality on the public question set."""

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from month2_rag_manual.config import RagConfig
from month2_rag_manual.embedder import create_embedder
from month2_rag_manual.evaluation import EvalCase, summarize_results
from month2_rag_manual.pipeline import build_index, load_or_build_index
from month2_rag_manual.retriever import retrieve

QUESTIONS_FILE = Path("eval/questions_public.json")
KS = (1, 3, 5)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the retrieval benchmark."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval benchmark.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding the index and measure index_seconds.",
    )
    parser.add_argument(
        "--failures-out",
        type=Path,
        default=None,
        help="Optional JSONL path to dump per-question misses (hit@k == 0).",
    )
    return parser.parse_args()


def get_st_version(provider: str) -> str | None:
    """Return installed sentence-transformers version when using that provider."""
    if provider != "sentence_transformers":
        return None
    try:
        return version("sentence-transformers")
    except PackageNotFoundError:
        return None


async def main() -> None:
    """Run the evaluation set, aggregate metrics, and save the JSON summary."""
    args = parse_args()
    config = RagConfig.from_env()
    raw = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    cases_inputs: list[tuple[str, set[str]]] = [
        (item["question"], set(item["expected_sources"])) for item in raw
    ]

    ranked_lists: list[list[str]] = []
    latencies: list[float] = []

    async with create_embedder(config) as embedder:
        index_seconds: float | None = None
        if args.rebuild:
            started = time.perf_counter()
            store = await build_index(config, embedder)
            index_seconds = round(time.perf_counter() - started, 2)
        else:
            store = await load_or_build_index(config, embedder)

        await embedder.embed_query("warm-up")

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

    if args.failures_out is not None:
        args.failures_out.parent.mkdir(parents=True, exist_ok=True)
        with args.failures_out.open("w", encoding="utf-8") as fh:
            for case in eval_cases:
                if not case.expected_sources:
                    continue
                top_ranked = list(case.ranked_sources[:report_k])
                if not (set(top_ranked) & case.expected_sources):
                    fh.write(
                        json.dumps(
                            {
                                "question": case.question,
                                "expected_sources": sorted(case.expected_sources),
                                "retrieved_sources": top_ranked,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    mean_query_seconds = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    num_chunks: int | None = None
    if hasattr(store, "_chunks"):
        num_chunks = len(store._chunks)
    elif hasattr(store, "_index") and hasattr(store._index, "ntotal"):
        num_chunks = int(store._index.ntotal)

    summary: dict[str, object] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "provider": config.embedding_provider,
        "model": config.active_embed_model(),
        "sentence_transformers_version": get_st_version(config.embedding_provider),
        "query_instruction": config.st_query_instruction,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "num_chunks": num_chunks,
        "top_k": report_k,
        "top_k_max": report_k,
        "total_cases": report.total_cases,
        "retrieval_cases": report.retrieval_cases,
        "abstain_cases": report.abstain_cases,
        "index_seconds": index_seconds,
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
    suffix = "_instr" if config.st_query_instruction else ""
    output = output_dir / f"results_{config.index_subdir().name}{suffix}.json"

    print(json.dumps(summary, indent=2))
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
