"""Batch-generate RAG answers and audit metrics for benchmark evaluation."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from month2_rag_manual.config import RagConfig
from month2_rag_manual.embedder import create_embedder
from month2_rag_manual.generator import GenerationError, create_generator
from month2_rag_manual.pipeline import answer_question, load_or_build_index
from month2_rag_manual.retriever import retrieve


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a questions file against the RAG index and save JSONL results."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="Path to a JSON list of strings/objects or JSONL with a 'question' field.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL path for generated answers and telemetry.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per question.",
    )
    return parser.parse_args()


def _load_questions(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        items = parsed if isinstance(parsed, list) else [parsed]

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        if isinstance(item, str):
            normalized.append({"id": f"q{idx}", "question": item})
        elif isinstance(item, dict) and "question" in item:
            normalized.append(
                {
                    "id": item.get("id", f"q{idx}"),
                    "question": item["question"],
                }
            )
        else:
            raise ValueError(f"Unsupported question entry at index {idx}: {item!r}")
    return normalized


async def _run(args: argparse.Namespace) -> None:
    config = RagConfig()
    questions = _load_questions(args.questions)
    embedder = create_embedder(config)
    store = await load_or_build_index(config, embedder)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    async with create_generator(config) as generator:
        for entry in questions:
            question = entry["question"]
            try:
                generation = await answer_question(
                    question=question,
                    config=config,
                    embedder=embedder,
                    store=store,
                    generator=generator,
                    top_k=args.top_k,
                )
                sources = await retrieve(question, embedder, store, args.top_k)
                records.append(
                    {
                        "id": entry["id"],
                        "question": question,
                        "answer": generation.text,
                        "provider": generation.provider,
                        "model": generation.model,
                        "input_tokens": generation.input_tokens,
                        "output_tokens": generation.output_tokens,
                        "latency_seconds": generation.latency_seconds,
                        "prompt_sha256": generation.prompt_sha256,
                        "sources": [
                            {
                                "doc_path": s.chunk.doc_path,
                                "score": s.score,
                            }
                            for s in sources
                        ],
                        "error": None,
                    }
                )
            except GenerationError as exc:
                records.append(
                    {
                        "id": entry["id"],
                        "question": question,
                        "answer": None,
                        "error": str(exc),
                    }
                )

    with args.output.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records)} records to {args.output}")


def main() -> None:
    """Script entrypoint."""
    args = _parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
