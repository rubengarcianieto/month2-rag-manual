"""Command-line interface for building the index and querying the RAG pipeline."""

import argparse
import asyncio
import sys

from month2_rag_manual.config import RagConfig
from month2_rag_manual.embedder import create_embedder
from month2_rag_manual.generator import create_generator
from month2_rag_manual.pipeline import (
    PrivacyPolicyError,
    answer_question,
    build_index,
    load_or_build_index,
)
from month2_rag_manual.retriever import retrieve


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="rag-manual")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser(
        "index", help="Build or rebuild the vector index."
    )
    index_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding the index even if the manifest matches.",
    )

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the index.")
    ask_parser.add_argument("question", help="Question to answer.")
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve.",
    )
    ask_parser.add_argument(
        "--show-sources",
        action="store_true",
        help="Print retrieved chunk paths and scores.",
    )

    return parser.parse_args()


async def _run(args: argparse.Namespace) -> None:
    config = RagConfig()
    embedder = create_embedder(config)

    if args.command == "index":
        store = (
            await build_index(config, embedder)
            if args.rebuild
            else await load_or_build_index(config, embedder)
        )
        print(f"Index ready: {store.dim} dims.")
        return

    store = await load_or_build_index(config, embedder)
    async with create_generator(config) as generator:
        result = await answer_question(
            question=args.question,
            config=config,
            embedder=embedder,
            store=store,
            generator=generator,
            top_k=args.top_k,
        )

    print(result.text)
    print(
        f"\n[{result.provider}/{result.model} | "
        f"in={result.input_tokens} out={result.output_tokens} "
        f"latency={result.latency_seconds:.2f}s]"
    )

    if args.show_sources:
        chunks = await retrieve(args.question, embedder, store, args.top_k)
        print("\nSources:")
        for item in chunks:
            print(f"- {item.chunk.doc_path} (score={item.score:.4f})")


def main() -> None:
    """CLI entrypoint."""
    args = _parse_args()
    try:
        asyncio.run(_run(args))
    except PrivacyPolicyError as exc:
        print(f"Privacy policy error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
