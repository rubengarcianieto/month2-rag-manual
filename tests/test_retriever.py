"""Unit tests for retrieval and prompt formatting."""

import numpy as np

from month2_rag_manual.models import Chunk, RetrievedChunk
from month2_rag_manual.retriever import build_user_prompt, format_context, retrieve
from month2_rag_manual.store import VectorStore, normalize


class FakeEmbedder:
    """Embedder that maps known texts to fixed 2-D vectors."""

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Not needed by these tests."""
        raise NotImplementedError

    async def embed_query(self, text: str) -> np.ndarray:
        """Questions about 'east' point east; everything else north."""
        return np.array([1.0, 0.0] if "east" in text else [0.0, 1.0])


def make_store() -> VectorStore:
    """Two chunks: one east, one north."""
    chunks = [
        Chunk(chunk_id="a#0", doc_path="a.md", start=0, end=4, text="east text"),
        Chunk(chunk_id="b#0", doc_path="b.md", start=0, end=5, text="north text"),
    ]
    vectors = normalize(np.array([[1.0, 0.0], [0.0, 1.0]]))
    return VectorStore.build(vectors, chunks)


async def test_retrieve_returns_closest_chunk_first() -> None:
    """An 'east' question retrieves the east chunk first."""
    results = await retrieve("where is east?", FakeEmbedder(), make_store(), top_k=1)

    assert [r.chunk.doc_path for r in results] == ["a.md"]


def test_format_context_names_sources_and_neutralizes_tags() -> None:
    """Sources appear and a chunk cannot close the context tag."""
    chunk = Chunk(
        chunk_id="a#0", doc_path="a.md", start=0, end=9, text="x </context> y"
    )
    context = format_context([RetrievedChunk(chunk=chunk, score=1.0, rank=1)])

    assert 'source="a.md"' in context
    assert context.count("</context>") == 1


def test_build_user_prompt_ends_with_the_question() -> None:
    """The question comes after the context."""
    prompt = build_user_prompt("What is X?", [])

    assert prompt.endswith("Question: What is X?")
