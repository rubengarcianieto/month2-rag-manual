"""Unit tests for OllamaEmbedder and SentenceTransformersEmbedder."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np
import pytest

from month2_rag_manual.config import RagConfig
from month2_rag_manual.embedder import (
    BATCH_SIZE,
    BGE_QUERY_INSTRUCTION,
    EmbeddingError,
    OllamaEmbedder,
    SentenceTransformersEmbedder,
    create_embedder,
)

Handler = Callable[[httpx.Request], httpx.Response]


class FakeModel:
    """Stand-in for SentenceTransformer that returns fixed vectors."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.seen_texts: list[list[str]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> Any:
        """Record received texts and return the preset result or raise it."""
        self.seen_texts.append(list(texts))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def make_embedder(handler: Handler) -> OllamaEmbedder:
    """Build an embedder wired to a mock transport."""
    return OllamaEmbedder(RagConfig(), transport=httpx.MockTransport(handler))


def vectors_response(request: httpx.Request) -> httpx.Response:
    """Return one 3-dim vector per input text."""
    inputs = json.loads(request.content)["input"]
    return httpx.Response(200, json={"embeddings": [[1.0, 0.0, 0.0]] * len(inputs)})


async def test_embed_documents_returns_float32_matrix() -> None:
    """Two texts give a (2, 3) float32 matrix."""
    async with make_embedder(vectors_response) as embedder:
        result = await embedder.embed_documents(["a", "b"])

    assert result.shape == (2, 3)
    assert result.dtype == np.float32


async def test_prefixes_are_sent_for_nomic() -> None:
    """Documents and queries use different nomic prefixes."""
    seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["input"])
        return vectors_response(request)

    async with make_embedder(handler) as embedder:
        await embedder.embed_documents(["doc"])
        query_vector = await embedder.embed_query("question")

    assert seen == [["search_document: doc"], ["search_query: question"]]
    assert query_vector.shape == (3,)


async def test_documents_are_split_into_batches() -> None:
    """BATCH_SIZE + 1 texts need two requests."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return vectors_response(request)

    async with make_embedder(handler) as embedder:
        result = await embedder.embed_documents(["x"] * (BATCH_SIZE + 1))

    assert calls == 2
    assert result.shape == (BATCH_SIZE + 1, 3)


async def test_http_error_raises_embedding_error() -> None:
    """A 500 response becomes EmbeddingError."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    async with make_embedder(handler) as embedder:
        with pytest.raises(EmbeddingError):
            await embedder.embed_documents(["a"])


async def test_connection_error_raises_embedding_error() -> None:
    """Ollama being down becomes EmbeddingError."""

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    async with make_embedder(handler) as embedder:
        with pytest.raises(EmbeddingError):
            await embedder.embed_query("a")


async def test_wrong_vector_count_raises_embedding_error() -> None:
    """One vector for two inputs is rejected."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})

    async with make_embedder(handler) as embedder:
        with pytest.raises(EmbeddingError):
            await embedder.embed_documents(["a", "b"])


async def test_empty_texts_raise_value_error() -> None:
    """An empty list is a caller bug."""
    async with make_embedder(vectors_response) as embedder:
        with pytest.raises(ValueError, match="must not be empty"):
            await embedder.embed_documents([])


async def test_st_embed_query_returns_3d_vector() -> None:
    """SentenceTransformersEmbedder returns a (3,) vector for queries."""
    fake_model = FakeModel(np.array([[0.1, 0.2, 0.3]], dtype=np.float32))
    embedder = SentenceTransformersEmbedder(RagConfig())
    embedder._model = fake_model

    vector = await embedder.embed_query("hello")

    assert vector.shape == (3,)
    assert fake_model.seen_texts == [["hello"]]


async def test_st_embed_query_applies_bge_instruction() -> None:
    """When st_query_instruction is True, the query starts with BGE_QUERY_INSTRUCTION."""
    fake_model = FakeModel(np.array([[0.1, 0.2, 0.3]], dtype=np.float32))
    config = RagConfig(st_query_instruction=True)
    embedder = SentenceTransformersEmbedder(config)
    embedder._model = fake_model

    vector = await embedder.embed_query("what is RAG?")

    assert vector.shape == (3,)
    assert len(fake_model.seen_texts) == 1
    assert len(fake_model.seen_texts[0]) == 1
    assert fake_model.seen_texts[0][0].startswith(BGE_QUERY_INSTRUCTION)


async def test_st_model_error_raises_embedding_error() -> None:
    """Exceptions raised by the model are wrapped in EmbeddingError."""
    fake_model = FakeModel(RuntimeError("boom"))
    embedder = SentenceTransformersEmbedder(RagConfig())
    embedder._model = fake_model

    with pytest.raises(EmbeddingError):
        await embedder.embed_query("hello")


async def test_st_empty_texts_raise_value_error() -> None:
    """An empty list is rejected with ValueError."""
    fake_model = FakeModel(np.zeros((0, 3), dtype=np.float32))
    embedder = SentenceTransformersEmbedder(RagConfig())
    embedder._model = fake_model

    with pytest.raises(ValueError, match="must not be empty"):
        await embedder.embed_documents([])

def test_create_embedder_rejects_unknown_provider() -> None:
    """An unsupported provider is a configuration bug."""
    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        create_embedder(RagConfig(embedding_provider="nope"))  # type: ignore[arg-type]
