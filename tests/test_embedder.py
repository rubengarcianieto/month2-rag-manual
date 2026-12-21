"""Unit tests for OllamaEmbedder using httpx.MockTransport."""

import json
from collections.abc import Callable

import httpx
import numpy as np
import pytest

from month2_rag_manual.config import RagConfig
from month2_rag_manual.embedder import BATCH_SIZE, EmbeddingError, OllamaEmbedder

Handler = Callable[[httpx.Request], httpx.Response]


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
