"""Embedding providers: shared async contract and the Ollama implementation."""

from types import TracebackType
from typing import Protocol, Self

import httpx
import numpy as np

from month2_rag_manual.config import RagConfig

OLLAMA_EMBED_PATH = "/api/embed"
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
BATCH_SIZE = 32


class EmbeddingError(Exception):
    """Raised when an embedding request fails or returns bad data."""


class Embedder(Protocol):
    """Contract every embedding provider must follow."""

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return a (len(texts), dim) float32 array."""
        ...

    async def embed_query(self, text: str) -> np.ndarray:
        """Return a (dim,) float32 vector."""
        ...


class OllamaEmbedder:
    """Async embedder that calls a local Ollama server."""

    def __init__(
        self,
        config: RagConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Create the HTTP client; the transport is injectable for tests."""
        self._client = httpx.AsyncClient(
            base_url=config.ollama_base_url,
            timeout=httpx.Timeout(config.timeout_seconds),
            transport=transport,
        )
        model = config.ollama_embed_model
        self._model = model
        # Only nomic models expect these task prefixes.
        is_nomic = "nomic" in model
        self._doc_prefix = DOCUMENT_PREFIX if is_nomic else ""
        self._query_prefix = QUERY_PREFIX if is_nomic else ""

    async def __aenter__(self) -> Self:
        """Enter the async context and return self."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the HTTP client on exit."""
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient."""
        await self._client.aclose()

    async def _embed_batch(self, inputs: list[str]) -> np.ndarray:
        """Send one request and validate the response shape."""
        payload = {"model": self._model, "input": inputs}
        try:
            response = await self._client.post(OLLAMA_EMBED_PATH, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Ollama request failed: {exc}") from exc
        except ValueError as exc:
            raise EmbeddingError("Ollama returned invalid JSON.") from exc

        embeddings = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != len(inputs):
            raise EmbeddingError("Ollama returned an unexpected number of vectors.")
        try:
            vectors = np.asarray(embeddings, dtype=np.float32)
        except ValueError as exc:
            raise EmbeddingError("Ollama returned vectors of different sizes.") from exc
        if vectors.ndim != 2:
            raise EmbeddingError("Ollama returned malformed vectors.")
        return vectors

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed texts in sequential batches; return a (n, dim) matrix."""
        if not texts:
            raise ValueError("texts must not be empty.")
        parts: list[np.ndarray] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            prefixed = [self._doc_prefix + text for text in batch]
            parts.append(await self._embed_batch(prefixed))
        return np.vstack(parts)

    async def embed_query(self, text: str) -> np.ndarray:
        """Embed one query; return a (dim,) vector."""
        vectors = await self._embed_batch([self._query_prefix + text])
        return vectors[0]


def create_embedder(config: RagConfig) -> OllamaEmbedder:
    """Return the embedder selected by config.embedding_provider."""
    if config.embedding_provider == "ollama":
        return OllamaEmbedder(config)
    raise ValueError(f"Unsupported embedding provider: {config.embedding_provider}")
