"""Embedding providers: shared async contract, Ollama, and Sentence Transformers."""

import asyncio
from types import TracebackType
from typing import Any, Protocol, Self

import httpx
import numpy as np

from month2_rag_manual.config import RagConfig

OLLAMA_EMBED_PATH = "/api/embed"
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
BATCH_SIZE = 32
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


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
            base_url=config.ollama_base_url.rstrip("/"),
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
        """Send one batch to Ollama's /api/embed endpoint and validate vectors."""
        payload: dict[str, object] = {
            "model": self._model,
            "input": inputs,
        }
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
        """Embed documents in sequential batches."""
        if not texts:
            raise ValueError("texts must not be empty.")
        prefixed = [f"{self._doc_prefix}{text}" for text in texts]
        parts: list[np.ndarray] = []
        for start in range(0, len(prefixed), BATCH_SIZE):
            batch = prefixed[start : start + BATCH_SIZE]
            parts.append(await self._embed_batch(batch))
        return np.vstack(parts)

    async def embed_query(self, text: str) -> np.ndarray:
        """Embed one query; return a (dim,) float32 vector."""
        vectors = await self._embed_batch([f"{self._query_prefix}{text}"])
        return vectors[0]


class SentenceTransformersEmbedder:
    """Local embedder backed by sentence-transformers."""

    def __init__(self, config: RagConfig) -> None:
        """Store model configuration; the model loads lazily on first use."""
        self._model_name = config.sentence_transformers_model
        self._model: Any = None
        use_instruction = config.st_query_instruction
        self._query_prefix = BGE_QUERY_INSTRUCTION if use_instruction else ""

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError("sentence-transformers is not installed.") from exc

        try:
            self._model = SentenceTransformer(self._model_name)
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load model {self._model_name!r}: {exc}"
            ) from exc

        return self._model

    async def __aenter__(self) -> Self:
        """Enter the async context and return self."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Clean up resources on exit."""
        await self.aclose()

    async def aclose(self) -> None:
        """Release cached model reference."""
        self._model = None

    def _encode_sync(self, texts: list[str]) -> np.ndarray:
        """Run synchronous encoding in a worker thread."""
        model = self._get_model()
        try:
            vectors = model.encode(
                texts,
                batch_size=BATCH_SIZE,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"SentenceTransformer encoding failed: {exc}") from exc

        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != len(texts):
            raise EmbeddingError("SentenceTransformer returned malformed vectors.")
        return array

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed documents locally without blocking the event loop."""
        if not texts:
            raise ValueError("texts must not be empty.")
        return await asyncio.to_thread(self._encode_sync, texts)

    async def embed_query(self, text: str) -> np.ndarray:
        """Embed one query locally; return a (dim,) float32 vector."""
        vectors = await asyncio.to_thread(
            self._encode_sync, [self._query_prefix + text]
        )
        return vectors[0]


def create_embedder(
    config: RagConfig,
) -> OllamaEmbedder | SentenceTransformersEmbedder:
    """Return the embedder selected by config.embedding_provider."""
    if config.embedding_provider == "ollama":
        return OllamaEmbedder(config)
    if config.embedding_provider == "sentence_transformers":
        return SentenceTransformersEmbedder(config)
    raise ValueError(f"Unsupported embedding provider: {config.embedding_provider}")
