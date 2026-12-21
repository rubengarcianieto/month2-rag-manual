"""FAISS vector index, persistence and a manifest that detects stale indexes."""

import json
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np
from pydantic import BaseModel

from month2_rag_manual.config import RagConfig
from month2_rag_manual.models import Chunk, RetrievedChunk, SourceDocument

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "manifest.json"


class IndexManifest(BaseModel):
    """Facts about how an index was built."""

    embedding_provider: str
    embedding_model: str
    dim: int
    chunk_size: int
    chunk_overlap: int
    corpus: dict[str, str]  # Document label -> sha256.
    num_chunks: int
    created_at: str

    def fingerprint(self) -> dict[str, object]:
        """Return the fields that must match for the index to be reusable."""
        return {
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "corpus": self.corpus,
        }


def make_fingerprint(
    config: RagConfig, documents: list[SourceDocument]
) -> dict[str, object]:
    """Return the fingerprint the current config and corpus would produce."""
    return {
        "embedding_provider": config.embedding_provider,
        "embedding_model": config.active_embed_model(),
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "corpus": {doc.path: doc.sha256 for doc in documents},
    }


def make_manifest(
    config: RagConfig, documents: list[SourceDocument], num_chunks: int, dim: int
) -> IndexManifest:
    """Create the manifest for a freshly built index."""
    return IndexManifest(
        embedding_provider=config.embedding_provider,
        embedding_model=config.active_embed_model(),
        dim=dim,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        corpus={doc.path: doc.sha256 for doc in documents},
        num_chunks=num_chunks,
        created_at=datetime.now(UTC).isoformat(),
    )


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1; accepts one vector or a matrix."""
    array = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(array, axis=-1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("A zero vector cannot be normalized.")
    return array / lengths


class VectorStore:
    """Exact cosine-similarity search over chunk embeddings."""

    def __init__(self, index: faiss.Index, chunks: list[Chunk]) -> None:
        """Wrap a FAISS index and the chunks in the same row order."""
        if index.ntotal != len(chunks):
            raise ValueError("Index rows and chunks must have the same length.")
        self._index = index
        self._chunks = chunks

    @classmethod
    def build(cls, vectors: np.ndarray, chunks: list[Chunk]) -> "VectorStore":
        """Create a store from already-normalized (n, dim) vectors."""
        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Need one vector per chunk.")
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        return cls(index, chunks)

    @property
    def dim(self) -> int:
        """Vector dimension of this index."""
        return int(self._index.d)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        """Return the top_k most similar chunks, best first."""
        query = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dim:
            raise ValueError("Query dimension does not match the index.")
        if top_k <= 0 or self._index.ntotal == 0:
            return []
        k = min(top_k, self._index.ntotal)
        scores, rows = self._index.search(query, k)
        results: list[RetrievedChunk] = []
        for rank, (score, row) in enumerate(zip(scores[0], rows[0], strict=True), 1):
            if row == -1:
                continue
            chunk = self._chunks[int(row)]
            results.append(RetrievedChunk(chunk=chunk, score=float(score), rank=rank))
        return results

    def save(self, directory: Path, manifest: IndexManifest) -> None:
        """Write index, chunks and manifest into a folder."""
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / INDEX_FILE))
        chunks_json = json.dumps(
            [chunk.model_dump() for chunk in self._chunks], ensure_ascii=False
        )
        (directory / CHUNKS_FILE).write_text(chunks_json, encoding="utf-8")
        manifest_json = manifest.model_dump_json(indent=2)
        (directory / MANIFEST_FILE).write_text(manifest_json, encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> tuple["VectorStore", IndexManifest]:
        """Read a store and its manifest from a folder."""
        index = faiss.read_index(str(directory / INDEX_FILE))
        raw_chunks = json.loads((directory / CHUNKS_FILE).read_text(encoding="utf-8"))
        chunks = [Chunk.model_validate(item) for item in raw_chunks]
        raw_manifest = (directory / MANIFEST_FILE).read_text(encoding="utf-8")
        manifest = IndexManifest.model_validate_json(raw_manifest)
        return cls(index, chunks), manifest
