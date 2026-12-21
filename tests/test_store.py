"""Unit tests for the vector store."""

from pathlib import Path

import faiss
import numpy as np
import pytest

from month2_rag_manual.config import RagConfig
from month2_rag_manual.models import Chunk, SourceDocument
from month2_rag_manual.store import (
    IndexManifest,
    VectorStore,
    make_fingerprint,
    make_manifest,
    normalize,
)


def make_chunks(count: int) -> list[Chunk]:
    """Build simple chunks named d#0, d#1..."""
    return [
        Chunk(chunk_id=f"d#{i}", doc_path="d", start=0, end=1, text=f"t{i}")
        for i in range(count)
    ]


def make_store() -> VectorStore:
    """Three 2-D vectors: east, north and north-east."""
    vectors = normalize(np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32))
    return VectorStore.build(vectors, make_chunks(3))


def test_normalize_gives_unit_length() -> None:
    """Every row has length 1 afterwards."""
    result = normalize(np.array([[3.0, 4.0], [1.0, 0.0]]))

    assert np.linalg.norm(result, axis=1) == pytest.approx([1.0, 1.0])


def test_normalize_rejects_zero_vector() -> None:
    """A zero vector has no direction."""
    with pytest.raises(ValueError):
        normalize(np.array([[0.0, 0.0]]))


def test_search_returns_best_match_first() -> None:
    """The east vector is closest to an east query, then north-east."""
    results = make_store().search(normalize(np.array([1.0, 0.0])), top_k=2)

    assert [r.chunk.chunk_id for r in results] == ["d#0", "d#2"]
    assert results[0].rank == 1
    assert results[0].score == pytest.approx(1.0)
    assert results[0].score > results[1].score


def test_top_k_larger_than_index_returns_everything() -> None:
    """Asking for more than exists returns all rows."""
    results = make_store().search(normalize(np.array([1.0, 0.0])), top_k=10)

    assert len(results) == 3


def test_wrong_query_dimension_raises() -> None:
    """A 3-D query on a 2-D index is a bug."""
    with pytest.raises(ValueError):
        make_store().search(np.array([1.0, 0.0, 0.0]), top_k=1)


def test_build_requires_one_vector_per_chunk() -> None:
    """Row count and chunk count must match."""
    with pytest.raises(ValueError):
        VectorStore.build(np.ones((2, 2), dtype=np.float32), make_chunks(3))


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    """A reloaded store answers the same query identically."""
    store = make_store()
    manifest = IndexManifest(
        embedding_provider="ollama",
        embedding_model="m",
        dim=2,
        chunk_size=800,
        chunk_overlap=120,
        corpus={"d": "abc"},
        num_chunks=3,
        created_at="2026-12-15T00:00:00+00:00",
    )
    store.save(tmp_path, manifest)

    loaded, loaded_manifest = VectorStore.load(tmp_path)
    query = normalize(np.array([1.0, 0.0]))

    assert loaded_manifest == manifest
    assert [r.chunk for r in loaded.search(query, 3)] == [
        r.chunk for r in store.search(query, 3)
    ]


def test_manifest_fingerprint_detects_changes() -> None:
    """Changing a file or a chunk setting changes the fingerprint."""
    document = SourceDocument(path="a.md", origin="public", text="x", sha256="1")
    changed = SourceDocument(path="a.md", origin="public", text="y", sha256="2")
    config = RagConfig()
    manifest = make_manifest(config, [document], num_chunks=1, dim=2)

    assert manifest.fingerprint() == make_fingerprint(config, [document])
    assert manifest.fingerprint() != make_fingerprint(config, [changed])
    other = RagConfig(chunk_size=400, chunk_overlap=50)
    assert manifest.fingerprint() != make_fingerprint(other, [document])


def test_search_empty_index_returns_empty_list() -> None:
    """An empty FAISS index returns no results instead of crashing."""
    empty_index = faiss.IndexFlatIP(2)
    store = VectorStore(empty_index, [])

    assert store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=3) == []


def test_manifest_fingerprint_detects_provider_and_model_changes() -> None:
    """Changing the embedding provider or model changes the fingerprint."""
    document = SourceDocument(path="a.md", origin="public", text="x", sha256="1")
    config = RagConfig(
        embedding_provider="ollama",
        ollama_embed_model="nomic-embed-text",
    )
    manifest = make_manifest(config, [document], num_chunks=1, dim=768)

    different_model = RagConfig(
        embedding_provider="ollama",
        ollama_embed_model="mxbai-embed-large",
    )
    different_provider = RagConfig(
        embedding_provider="voyage",
        voyage_api_key="test-key",
        voyage_embed_model="voyage-3-lite",
    )

    assert manifest.fingerprint() != make_fingerprint(different_model, [document])
    assert manifest.fingerprint() != make_fingerprint(different_provider, [document])
