"""Tests for privacy policy guards, index building, and reuse."""

from pathlib import Path

import numpy as np
import pytest

from month2_rag_manual.config import RagConfig
from month2_rag_manual.loader import load_documents
from month2_rag_manual.pipeline import (
    PrivacyPolicyError,
    ensure_cloud_allowed,
    load_or_build_index,
)


class CountingEmbedder:
    """Embedder that counts how many times documents are embedded."""

    def __init__(self) -> None:
        self.document_calls = 0

    async def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Count the call and return identical 2-D vectors."""
        self.document_calls += 1
        return np.tile([1.0, 0.0], (len(texts), 1))

    async def embed_query(self, text: str) -> np.ndarray:
        """Return a fixed query vector."""
        return np.array([1.0, 0.0])


def make_config(tmp_path: Path) -> RagConfig:
    """Config pointing at one tiny public document."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.md").write_text("hello world", encoding="utf-8")
    return RagConfig(raw_dir=raw, index_dir=tmp_path / "index")


def test_private_documents_cannot_go_to_anthropic() -> None:
    """A private label sent to Anthropic is refused."""
    with pytest.raises(PrivacyPolicyError):
        ensure_cloud_allowed(
            "anthropic", ["private/notes/x.md"], allow_private_cloud=False
        )


def test_public_documents_can_go_to_anthropic() -> None:
    """Public labels pass."""
    ensure_cloud_allowed(
        "anthropic", ["owner/repo/README.md"], allow_private_cloud=False
    )


def test_local_provider_never_blocks() -> None:
    """Ollama is local, so private documents are fine."""
    ensure_cloud_allowed(
        "ollama", ["private/notes/x.md"], allow_private_cloud=False
    )


def test_flag_allows_private_documents() -> None:
    """The explicit permission lifts the block."""
    ensure_cloud_allowed(
        "anthropic", ["private/notes/x.md"], allow_private_cloud=True
    )


def test_loader_labels_match_the_privacy_prefix(tmp_path: Path) -> None:
    """A private file loaded by the loader is caught by the guard."""
    note = tmp_path / "notes" / "x.md"
    note.parent.mkdir()
    note.write_text("secret", encoding="utf-8")
    config = RagConfig(raw_dir=tmp_path / "none", extra_source_paths=(note,))

    labels = [doc.path for doc in load_documents(config)]

    with pytest.raises(PrivacyPolicyError):
        ensure_cloud_allowed("anthropic", labels, allow_private_cloud=False)


async def test_index_is_reused_when_corpus_is_unchanged(tmp_path: Path) -> None:
    """A second call loads the saved index without embedding again."""
    config = make_config(tmp_path)
    embedder = CountingEmbedder()

    await load_or_build_index(config, embedder)
    await load_or_build_index(config, embedder)

    assert embedder.document_calls == 1


async def test_index_is_rebuilt_when_a_file_changes(tmp_path: Path) -> None:
    """Changing a file changes the fingerprint, so the index is rebuilt."""
    config = make_config(tmp_path)
    embedder = CountingEmbedder()
    await load_or_build_index(config, embedder)

    (config.raw_dir / "a.md").write_text("different text", encoding="utf-8")
    await load_or_build_index(config, embedder)

    assert embedder.document_calls == 2
