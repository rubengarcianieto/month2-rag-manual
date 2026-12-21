"""Unit tests for document discovery and loading."""

from pathlib import Path

import pytest

from month2_rag_manual.config import RagConfig
from month2_rag_manual.loader import discover_files, hash_text, load_documents


def write(path: Path, text: str) -> None:
    """Create a text file, making parent folders as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_discover_files_keeps_only_supported_and_visible(tmp_path: Path) -> None:
    """Hidden folders and unsupported suffixes are skipped."""
    write(tmp_path / "a.md", "x")
    write(tmp_path / "sub" / "b.py", "x")
    write(tmp_path / "c.png", "x")
    write(tmp_path / ".hidden" / "d.md", "x")

    names = [path.name for path in discover_files(tmp_path)]

    assert names == ["a.md", "b.py"]


def test_public_documents_use_relative_labels(tmp_path: Path) -> None:
    """Public labels are paths relative to raw_dir."""
    raw = tmp_path / "raw"
    write(raw / "owner" / "repo" / "README.md", "hello")

    documents = load_documents(RagConfig(raw_dir=raw))

    assert documents[0].path == "owner/repo/README.md"
    assert documents[0].origin == "public"


def test_private_documents_get_prefix(tmp_path: Path) -> None:
    """Private labels start with private/<folder>/."""
    raw = tmp_path / "raw"
    write(raw / "a.md", "public")
    notes = tmp_path / "notes"
    write(notes / "x.md", "secret")

    config = RagConfig(raw_dir=raw, extra_source_paths=(notes,))
    labels = {doc.path: doc.origin for doc in load_documents(config)}

    assert labels["private/notes/x.md"] == "private"


def test_single_private_file_is_supported(tmp_path: Path) -> None:
    """An extra path may point to one file instead of a folder."""
    note = tmp_path / "notes" / "design.md"
    write(note, "text")

    config = RagConfig(raw_dir=tmp_path / "missing", extra_source_paths=(note,))

    assert load_documents(config)[0].path == "private/notes/design.md"


def test_empty_and_binary_files_are_skipped(tmp_path: Path) -> None:
    """Empty and non-UTF-8 files are ignored."""
    raw = tmp_path / "raw"
    write(raw / "ok.md", "content")
    write(raw / "empty.md", "   \n")
    (raw / "bad.md").write_bytes(b"\xff\xfe\x00")

    documents = load_documents(RagConfig(raw_dir=raw))

    assert [doc.path for doc in documents] == ["ok.md"]


def test_missing_private_path_raises(tmp_path: Path) -> None:
    """A configured private path that does not exist is an error."""
    raw = tmp_path / "raw"
    write(raw / "a.md", "x")
    config = RagConfig(raw_dir=raw, extra_source_paths=(tmp_path / "nope",))

    with pytest.raises(FileNotFoundError):
        load_documents(config)


def test_no_documents_raises(tmp_path: Path) -> None:
    """With nothing to load the user gets a clear error."""
    with pytest.raises(ValueError, match="No documents"):
        load_documents(RagConfig(raw_dir=tmp_path / "missing"))


def test_sha256_matches_text_and_changes_with_it(tmp_path: Path) -> None:
    """The stored hash is the hash of the text."""
    raw = tmp_path / "raw"
    write(raw / "a.md", "one")
    first = load_documents(RagConfig(raw_dir=raw))[0]
    write(raw / "a.md", "two")
    second = load_documents(RagConfig(raw_dir=raw))[0]

    assert first.sha256 == hash_text("one")
    assert first.sha256 != second.sha256
