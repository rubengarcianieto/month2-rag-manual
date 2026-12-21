"""Unit tests for the chunker."""

import pytest

from month2_rag_manual.chunker import chunk_document, split_spans
from month2_rag_manual.models import SourceDocument


def make_document(text: str) -> SourceDocument:
    """Build a public document for tests."""
    return SourceDocument(path="a.md", origin="public", text=text, sha256="x")


def test_short_text_is_one_chunk() -> None:
    """Text shorter than chunk_size is not split."""
    assert split_spans("hello", 100, 10) == [(0, 5)]


def test_empty_text_gives_no_spans() -> None:
    """Nothing to split gives nothing."""
    assert split_spans("", 100, 10) == []


def test_prefers_paragraph_boundary() -> None:
    """The cut happens after the blank line, not in the middle of a word."""
    text = "A" * 500 + "\n\n" + "B" * 500

    assert split_spans(text, 800, 0) == [(0, 502), (502, 1002)]


def test_falls_back_to_line_boundary() -> None:
    """Without a blank line, a single newline is used."""
    text = "A" * 500 + "\n" + "B" * 500

    assert split_spans(text, 800, 0)[0] == (0, 501)


def test_hard_cut_when_no_boundary_exists() -> None:
    """Text without breaks is cut at chunk_size, with overlap."""
    assert split_spans("x" * 250, 100, 20) == [(0, 100), (80, 180), (160, 250)]


def test_spans_cover_the_text_and_overlap() -> None:
    """Every character is covered and consecutive chunks overlap."""
    text = "word " * 400
    spans = split_spans(text, 300, 50)

    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    for (prev_start, prev_end), (next_start, _) in zip(spans, spans[1:], strict=False):
        assert prev_start < next_start < prev_end
    assert all(end - start <= 300 for start, end in spans)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters_raise(size: int, overlap: int) -> None:
    """Bad sizes are rejected."""
    with pytest.raises(ValueError):
        split_spans("text", size, overlap)


def test_chunk_document_ids_and_offsets() -> None:
    """Chunk text equals the slice of the original text."""
    document = make_document("A" * 500 + "\n\n" + "B" * 500)
    chunks = chunk_document(document, 800, 0)

    assert chunks[0].chunk_id == "a.md#0"
    assert all(document.text[c.start : c.end] == c.text for c in chunks)


def test_whitespace_only_chunks_are_dropped() -> None:
    """A document of blanks produces no chunks."""
    assert chunk_document(make_document("  \n\n  "), 100, 10) == []
