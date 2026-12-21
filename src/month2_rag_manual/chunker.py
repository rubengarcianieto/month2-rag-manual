"""Split documents into overlapping chunks that prefer natural boundaries."""

from month2_rag_manual.models import Chunk, SourceDocument


def _best_cut(text: str, start: int, end: int, chunk_size: int) -> int:
    """Move end back to a paragraph or line break in the window's second half."""
    lowest = start + chunk_size // 2
    paragraph = text.rfind("\n\n", lowest, end)
    if paragraph != -1:
        return paragraph + 2
    line = text.rfind("\n", lowest, end)
    if line != -1:
        return line + 1
    return end


def split_spans(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) character offsets for each chunk."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")

    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            end = _best_cut(text, start, end, chunk_size)
        spans.append((start, end))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return spans


def chunk_document(
    document: SourceDocument, chunk_size: int, overlap: int
) -> list[Chunk]:
    """Split one document into Chunk objects."""
    chunks: list[Chunk] = []
    spans = split_spans(document.text, chunk_size, overlap)
    for index, (start, end) in enumerate(spans):
        text = document.text[start:end]
        if not text.strip():
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{document.path}#{index}",
                doc_path=document.path,
                start=start,
                end=end,
                text=text,
            )
        )
    return chunks


def chunk_documents(
    documents: list[SourceDocument], chunk_size: int, overlap: int
) -> list[Chunk]:
    """Split every document and return all chunks in order."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size, overlap))
    return chunks
