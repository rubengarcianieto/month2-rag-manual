"""Shared data models for the RAG pipeline."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

Origin = Literal["public", "private"]


class SourceDocument(BaseModel):
    """One text file loaded from disk."""

    model_config = ConfigDict(frozen=True)

    path: str  # Label shown in answers, e.g. "owner/repo/README.md".
    origin: Origin
    text: str
    sha256: str


class Chunk(BaseModel):
    """A slice of a document: the unit that gets embedded."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_path: str
    start: int  # Character offsets in the original text.
    end: int
    text: str


class RetrievedChunk(BaseModel):
    """A chunk returned by a search, with its similarity score."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
    rank: int  # 1 = best match.
