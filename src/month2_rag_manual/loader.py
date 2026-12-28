"""Find text files on disk and load them as SourceDocument objects."""

import hashlib
from pathlib import Path

from month2_rag_manual.config import RagConfig
from month2_rag_manual.models import Origin, SourceDocument

SUPPORTED_SUFFIXES = {".md", ".py", ".txt"}
MAX_FILE_BYTES = 1_000_000
PRIVATE_PREFIX = "private/"


def hash_text(text: str) -> str:
    """Return the SHA-256 hex digest of a text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def deduplicate_documents(documents: list[SourceDocument]) -> list[SourceDocument]:
    """Remove exact duplicate documents keeping the first occurrence."""
    seen: set[str] = set()
    unique: list[SourceDocument] = []
    for doc in documents:
        digest = doc.sha256 or hash_text(doc.text)
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(doc)
    return unique


def discover_files(root: Path) -> list[Path]:
    """Return supported, non-hidden files under root (or root itself), sorted."""
    base = root.parent if root.is_file() else root
    candidates = [root] if root.is_file() else list(root.rglob("*"))
    found: list[Path] = []
    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if any(part.startswith(".") for part in path.relative_to(base).parts):
            continue
        found.append(path)
    return sorted(found)


def read_document(path: Path, label: str, origin: Origin) -> SourceDocument | None:
    """Read one file; return None if it is too big, not UTF-8 or empty."""
    if path.stat().st_size > MAX_FILE_BYTES:
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None
    if not text.strip():
        return None
    return SourceDocument(path=label, origin=origin, text=text, sha256=hash_text(text))


def load_root(root: Path, origin: Origin) -> list[SourceDocument]:
    """Load every supported file under one source root."""
    if not root.exists():
        raise FileNotFoundError(f"Source path not found: {root}")
    base = root.parent if root.is_file() else root
    documents: list[SourceDocument] = []
    for path in discover_files(root):
        relative = path.relative_to(base).as_posix()
        if origin == "public":
            label = relative
        else:
            label = f"{PRIVATE_PREFIX}{base.name}/{relative}"
        document = read_document(path, label, origin)
        if document is not None:
            documents.append(document)
    return documents


def load_documents(config: RagConfig) -> list[SourceDocument]:
    """Load the public corpus plus any extra private sources."""
    documents: list[SourceDocument] = []
    if config.raw_dir.exists():
        documents.extend(load_root(config.raw_dir, "public"))
    for extra in config.extra_source_paths:
        documents.extend(load_root(extra, "private"))
    if not documents:
        raise ValueError("No documents found. Run scripts/fetch_corpus.py first.")
    return documents
