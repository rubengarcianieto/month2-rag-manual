"""Index building and question answering."""

from month2_rag_manual.chunker import chunk_documents
from month2_rag_manual.config import RagConfig
from month2_rag_manual.embedder import Embedder
from month2_rag_manual.loader import load_documents
from month2_rag_manual.store import (
    MANIFEST_FILE,
    VectorStore,
    make_fingerprint,
    make_manifest,
    normalize,
)


async def build_index(config: RagConfig, embedder: Embedder) -> VectorStore:
    """Load, chunk and embed the corpus, then save the index."""
    documents = load_documents(config)
    chunks = chunk_documents(documents, config.chunk_size, config.chunk_overlap)
    print(f"Loaded {len(documents)} documents, {len(chunks)} chunks.")
    vectors = normalize(await embedder.embed_documents([c.text for c in chunks]))
    store = VectorStore.build(vectors, chunks)
    manifest = make_manifest(config, documents, len(chunks), store.dim)
    store.save(config.index_subdir(), manifest)
    return store


async def load_or_build_index(config: RagConfig, embedder: Embedder) -> VectorStore:
    """Reuse the saved index if it still matches the corpus and settings."""
    index_dir = config.index_subdir()
    if (index_dir / MANIFEST_FILE).exists():
        store, manifest = VectorStore.load(index_dir)
        documents = load_documents(config)
        if manifest.fingerprint() == make_fingerprint(config, documents):
            return store
        print("Index is stale; rebuilding.")
    return await build_index(config, embedder)
