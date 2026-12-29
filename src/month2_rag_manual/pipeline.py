"""Index building and question answering."""

from collections.abc import Iterable

from month2_rag_manual.chunker import chunk_documents
from month2_rag_manual.config import RagConfig
from month2_rag_manual.embedder import Embedder
from month2_rag_manual.generator import GenerationResult, Generator
from month2_rag_manual.loader import (
    PRIVATE_PREFIX,
    deduplicate_documents,
    load_documents,
)
from month2_rag_manual.retriever import SYSTEM_PROMPT, build_user_prompt, retrieve
from month2_rag_manual.store import (
    MANIFEST_FILE,
    VectorStore,
    make_fingerprint,
    make_manifest,
    normalize,
)

CLOUD_PROVIDERS = {"anthropic"}


class PrivacyPolicyError(Exception):
    """Raised when private documents would be sent to a cloud provider."""


def ensure_cloud_allowed(
    provider: str,
    doc_paths: Iterable[str],
    *,
    allow_private_cloud: bool,
) -> None:
    """Block sending private/* chunks to cloud providers unless allowed."""
    if provider not in CLOUD_PROVIDERS or allow_private_cloud:
        return

    blocked: list[str] = []
    for path in doc_paths:
        if path.startswith(PRIVATE_PREFIX):
            blocked.append(path)

    if blocked:
        raise PrivacyPolicyError(
            f"Refusing to send private documents to {provider}: "
            f"{sorted(set(blocked))}"
        )


async def build_index(config: RagConfig, embedder: Embedder) -> VectorStore:
    """Load, chunk and embed the corpus, then save the index."""
    raw_documents = load_documents(config)
    documents = deduplicate_documents(raw_documents)
    chunks = chunk_documents(documents, config.chunk_size, config.chunk_overlap)
    print(f"Loaded {len(documents)} documents, {len(chunks)} chunks.")
    vectors = normalize(
        await embedder.embed_documents(
            [f"Source: {c.doc_path}\n{c.text}" for c in chunks]
        )
    )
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


async def answer_question(
    question: str,
    config: RagConfig,
    embedder: Embedder,
    store: VectorStore,
    generator: Generator,
    top_k: int,
) -> GenerationResult:
    """Retrieve top_k chunks, build the prompt, and generate an answer."""
    results = await retrieve(question, embedder, store, top_k)
    ensure_cloud_allowed(
        generator.provider,
        [r.chunk.doc_path for r in results],
        allow_private_cloud=config.allow_private_cloud,
    )
    user_prompt = build_user_prompt(question, results)
    return await generator.generate(SYSTEM_PROMPT, user_prompt)
