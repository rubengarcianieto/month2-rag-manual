"""Configuration loader for the manual RAG pipeline and provider benchmarks."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

from dotenv import load_dotenv

EmbeddingProvider = Literal["ollama", "sentence_transformers"]
ChatProvider = Literal["ollama", "anthropic"]

VALID_EMBEDDING_PROVIDERS: tuple[EmbeddingProvider, ...] = get_args(EmbeddingProvider)
VALID_CHAT_PROVIDERS: tuple[ChatProvider, ...] = get_args(ChatProvider)

# Storage & chunking defaults
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_INDEX_DIR = Path("data/index")
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 5

# Ollama defaults (local embeddings and generation)
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_EMBED_MODEL = "nomic-embed-text"
DEFAULT_OLLAMA_CHAT_MODEL = "llama3.1:8b"
DEFAULT_OLLAMA_NUM_CTX = 4096

# Sentence Transformers defaults (local embeddings comparison)
DEFAULT_ST_MODEL = "BAAI/bge-small-en-v1.5"

# Anthropic defaults (cloud generation comparison)
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_ANTHROPIC_API_VERSION = "2026-10-21"
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5"

# HTTP defaults
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 3


def _read_env(name: str, default: str = "") -> str:
    """Return an environment variable stripped of whitespace, or the default."""
    return os.getenv(name, default).strip()


def _read_int_env(name: str, default: int) -> int:
    """Parse an integer environment variable or raise ValueError naming the variable."""
    raw_value = _read_env(name, str(default))
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}={raw_value!r}.") from exc


def _read_float_env(name: str, default: float) -> float:
    """Parse a float environment variable or raise ValueError naming the variable."""
    raw_value = _read_env(name, str(default))
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}={raw_value!r}.") from exc

def _read_bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment variable."""
    raw_value = _read_env(name, str(default)).strip().lower()
    return raw_value in {"1", "true", "yes", "on"}

def _parse_source_paths(raw_value: str) -> tuple[Path, ...]:
    """Parse comma- or path-separator-delimited local paths into a tuple."""
    if not raw_value:
        return ()
    normalized = raw_value.replace(os.pathsep, ",")
    paths: list[Path] = []
    for item in normalized.split(","):
        cleaned = item.strip()
        if cleaned:
            paths.append(Path(cleaned).expanduser())
    return tuple(paths)


@dataclass(frozen=True, repr=False)
class RagConfig:
    """Immutable configuration settings for RAG ingestion, retrieval, and benchmarks."""

    # Paths & corpus sources
    raw_dir: Path = DEFAULT_RAW_DIR
    index_dir: Path = DEFAULT_INDEX_DIR
    extra_source_paths: tuple[Path, ...] = ()

    # Chunking & retrieval parameters
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    top_k: int = DEFAULT_TOP_K

    # Active provider selection
    embedding_provider: EmbeddingProvider = "ollama"
    chat_provider: ChatProvider = "ollama"

    # Ollama settings
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL
    ollama_chat_model: str = DEFAULT_OLLAMA_CHAT_MODEL
    ollama_num_ctx: int = DEFAULT_OLLAMA_NUM_CTX

    # Sentence Transformers settings
    sentence_transformers_model: str = DEFAULT_ST_MODEL
    st_query_instruction: bool = False

    # Anthropic settings
    anthropic_api_key: str = field(default="", repr=False)
    anthropic_base_url: str = DEFAULT_ANTHROPIC_BASE_URL
    anthropic_api_version: str = DEFAULT_ANTHROPIC_API_VERSION
    anthropic_model: str = DEFAULT_ANTHROPIC_MODEL
    allow_private_cloud: bool = False

    # Client reliability settings
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES  # Extra attempts after the first.

    def __repr__(self) -> str:
        """Render a safe representation without exposing API keys."""
        return (
            f"RagConfig(embedding_provider={self.embedding_provider!r}, "
            f"chat_provider={self.chat_provider!r}, "
            f"ollama_embed_model={self.ollama_embed_model!r}, "
            f"sentence_transformers_model={self.sentence_transformers_model!r}, "
            f"ollama_chat_model={self.ollama_chat_model!r}, "
            f"ollama_num_ctx={self.ollama_num_ctx!r}, "
            f"anthropic_model={self.anthropic_model!r}, "
            f"chunk_size={self.chunk_size!r}, "
            f"chunk_overlap={self.chunk_overlap!r}, "
            f"top_k={self.top_k!r}, "
            f"timeout_seconds={self.timeout_seconds!r}, "
            f"max_retries={self.max_retries!r})"
        )

    def require_anthropic_api_key(self) -> str:
        """Return ANTHROPIC_API_KEY or raise ValueError when Anthropic is selected."""
        if not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is missing from environment.")
        return self.anthropic_api_key

    def active_embed_model(self) -> str:
        """Return the active embedding model name for index namespacing."""
        if self.embedding_provider == "sentence_transformers":
            return self.sentence_transformers_model
        return self.ollama_embed_model

    def index_subdir(self) -> Path:
        """Return a provider/model index directory to avoid dimension mix-ups."""
        safe_model = self.active_embed_model().replace(":", "_").replace("/", "_")
        return self.index_dir / f"{self.embedding_provider}_{safe_model}"

    @classmethod
    def from_env(cls, load_dotenv_file: bool = True) -> "RagConfig":
        """Load configuration from environment variables and optional .env file."""
        if load_dotenv_file:
            load_dotenv()

        embed_provider_raw = _read_env("RAG_EMBED_PROVIDER", "ollama").lower()
        if embed_provider_raw not in VALID_EMBEDDING_PROVIDERS:
            raise ValueError(
                f"Invalid RAG_EMBED_PROVIDER={embed_provider_raw!r}. "
                f"Expected one of {VALID_EMBEDDING_PROVIDERS}."
            )

        chat_provider_raw = _read_env("RAG_CHAT_PROVIDER", "ollama").lower()
        if chat_provider_raw not in VALID_CHAT_PROVIDERS:
            raise ValueError(
                f"Invalid RAG_CHAT_PROVIDER={chat_provider_raw!r}. "
                f"Expected one of {VALID_CHAT_PROVIDERS}."
            )

        raw_dir = Path(_read_env("RAG_RAW_DIR", str(DEFAULT_RAW_DIR)))
        index_dir = Path(_read_env("RAG_INDEX_DIR", str(DEFAULT_INDEX_DIR)))
        extra_paths = _parse_source_paths(_read_env("RAG_SOURCE_PATHS", ""))

        chunk_size = _read_int_env("RAG_CHUNK_SIZE", DEFAULT_CHUNK_SIZE)
        chunk_overlap = _read_int_env("RAG_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP)
        top_k = _read_int_env("RAG_TOP_K", DEFAULT_TOP_K)
        ollama_num_ctx = _read_int_env("OLLAMA_NUM_CTX", DEFAULT_OLLAMA_NUM_CTX)
        timeout = _read_float_env("RAG_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
        retries = _read_int_env("RAG_MAX_RETRIES", DEFAULT_MAX_RETRIES)

        if chunk_size <= 0:
            raise ValueError("RAG_CHUNK_SIZE must be greater than 0.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be >= 0 and < RAG_CHUNK_SIZE.")
        if top_k <= 0:
            raise ValueError("RAG_TOP_K must be greater than 0.")
        if ollama_num_ctx <= 0:
            raise ValueError("OLLAMA_NUM_CTX must be greater than 0.")
        if timeout <= 0:
            raise ValueError("RAG_TIMEOUT_SECONDS must be greater than 0.")
        if retries < 0:
            raise ValueError("RAG_MAX_RETRIES must be >= 0.")

        allow_private_cloud = _read_env(
            "RAG_ALLOW_PRIVATE_CLOUD", ""
        ).strip().lower() in {"1", "true", "yes", "on"}

        return cls(
            raw_dir=raw_dir,
            index_dir=index_dir,
            extra_source_paths=extra_paths,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
            embedding_provider=embed_provider_raw,
            chat_provider=chat_provider_raw,
            ollama_base_url=_read_env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
            ollama_embed_model=_read_env(
                "OLLAMA_EMBED_MODEL", DEFAULT_OLLAMA_EMBED_MODEL
            ),
            ollama_chat_model=_read_env("OLLAMA_CHAT_MODEL", DEFAULT_OLLAMA_CHAT_MODEL),
            ollama_num_ctx=ollama_num_ctx,
            sentence_transformers_model=_read_env("RAG_ST_MODEL", DEFAULT_ST_MODEL),
            st_query_instruction=_read_bool_env("RAG_ST_QUERY_INSTRUCTION", False),
            anthropic_api_key=_read_env("ANTHROPIC_API_KEY", ""),
            anthropic_base_url=_read_env(
                "ANTHROPIC_BASE_URL", DEFAULT_ANTHROPIC_BASE_URL
            ),
            anthropic_api_version=_read_env(
                "ANTHROPIC_API_VERSION", DEFAULT_ANTHROPIC_API_VERSION
            ),
            anthropic_model=_read_env("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL),
            allow_private_cloud=allow_private_cloud,
            timeout_seconds=timeout,
            max_retries=retries,
        )
