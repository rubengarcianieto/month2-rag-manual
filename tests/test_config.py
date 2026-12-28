"""Tests for RagConfig defaults, validation, env loading, and redaction."""

from pathlib import Path

import pytest

from month2_rag_manual.config import (
    DEFAULT_ANTHROPIC_API_VERSION,
    DEFAULT_ANTHROPIC_MODEL,
    RagConfig,
)


def test_default_config_and_anthropic_defaults() -> None:
    """Default RagConfig values match expected chunking and Anthropic settings."""
    config = RagConfig()

    assert config.chunk_size > 0
    assert 0 <= config.chunk_overlap < config.chunk_size
    assert config.top_k > 0
    assert config.timeout_seconds > 0
    assert config.max_retries >= 0
    assert config.anthropic_model == DEFAULT_ANTHROPIC_MODEL
    assert config.anthropic_api_version == DEFAULT_ANTHROPIC_API_VERSION
    assert config.allow_private_cloud is False


def test_from_env_parses_overrides_and_source_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """from_env loads provider, numeric, and multi-path overrides."""
    extra_a = tmp_path / "notes_a"
    extra_b = tmp_path / "notes_b"

    monkeypatch.setenv("RAG_EMBED_PROVIDER", "sentence_transformers")
    monkeypatch.setenv("RAG_CHAT_PROVIDER", "anthropic")
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("RAG_SOURCE_PATHS", f"{extra_a},{extra_b}")
    monkeypatch.setenv("RAG_CHUNK_SIZE", "800")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "100")
    monkeypatch.setenv("RAG_TOP_K", "3")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-secret")

    config = RagConfig.from_env(load_dotenv_file=False)

    assert config.embedding_provider == "sentence_transformers"
    assert config.chat_provider == "anthropic"
    assert config.extra_source_paths == (extra_a, extra_b)
    assert config.chunk_size == 800
    assert config.chunk_overlap == 100
    assert config.top_k == 3
    assert config.require_anthropic_api_key() == "sk-ant-test-secret"
    assert config.index_subdir().parent == tmp_path / "idx"


def test_from_env_rejects_invalid_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid RAG_EMBED_PROVIDER fails fast with ValueError."""
    monkeypatch.setenv("RAG_EMBED_PROVIDER", "unknown_provider")

    with pytest.raises(ValueError, match="RAG_EMBED_PROVIDER"):
        RagConfig.from_env(load_dotenv_file=False)


def test_from_env_rejects_invalid_chunk_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """chunk_overlap >= chunk_size is rejected."""
    monkeypatch.setenv("RAG_CHUNK_SIZE", "200")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "200")

    with pytest.raises(ValueError, match="RAG_CHUNK_OVERLAP"):
        RagConfig.from_env(load_dotenv_file=False)


def test_from_env_rejects_non_integer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed integer env vars fail with a descriptive ValueError."""
    monkeypatch.setenv("RAG_TOP_K", "not-an-int")

    with pytest.raises(ValueError, match="RAG_TOP_K"):
        RagConfig.from_env(load_dotenv_file=False)


def test_require_anthropic_api_key_raises_when_missing() -> None:
    """require_anthropic_api_key raises ValueError when key is empty."""
    config = RagConfig(anthropic_api_key="")

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        config.require_anthropic_api_key()


def test_repr_redacts_api_key() -> None:
    """__repr__ never exposes anthropic_api_key."""
    secret = "sk-ant-super-secret-value"
    config = RagConfig(anthropic_api_key=secret)

    assert secret not in repr(config)


def test_allow_private_cloud_defaults_to_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RAG_ALLOW_PRIVATE_CLOUD defaults to False when unset."""
    monkeypatch.delenv("RAG_ALLOW_PRIVATE_CLOUD", raising=False)
    monkeypatch.chdir(tmp_path)

    config = RagConfig.from_env(load_dotenv_file=False)
    assert config.allow_private_cloud is False


@pytest.mark.parametrize("raw_value", ["", "false", "0", "no", "off", "random"])
def test_allow_private_cloud_rejects_non_truthy_values(
    monkeypatch: pytest.MonkeyPatch, raw_value: str
) -> None:
    """Non-truthy or malformed values stay False (fail-closed)."""
    monkeypatch.setenv("RAG_ALLOW_PRIVATE_CLOUD", raw_value)

    config = RagConfig.from_env(load_dotenv_file=False)
    assert config.allow_private_cloud is False


@pytest.mark.parametrize("raw_value", ["1", "true", "TRUE", "yes", "on"])
def test_allow_private_cloud_accepts_truthy_values(
    monkeypatch: pytest.MonkeyPatch, raw_value: str
) -> None:
    """Explicit truthy values enable allow_private_cloud."""
    monkeypatch.setenv("RAG_ALLOW_PRIVATE_CLOUD", raw_value)

    config = RagConfig.from_env(load_dotenv_file=False)
    assert config.allow_private_cloud is True


def test_dotenv_does_not_override_existing_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing env vars win over .env (override=False behavior)."""
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_ALLOW_PRIVATE_CLOUD=true\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_ALLOW_PRIVATE_CLOUD", "false")

    config = RagConfig.from_env(load_dotenv_file=True)
    assert config.allow_private_cloud is False
