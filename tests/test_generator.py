"""Unit tests for OllamaGenerator, AnthropicGenerator, and create_generator."""

import json

import httpx
import pytest

from month2_rag_manual.claude.client import ClaudeClient
from month2_rag_manual.claude.exceptions import ClaudeAPIError
from month2_rag_manual.claude.models import MessagesResponse, UsageInfo
from month2_rag_manual.config import RagConfig
from month2_rag_manual.generator import (
    AnthropicGenerator,
    GenerationError,
    GenerationResult,
    OllamaGenerator,
    create_generator,
    hash_prompt,
)


def make_ollama_config(**overrides: object) -> RagConfig:
    """Create a deterministic RagConfig for Ollama generator tests."""
    defaults: dict[str, object] = {
        "chat_provider": "ollama",
        "ollama_base_url": "http://localhost:11434",
        "ollama_chat_model": "llama3.1:8b",
        "ollama_num_ctx": 4096,
        "timeout_seconds": 10.0,
    }
    defaults.update(overrides)
    return RagConfig(**defaults)  # type: ignore[arg-type]


def make_anthropic_config(**overrides: object) -> RagConfig:
    """Create a deterministic RagConfig for Anthropic generator tests."""
    defaults: dict[str, object] = {
        "chat_provider": "anthropic",
        "anthropic_api_key": "test-key",
        "anthropic_base_url": "https://api.anthropic.com",
        "anthropic_api_version": "2023-06-01",
        "anthropic_model": "claude-haiku-4-5",
        "timeout_seconds": 10.0,
        "max_retries": 2,
    }
    defaults.update(overrides)
    return RagConfig(**defaults)  # type: ignore[arg-type]


async def test_ollama_generator_returns_audited_result() -> None:
    """OllamaGenerator sends stream=false, temperature=0, and maps token counts."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            status_code=200,
            json={
                "message": {"role": "assistant", "content": "Respuesta local"},
                "prompt_eval_count": 42,
                "eval_count": 11,
            },
        )

    config = make_ollama_config()
    transport = httpx.MockTransport(handler)
    async with OllamaGenerator(config, transport=transport) as generator:
        result = await generator.generate("sys", "user")

    assert isinstance(result, GenerationResult)
    assert result.text == "Respuesta local"
    assert result.provider == "ollama"
    assert result.model == "llama3.1:8b"
    assert result.input_tokens == 42
    assert result.output_tokens == 11
    assert result.latency_seconds >= 0.0
    assert result.prompt_sha256 == hash_prompt("sys", "user")

    assert captured["path"] == "/api/chat"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["stream"] is False
    assert body["options"] == {"num_ctx": 4096, "temperature": 0}


@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (500, {"error": "internal"}),
        (200, {"message": {"role": "assistant"}}),
        (200, {"unexpected": True}),
    ],
)
async def test_ollama_generator_wraps_errors_in_generation_error(
    status_code: int,
    payload: dict[str, object],
) -> None:
    """HTTP or malformed JSON/payload errors become GenerationError."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=status_code, json=payload)

    transport = httpx.MockTransport(handler)
    async with OllamaGenerator(make_ollama_config(), transport=transport) as generator:
        with pytest.raises(GenerationError):
            await generator.generate("sys", "user")


async def test_anthropic_generator_returns_audited_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AnthropicGenerator maps ClaudeClient responses into GenerationResult."""
    fake_response = MessagesResponse(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-haiku-4-5",
        content=[{"type": "text", "text": "Respuesta nube"}],
        stop_reason="end_turn",
        usage=UsageInfo(input_tokens=15, output_tokens=7),
    )

    async def fake_create_message(
        self: ClaudeClient,
        request: object,
    ) -> MessagesResponse:
        return fake_response

    monkeypatch.setattr(ClaudeClient, "create_message", fake_create_message)

    async with AnthropicGenerator(make_anthropic_config()) as generator:
        result = await generator.generate("sys", "user")

    assert result.text == "Respuesta nube"
    assert result.provider == "anthropic"
    assert result.model == "claude-haiku-4-5"
    assert result.input_tokens == 15
    assert result.output_tokens == 7
    assert result.prompt_sha256 == hash_prompt("sys", "user")


async def test_anthropic_generator_wraps_claude_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ClaudeClientError is converted to GenerationError."""

    async def failing_create_message(
        self: ClaudeClient, request: object
    ) -> MessagesResponse:
        raise ClaudeAPIError("boom", status_code=502)

    monkeypatch.setattr(ClaudeClient, "create_message", failing_create_message)

    async with AnthropicGenerator(make_anthropic_config()) as generator:
        with pytest.raises(GenerationError, match="Anthropic request failed"):
            await generator.generate("sys", "user")


def test_create_generator_selects_provider_and_rejects_unknown() -> None:
    """create_generator returns the right class or raises ValueError."""
    ollama_gen = create_generator(make_ollama_config())
    anthropic_gen = create_generator(make_anthropic_config())

    assert isinstance(ollama_gen, OllamaGenerator)
    assert isinstance(anthropic_gen, AnthropicGenerator)

    invalid = make_ollama_config(chat_provider="unknown")
    with pytest.raises(ValueError, match="Unsupported chat provider"):
        create_generator(invalid)
