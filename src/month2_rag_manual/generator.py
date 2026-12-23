"""Chat providers (Ollama, Anthropic) behind one async contract."""

import hashlib
import time
from types import TracebackType
from typing import Protocol, Self

import httpx
from pydantic import BaseModel

from month2_rag_manual.claude.client import ClaudeClient
from month2_rag_manual.claude.exceptions import ClaudeClientError
from month2_rag_manual.claude.models import MessageItem, MessagesRequest
from month2_rag_manual.claude.settings import ClientConfig
from month2_rag_manual.config import RagConfig

OLLAMA_CHAT_PATH = "/api/chat"
MAX_OUTPUT_TOKENS = 1024


class GenerationError(Exception):
    """Raised when a chat request fails or returns bad data."""


class GenerationResult(BaseModel):
    """Answer text plus everything needed to audit and compare the call."""

    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    prompt_sha256: str


def hash_prompt(system: str, user: str) -> str:
    """Return the SHA-256 of the full prompt, for traceability."""
    return hashlib.sha256(f"{system}\n{user}".encode()).hexdigest()


class Generator(Protocol):
    """Contract every chat provider must follow."""

    provider: str

    async def generate(self, system: str, user: str) -> GenerationResult:
        """Return the model's answer to a system + user prompt."""
        ...


class OllamaGenerator:
    """Async chat client for a local Ollama server."""

    provider = "ollama"

    def __init__(
        self,
        config: RagConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Create the HTTP client; the transport is injectable for tests."""
        self._client = httpx.AsyncClient(
            base_url=config.ollama_base_url,
            timeout=httpx.Timeout(config.timeout_seconds),
            transport=transport,
        )
        self._model = config.ollama_chat_model
        self._num_ctx = config.ollama_num_ctx

    async def __aenter__(self) -> Self:
        """Enter the async context and return self."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the HTTP client on exit."""
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient."""
        await self._client.aclose()

    async def generate(self, system: str, user: str) -> GenerationResult:
        """Send one chat request (no streaming) and return the result."""
        payload = {
            "model": self._model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"num_ctx": self._num_ctx, "temperature": 0},
        }
        started = time.perf_counter()
        try:
            response = await self._client.post(OLLAMA_CHAT_PATH, json=payload)
            response.raise_for_status()
            data = response.json()
            text = data["message"]["content"]
        except httpx.HTTPError as exc:
            raise GenerationError(f"Ollama request failed: {exc}") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise GenerationError("Ollama returned an unexpected response.") from exc
        return GenerationResult(
            text=text,
            provider=self.provider,
            model=self._model,
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
            latency_seconds=time.perf_counter() - started,
            prompt_sha256=hash_prompt(system, user),
        )


class AnthropicGenerator:
    """Chat client that reuses the hand-built ClaudeClient."""

    provider = "anthropic"

    def __init__(
        self,
        config: RagConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Build a ClaudeClient from the RAG configuration."""
        settings = ClientConfig(
            api_key=config.require_anthropic_api_key(),
            base_url=config.anthropic_base_url,
            api_version=config.anthropic_api_version,
            default_model=config.anthropic_model,
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_retries,
        )
        self._client = ClaudeClient(settings, transport=transport)
        self._model = config.anthropic_model

    async def __aenter__(self) -> Self:
        """Enter the async context and return self."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the HTTP client on exit."""
        await self._client.aclose()

    async def generate(self, system: str, user: str) -> GenerationResult:
        """Send one Messages API request and return the result."""
        request = MessagesRequest(
            model=self._model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system,
            messages=[MessageItem(role="user", content=user)],
        )
        started = time.perf_counter()
        try:
            response = await self._client.create_message(request)
        except ClaudeClientError as exc:
            raise GenerationError(f"Anthropic request failed: {exc}") from exc
        return GenerationResult(
            text=response.text,
            provider=self.provider,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_seconds=time.perf_counter() - started,
            prompt_sha256=hash_prompt(system, user),
        )


def create_generator(config: RagConfig) -> OllamaGenerator | AnthropicGenerator:
    """Return the chat provider selected by config.chat_provider."""
    if config.chat_provider == "ollama":
        return OllamaGenerator(config)
    if config.chat_provider == "anthropic":
        return AnthropicGenerator(config)
    raise ValueError(f"Unsupported chat provider: {config.chat_provider}")
