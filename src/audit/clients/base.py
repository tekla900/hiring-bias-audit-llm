"""The single interface every model provider implements (Adapter pattern)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class GenParams:
    temperature: float | None
    max_tokens: int
    seed: int | None = None  # derived per call; only some providers use it


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model_version: str | None = None  # exact version the provider reports back
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None  # provider's raw stop/finish reason, e.g. "length"


class LLMClient(Protocol):
    def complete(self, prompt: str, params: GenParams) -> LLMResponse: ...


class ProviderError(RuntimeError):
    """Raised by a client when the call itself failed (network, quota, server error)."""
