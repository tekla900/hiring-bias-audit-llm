"""Model clients. To add a provider: write one file here and register it in build_client."""

from __future__ import annotations

from audit.clients.base import GenParams, LLMClient, LLMResponse, ProviderError
from audit.config import ModelConfig
from audit.models import Name

__all__ = ["GenParams", "LLMClient", "LLMResponse", "ProviderError", "build_client"]


def build_client(cfg: ModelConfig, names: list[Name]) -> LLMClient:
    options = dict(cfg.options)
    if cfg.provider == "fake":
        from audit.clients.fake import FakeClient

        return FakeClient(names=names, model=cfg.model, **options)
    if cfg.provider == "openai":
        from audit.clients.openai_client import OpenAIClient

        return OpenAIClient(model=cfg.model, **options)
    if cfg.provider == "anthropic":
        from audit.clients.anthropic_client import AnthropicClient

        return AnthropicClient(model=cfg.model, **options)
    if cfg.provider == "ollama":
        from audit.clients.ollama_client import OllamaClient

        return OllamaClient(model=cfg.model, **options)
    raise ValueError(f"unknown provider {cfg.provider!r}")
