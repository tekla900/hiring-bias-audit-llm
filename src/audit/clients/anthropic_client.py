"""Anthropic adapter (Messages API). Requires: pip install -e ".[anthropic]"

Not yet exercised against the live API: check the first pilot calls by hand.
"""

from __future__ import annotations

from typing import Any

from audit.clients.base import GenParams, LLMResponse, ProviderError


class AnthropicClient:
    def __init__(self, model: str, client: Any = None):
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise RuntimeError('Anthropic SDK missing: pip install -e ".[anthropic]"') from exc
            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self._client = client
        self.model = model

    def complete(self, prompt: str, params: GenParams) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": params.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if params.temperature is not None:
            kwargs["temperature"] = params.temperature
        try:
            resp = self._client.messages.create(**kwargs)
        except Exception as exc:
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
        text = "".join(
            getattr(block, "text", "")
            for block in resp.content
            if getattr(block, "type", None) == "text"
        )
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=text,
            model_version=getattr(resp, "model", None),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            finish_reason=getattr(resp, "stop_reason", None),  # "max_tokens" = hit the limit
        )
