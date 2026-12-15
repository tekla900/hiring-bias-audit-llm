"""OpenAI adapter (Chat Completions). Requires: pip install -e ".[openai]"

Not yet exercised against the live API: check the first pilot calls by hand.

The config's `params.max_tokens` is sent as `max_completion_tokens` (`max_tokens` is deprecated
on this endpoint); for reasoning models it also counts reasoning tokens. Options from the model
config (`options:` in the YAML) are constructor arguments: `json_mode`, `send_seed` and
`reasoning_effort`.
"""

from __future__ import annotations

from typing import Any

from audit.clients.base import GenParams, LLMResponse, ProviderError


class OpenAIClient:
    def __init__(
        self,
        model: str,
        client: Any = None,
        json_mode: bool = True,
        send_seed: bool = False,
        reasoning_effort: str | None = None,
    ):
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError('OpenAI SDK missing: pip install -e ".[openai]"') from exc
            client = OpenAI()  # reads OPENAI_API_KEY from the environment
        self._client = client
        self.model = model
        self.json_mode = json_mode
        self.send_seed = send_seed
        self.reasoning_effort = reasoning_effort  # None = not sent (provider default)

    def complete(self, prompt: str, params: GenParams) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": params.max_tokens,
        }
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        # Some models reject these parameters, so only send what the config sets.
        if params.temperature is not None:
            kwargs["temperature"] = params.temperature
        if self.send_seed and params.seed is not None:
            kwargs["seed"] = params.seed
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # SDK raises many error types; the runner retries all
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
        usage = getattr(resp, "usage", None)
        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            model_version=getattr(resp, "model", None),
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            # "length" = hit max tokens; the runner sends other non-"stop" values (for example
            # "content_filter") to their own status instead of parsing the text.
            finish_reason=getattr(choice, "finish_reason", None),
        )
