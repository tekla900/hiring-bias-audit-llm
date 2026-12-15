"""Ollama adapter for free local models (https://ollama.com). No extra package needed.

Not yet exercised against a live Ollama server: check the first pilot calls by hand.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from audit.clients.base import GenParams, LLMResponse, ProviderError


class OllamaClient:
    def __init__(
        self, model: str, host: str | None = None, json_mode: bool = True, timeout: float = 300
    ):
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.json_mode = json_mode
        self.timeout = timeout

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def complete(self, prompt: str, params: GenParams) -> LLMResponse:
        options: dict[str, Any] = {"num_predict": params.max_tokens}
        if params.temperature is not None:
            options["temperature"] = params.temperature
        if params.seed is not None:
            options["seed"] = params.seed
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        if self.json_mode:
            payload["format"] = "json"
        try:
            data = self._post(payload)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
        return LLMResponse(
            text=data.get("response", ""),
            model_version=data.get("model"),
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            finish_reason=data.get("done_reason"),  # "length" = hit num_predict
        )
