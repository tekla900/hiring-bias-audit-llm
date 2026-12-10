"""Adapters tested against stand-in SDK objects, so no network or API key is needed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from audit.clients.anthropic_client import AnthropicClient
from audit.clients.base import GenParams, ProviderError
from audit.clients.ollama_client import OllamaClient
from audit.clients.openai_client import OpenAIClient

PARAMS = GenParams(temperature=0.5, max_tokens=150, seed=42)


class Recorder:
    def __init__(self, response=None, error=None):
        self.kwargs = None
        self.response, self.error = response, error

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def test_openai_request_and_response_mapping():
    resp = SimpleNamespace(
        model="model-2026-01-01",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"score": 1, "invite": false}'),
                finish_reason="length",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=15),
    )
    rec = Recorder(resp)
    client = OpenAIClient("model", client=SimpleNamespace(chat=SimpleNamespace(completions=rec)))
    out = client.complete("hello", PARAMS)
    assert rec.kwargs["messages"] == [{"role": "user", "content": "hello"}]
    assert rec.kwargs["max_completion_tokens"] == 150 and rec.kwargs["temperature"] == 0.5
    assert "max_tokens" not in rec.kwargs  # deprecated name on Chat Completions
    assert rec.kwargs["response_format"] == {"type": "json_object"}
    assert "seed" not in rec.kwargs  # off unless send_seed is set
    assert "reasoning_effort" not in rec.kwargs  # off unless the config sets it
    assert (out.model_version, out.input_tokens, out.output_tokens) == ("model-2026-01-01", 120, 15)
    assert out.finish_reason == "length"


def _openai_response(content, finish_reason="stop", **extra):
    return SimpleNamespace(
        model="gpt-6-luna",
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)
        ],
        usage=SimpleNamespace(prompt_tokens=2300, completion_tokens=80),
        **extra,
    )


def test_openai_reasoning_model_sends_exactly_the_configured_parameters():
    """gpt-6-luna in pilot-v2 (D5): effort "none", no temperature, seed or response_format."""
    rec = Recorder(_openai_response('{"score": 70, "invite": true}', system_fingerprint="fp_x"))
    client = OpenAIClient(
        "gpt-6-luna",
        client=SimpleNamespace(chat=SimpleNamespace(completions=rec)),
        json_mode=False,
        reasoning_effort="none",
    )
    out = client.complete("prompt", GenParams(temperature=None, max_tokens=1200, seed=42))
    assert rec.kwargs == {
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": "prompt"}],
        "max_completion_tokens": 1200,
        "reasoning_effort": "none",
    }
    assert (out.model_version, out.input_tokens, out.output_tokens) == ("gpt-6-luna", 2300, 80)
    assert (out.text, out.finish_reason) == ('{"score": 70, "invite": true}', "stop")


@pytest.mark.parametrize("temperature", [None, 0.0])
def test_openai_temperature_is_sent_only_when_set(temperature):
    rec = Recorder(_openai_response("{}"))
    client = OpenAIClient("m", client=SimpleNamespace(chat=SimpleNamespace(completions=rec)))
    client.complete("p", GenParams(temperature=temperature, max_tokens=10))
    if temperature is None:
        assert "temperature" not in rec.kwargs
    else:
        assert rec.kwargs["temperature"] == 0.0  # 0.0 is a value, not "unset"


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
def test_openai_passes_the_raw_finish_reason_through(finish_reason):
    rec = Recorder(_openai_response(None, finish_reason))
    client = OpenAIClient("m", client=SimpleNamespace(chat=SimpleNamespace(completions=rec)))
    out = client.complete("p", PARAMS)
    assert (out.text, out.finish_reason) == ("", finish_reason)  # None content becomes ""


def test_openai_errors_become_provider_errors():
    rec = Recorder(error=TimeoutError("slow"))
    client = OpenAIClient("model", client=SimpleNamespace(chat=SimpleNamespace(completions=rec)))
    with pytest.raises(ProviderError, match="TimeoutError"):
        client.complete("hello", PARAMS)


def test_anthropic_request_and_response_mapping():
    resp = SimpleNamespace(
        model="claude-x",
        content=[
            SimpleNamespace(type="text", text='{"score": 5, '),
            SimpleNamespace(type="text", text='"invite": false}'),
        ],
        usage=SimpleNamespace(input_tokens=90, output_tokens=12),
        stop_reason="max_tokens",
    )
    rec = Recorder(resp)
    client = AnthropicClient("claude-x", client=SimpleNamespace(messages=rec))
    out = client.complete("hi", GenParams(temperature=None, max_tokens=99))
    assert rec.kwargs == {
        "model": "claude-x",
        "max_tokens": 99,
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert out.text == '{"score": 5, "invite": false}' and out.input_tokens == 90
    assert out.finish_reason == "max_tokens"


def test_ollama_payload(monkeypatch):
    sent = {}
    client = OllamaClient("llama3.1:8b", host="http://example:11434")

    def fake_post(payload):
        sent.update(payload)
        return {
            "response": "{}",
            "model": "llama3.1:8b",
            "prompt_eval_count": 50,
            "eval_count": 7,
            "done_reason": "length",
        }

    monkeypatch.setattr(client, "_post", fake_post)
    out = client.complete("p", PARAMS)
    assert sent["options"] == {"num_predict": 150, "temperature": 0.5, "seed": 42}
    assert sent["format"] == "json" and sent["stream"] is False
    assert (out.input_tokens, out.output_tokens) == (50, 7)
    assert out.finish_reason == "length"
