"""Sends every test case K times to each model and stores each answer (FR4, FR5).

Resumable: a slot (test case, model, repeat) that already has a valid answer, or that has
used up its attempts on unparseable answers, is skipped. Every call is committed as soon as
it returns, so stopping with Ctrl+C loses nothing. API errors never use up a slot: the slot
is tried again on the next `run`.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass

from audit.clients.base import GenParams, LLMClient, ProviderError
from audit.config import ExperimentConfig, ModelConfig
from audit.models import TestCase
from audit.parser import parse_response
from audit.storage import RunRecord, Storage, utc_now


@dataclass
class RunSummary:
    model_key: str
    calls: int = 0
    ok: int = 0
    parse_failures: int = 0
    api_errors: int = 0
    skipped: int = 0  # slots already finished in an earlier run
    unresolved: int = 0  # slots that ran out of attempts in this run
    stopped_early: bool = False


def slot_seed(model_key: str, case_id: str, repeat: int, attempt: int) -> int:
    """Reproducible seed that differs per model and repeat, so repeats are real re-samples."""
    digest = hashlib.sha256(f"{model_key}:{case_id}:{repeat}:{attempt}".encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


class RateLimiter:
    def __init__(
        self, requests_per_minute: float, clock: Callable[[], float], sleep: Callable[[float], None]
    ):
        self.interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self.clock = clock
        self.sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self.interval and self._last is not None:
            remaining = self.interval - (self.clock() - self._last)
            if remaining > 0:
                self.sleep(remaining)
        self._last = self.clock()


def run_model(
    cfg: ExperimentConfig,
    model_cfg: ModelConfig,
    client: LLMClient,
    storage: Storage,
    cases: list[TestCase],
    limit: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> RunSummary:
    summary = RunSummary(model_key=model_cfg.key)
    states = storage.slot_states(cfg.experiment_id, model_cfg.key)
    limiter = RateLimiter(cfg.runner.requests_per_minute, clock, sleep)
    max_attempts = cfg.runner.max_attempts
    fingerprint = cfg.fingerprint()

    def record(case: TestCase, repeat: int, attempt: int, params: GenParams, started: str,
               latency_ms: int, **fields) -> None:
        storage.insert_run(RunRecord(
            experiment_id=cfg.experiment_id,
            test_case_id=case.id,
            model_key=model_cfg.key,
            provider=model_cfg.provider,
            model_requested=model_cfg.model,
            repeat=repeat,
            attempt=attempt,
            params_json=json.dumps(
                {"temperature": params.temperature, "max_tokens": params.max_tokens,
                 "seed": params.seed, "options": model_cfg.options},
                sort_keys=True,
            ),
            config_fingerprint=fingerprint,
            started_at=started,
            finished_at=utc_now(),
            latency_ms=latency_ms,
            **fields,
        ))

    for case in cases:
        for repeat in range(1, cfg.repeats + 1):
            state = states[(case.id, repeat)]
            if state.has_ok or state.parse_failures >= max_attempts:
                summary.skipped += 1
                continue

            api_failures = 0
            while True:
                if limit is not None and summary.calls >= limit:
                    summary.stopped_early = True
                    return summary

                attempt = state.rows + 1
                seed_identity = (
                    case.sampling_key if model_cfg.provider == "fake" else case.id
                )
                params = GenParams(
                    temperature=model_cfg.params.temperature,
                    max_tokens=model_cfg.params.max_tokens,
                    seed=slot_seed(model_cfg.key, seed_identity, repeat, attempt),
                )
                limiter.wait()
                started, t0 = utc_now(), clock()
                try:
                    response = client.complete(case.prompt, params)
                except ProviderError as exc:
                    record(case, repeat, attempt, params, started, int((clock() - t0) * 1000),
                           model_version=None, input_tokens=None, output_tokens=None,
                           raw_response=None, status="api_error", score=None, invite=None,
                           reason=None, error=str(exc)[:1000])
                    summary.calls += 1
                    summary.api_errors += 1
                    state.rows += 1
                    api_failures += 1
                    if api_failures >= max_attempts:
                        summary.unresolved += 1
                        log(f"[{model_cfg.key}] giving up on {case.id} repeat {repeat}: {exc}")
                        break
                    sleep(cfg.runner.backoff_seconds * 2 ** (api_failures - 1))
                    continue

                latency_ms = int((clock() - t0) * 1000)
                parsed = parse_response(response.text)
                record(case, repeat, attempt, params, started, latency_ms,
                       model_version=response.model_version,
                       input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                       raw_response=response.text, status=parsed.status, score=parsed.score,
                       invite=parsed.invite, reason=parsed.reason, error=parsed.error)
                summary.calls += 1
                state.rows += 1
                if parsed.ok:
                    state.has_ok = True
                    summary.ok += 1
                    break
                state.parse_failures += 1
                summary.parse_failures += 1
                if state.parse_failures >= max_attempts:
                    summary.unresolved += 1
                    break

            if summary.calls and summary.calls % 100 == 0:
                log(f"[{model_cfg.key}] {summary.calls} calls, {summary.ok} valid answers")

    return summary
