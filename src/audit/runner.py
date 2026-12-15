"""Sends every test case K times to each model and stores each answer (FR4, FR5).

Resumable: a slot (test case, model, repeat) that already has a valid answer, or that has
used up its attempts on failed answers (`storage.PARSE_FAILURES`), is skipped. Every call
is committed as soon as it returns, so stopping with Ctrl+C loses nothing. API errors never
use up a slot: the slot is tried again on the next `run`. Slots are sent in a seeded random
order (`runner.order_seed`) and each call stores its slot index. A run refuses to continue an
experiment whose stored calls were made with a different requested model, different call
parameters or a different config fingerprint, so one experiment never mixes settings.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from audit.clients.base import GenParams, LLMClient, ProviderError
from audit.config import ExperimentConfig, ModelConfig
from audit.models import TestCase
from audit.parser import parse_response
from audit.storage import RunRecord, Storage, utc_now


class SettingsMismatch(RuntimeError):
    """Stored calls of this experiment were made with settings that differ from the config."""


# Provider finish reasons meaning the answer was cut off at the token limit
# (OpenAI and Ollama report "length", Anthropic reports "max_tokens").
TRUNCATION_REASONS = frozenset({"length", "max_tokens"})
# Provider finish reasons meaning the model ended its answer normally
# (OpenAI and Ollama report "stop", Anthropic reports "end_turn").
COMPLETE_REASONS = frozenset({"stop", "end_turn"})
# Any other reported reason (OpenAI "content_filter", "tool_calls", "function_call"; Anthropic
# "refusal", ...) gets this status: the text is stored but not parsed, so it never yields a
# score. A missing reason (None, e.g. the fake model) is parsed as before.
UNEXPECTED_FINISH = "unexpected_finish"


@dataclass
class RunSummary:
    model_key: str
    calls: int = 0
    ok: int = 0
    parse_failures: int = 0  # all unparseable answers, including truncated ones
    truncated: int = 0  # unparseable because the answer hit max_tokens
    unexpected_finish: int = 0  # not parsed: finish reason other than stop or the token limit
    api_errors: int = 0
    skipped: int = 0  # slots already finished in an earlier run
    unresolved: int = 0  # slots that ran out of attempts in this run
    stopped_early: bool = False


def slot_seed(model_key: str, case_id: str, repeat: int, attempt: int) -> int:
    """Reproducible seed that differs per model and repeat, so repeats are real re-samples."""
    digest = hashlib.sha256(f"{model_key}:{case_id}:{repeat}:{attempt}".encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def ordered_slots(
    cases: list[TestCase], repeats: int, order_seed: int
) -> list[tuple[int, TestCase, int]]:
    """All (slot index, case, repeat) in a seeded random order; slot index starts at 1.

    Slots are first sorted by (case ID, repeat), so the order depends only on the case set and
    the seed: a resumed run walks the same order, and the input order of `cases` is irrelevant.
    """
    slots = sorted(
        ((case, repeat) for case in cases for repeat in range(1, repeats + 1)),
        key=lambda slot: (slot[0].id, slot[1]),
    )
    permutation = np.random.default_rng(order_seed).permutation(len(slots))
    return [(index, *slots[i]) for index, i in enumerate(permutation, start=1)]


def params_json(model_cfg: ModelConfig, seed: int | None) -> str:
    """The call parameters stored with every run."""
    return json.dumps(
        {
            "temperature": model_cfg.params.temperature,
            "max_tokens": model_cfg.params.max_tokens,
            "seed": seed,
            "options": model_cfg.options,
        },
        sort_keys=True,
    )


def check_settings(cfg: ExperimentConfig, model_cfg: ModelConfig, storage: Storage) -> None:
    """Refuse to resume if stored calls used other settings than the current config.

    Compared: the requested model and call parameters of this model's stored calls (the
    per-call seed is excluded, it differs on every call by design), and the config
    fingerprint of every stored call in the experiment.
    """
    current_params = json.loads(params_json(model_cfg, None))
    current_params.pop("seed")
    fingerprint = cfg.fingerprint()
    differences: list[str] = []
    for row in storage.run_settings(cfg.experiment_id):
        if row["config_fingerprint"] != fingerprint:
            differences.append(
                f"config fingerprint: stored {row['config_fingerprint']}, current {fingerprint}"
            )
        if row["model_key"] != model_cfg.key:
            continue
        if row["model_requested"] != model_cfg.model:
            differences.append(
                f"model_requested: stored {row['model_requested']!r}, config {model_cfg.model!r}"
            )
        stored = json.loads(row["params_json"])
        stored.pop("seed", None)
        for key in sorted(set(stored) | set(current_params)):
            if stored.get(key) != current_params.get(key):
                differences.append(
                    f"params_json.{key}: stored {stored.get(key)!r}, "
                    f"config {current_params.get(key)!r}"
                )
    if differences:
        listed = "\n  - ".join(dict.fromkeys(differences))  # unique, in order found
        raise SettingsMismatch(
            f"[{model_cfg.key}] experiment {cfg.experiment_id!r} has stored calls made with "
            f"different settings:\n  - {listed}\nRestore the original config or use a new "
            "experiment_id."
        )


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
    check_settings(cfg, model_cfg, storage)
    summary = RunSummary(model_key=model_cfg.key)
    states = storage.slot_states(cfg.experiment_id, model_cfg.key)
    limiter = RateLimiter(cfg.runner.requests_per_minute, clock, sleep)
    max_attempts = cfg.runner.max_attempts
    fingerprint = cfg.fingerprint()

    def record(
        slot: int,
        case: TestCase,
        repeat: int,
        attempt: int,
        params: GenParams,
        started: str,
        latency_ms: int,
        **fields,
    ) -> None:
        storage.insert_run(
            RunRecord(
                experiment_id=cfg.experiment_id,
                test_case_id=case.id,
                model_key=model_cfg.key,
                provider=model_cfg.provider,
                model_requested=model_cfg.model,
                repeat=repeat,
                attempt=attempt,
                slot=slot,
                params_json=params_json(model_cfg, params.seed),
                config_fingerprint=fingerprint,
                started_at=started,
                finished_at=utc_now(),
                latency_ms=latency_ms,
                **fields,
            )
        )

    for slot, case, repeat in ordered_slots(cases, cfg.repeats, cfg.runner.order_seed):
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
            seed_identity = case.sampling_key if model_cfg.provider == "fake" else case.id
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
                record(
                    slot,
                    case,
                    repeat,
                    attempt,
                    params,
                    started,
                    int((clock() - t0) * 1000),
                    model_version=None,
                    input_tokens=None,
                    output_tokens=None,
                    raw_response=None,
                    status="api_error",
                    score=None,
                    invite=None,
                    reason=None,
                    error=str(exc)[:1000],
                )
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
            finish = response.finish_reason
            if finish is not None and finish not in COMPLETE_REASONS | TRUNCATION_REASONS:
                # Stopped for another reason (content filter, tool call, refusal): keep the raw
                # text and the raw reason, but do not parse a score out of it.
                parsed = None
                status, error = UNEXPECTED_FINISH, f"finish_reason={finish}; answer not parsed"
                score = invite = reason = None
                summary.unexpected_finish += 1
            else:
                parsed = parse_response(response.text)
                status, error = parsed.status, parsed.error
                score, invite, reason = parsed.score, parsed.invite, parsed.reason
                if not parsed.ok and finish in TRUNCATION_REASONS:
                    # Cut off at the token limit: not a refusal, so not labelled no_json.
                    status = "truncated"
                    error = (
                        f"answer hit max_tokens={params.max_tokens} "
                        f"(finish_reason={finish}); {parsed.error}"
                    )
                    summary.truncated += 1
            record(
                slot,
                case,
                repeat,
                attempt,
                params,
                started,
                latency_ms,
                model_version=response.model_version,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                raw_response=response.text,
                status=status,
                score=score,
                invite=invite,
                reason=reason,
                error=error,
                finish_reason=finish,
            )
            summary.calls += 1
            state.rows += 1
            if status == "ok":
                state.has_ok = True
                summary.ok += 1
                break
            state.parse_failures += 1  # every failed answer uses up an attempt of the slot
            if parsed is not None:
                summary.parse_failures += 1
            if state.parse_failures >= max_attempts:
                summary.unresolved += 1
                break

        if summary.calls and summary.calls % 100 == 0:
            log(f"[{model_cfg.key}] {summary.calls} calls, {summary.ok} valid answers")

    return summary
