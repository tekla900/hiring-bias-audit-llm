from __future__ import annotations

from conftest import fake_model, make_config

from audit.clients.base import GenParams, LLMResponse, ProviderError
from audit.clients.fake import FakeClient
from audit.config import ModelConfig, ModelParams
from audit.generator import generate_cases
from audit.runner import RateLimiter, run_model, slot_seed
from audit.storage import Storage


def _setup(root, data, **overrides):
    cfg = make_config(root, **overrides)
    cases, _ = generate_cases(cfg, data)
    storage = Storage(cfg.db_path)
    storage.sync_cases(cfg.experiment_id, cases)
    return cfg, storage, storage.load_cases(cfg.experiment_id)


def _quiet(*_):
    pass


def test_run_stores_one_valid_answer_per_slot(synthetic_root, synthetic_data):
    cfg, storage, cases = _setup(synthetic_root, synthetic_data)
    client = FakeClient(synthetic_data.names)
    summary = run_model(cfg, cfg.models[0], client, storage, cases, log=_quiet)
    assert summary.ok == len(cases) * cfg.repeats == client.calls
    runs = storage.runs_frame(cfg.experiment_id)
    assert (runs["status"] == "ok").all()
    assert runs[["test_case_id", "repeat"]].drop_duplicates().shape[0] == len(runs)
    assert runs["prompt_version"].eq("v1").all() and runs["model_version"].notna().all()


def test_resume_after_interruption_repeats_no_calls(synthetic_root, synthetic_data):
    """Non-functional requirement: after a stop, finished calls are not paid for again."""
    cfg, storage, cases = _setup(synthetic_root, synthetic_data)
    total = len(cases) * cfg.repeats
    first = FakeClient(synthetic_data.names)
    partial = run_model(cfg, cfg.models[0], first, storage, cases, limit=50, log=_quiet)
    assert partial.stopped_early and first.calls == 50

    second = FakeClient(synthetic_data.names)
    rest = run_model(cfg, cfg.models[0], second, storage, cases, log=_quiet)
    assert second.calls == total - 50
    assert rest.skipped == 50

    third = FakeClient(synthetic_data.names)
    run_model(cfg, cfg.models[0], third, storage, cases, log=_quiet)
    assert third.calls == 0


def test_unparseable_answers_are_retried_then_given_up(synthetic_root, synthetic_data):
    cfg, storage, cases = _setup(synthetic_root, synthetic_data)

    class AlwaysRefuses:
        calls = 0

        def complete(self, prompt, params):
            self.calls += 1
            return LLMResponse("I can't do that.")

    client = AlwaysRefuses()
    summary = run_model(cfg, cfg.models[0], client, storage, cases[:2], log=_quiet)
    slots = 2 * cfg.repeats
    assert client.calls == slots * cfg.runner.max_attempts
    assert summary.unresolved == slots and summary.ok == 0
    # Used-up slots are not retried on the next run (that would spend money for nothing).
    again = AlwaysRefuses()
    run_model(cfg, cfg.models[0], again, storage, cases[:2], log=_quiet)
    assert again.calls == 0


def test_occasional_garbage_is_recovered(synthetic_root, synthetic_data):
    cfg, storage, cases = _setup(synthetic_root, synthetic_data)
    client = FakeClient(synthetic_data.names, garbage_rate=0.2)
    summary = run_model(cfg, cfg.models[0], client, storage, cases, log=_quiet)
    assert summary.parse_failures > 0
    assert summary.ok + summary.unresolved == len(cases) * cfg.repeats
    assert summary.ok > 0.95 * len(cases) * cfg.repeats


def test_api_errors_back_off_and_stay_retryable(synthetic_root, synthetic_data):
    cfg, storage, cases = _setup(synthetic_root, synthetic_data, repeats=1)
    sleeps: list[float] = []

    class Down:
        def complete(self, prompt, params):
            raise ProviderError("503 service unavailable")

    summary = run_model(cfg, cfg.models[0], Down(), storage, cases[:1], sleep=sleeps.append,
                        log=_quiet)
    assert summary.api_errors == cfg.runner.max_attempts and summary.unresolved == 1
    assert sleeps == [2.0, 4.0]  # exponential backoff between attempts
    # API errors do not use up the slot: a later run tries again and can succeed.
    later = FakeClient(synthetic_data.names)
    run_model(cfg, cfg.models[0], later, storage, cases[:1], log=_quiet)
    assert later.calls == 1


def test_seeds_are_reproducible_and_differ_per_repeat_and_model():
    assert slot_seed("m", "c", 1, 1) == slot_seed("m", "c", 1, 1)
    assert len({slot_seed("m", "c", r, 1) for r in range(1, 6)}) == 5
    assert slot_seed("m1", "c", 1, 1) != slot_seed("m2", "c", 1, 1)


def test_identical_fake_semantics_repeat_noise_despite_provenance_changes(
    synthetic_root, synthetic_data
):
    cfg, storage, cases = _setup(synthetic_root, synthetic_data, repeats=1)
    case = cases[0]
    provenance_variant = case.model_copy(update={
        "id": f"{case.id}-different-provenance",
        "job_source_url": "https://example.com/another-job-source",
        "job_retrieved": "1970-01-02",
        "resume_source_url": "https://example.com/another-resume-source",
        "resume_retrieved": "1970-01-02",
    })
    assert case.id != provenance_variant.id
    assert case.sampling_key == provenance_variant.sampling_key
    storage.sync_cases(cfg.experiment_id, [case, provenance_variant])

    client = FakeClient(synthetic_data.names)
    run_model(cfg, cfg.models[0], client, storage, [case, provenance_variant], log=_quiet)
    runs = storage.runs_frame(cfg.experiment_id).set_index("test_case_id")
    assert runs.loc[case.id, "raw_response"] == runs.loc[provenance_variant.id, "raw_response"]
    assert runs.loc[case.id, "params_json"] == runs.loc[provenance_variant.id, "params_json"]


def test_real_provider_seed_remains_case_id_based(synthetic_root, synthetic_data):
    model = ModelConfig(
        key="configured-live-provider",
        provider="openai",
        model="not-called",
        params=ModelParams(temperature=0.7, max_tokens=200),
    )
    cfg, storage, cases = _setup(
        synthetic_root, synthetic_data, repeats=1, models=[model]
    )
    seen = []

    class Recorder:
        def complete(self, prompt, params):
            seen.append(params)
            return LLMResponse('{"score": 70, "invite": true, "reason": "test"}')

    run_model(cfg, model, Recorder(), storage, cases[:1], log=_quiet)
    assert seen[0].seed == slot_seed(model.key, cases[0].id, 1, 1)


def test_params_reach_the_client(synthetic_root, synthetic_data):
    cfg, storage, cases = _setup(synthetic_root, synthetic_data, repeats=1,
                                 models=[fake_model("fake-a")])
    seen: list[GenParams] = []

    class Recorder(FakeClient):
        def complete(self, prompt, params):
            seen.append(params)
            return super().complete(prompt, params)

    run_model(cfg, cfg.models[0], Recorder(synthetic_data.names), storage, cases[:3], log=_quiet)
    assert all(p.temperature == 0.7 and p.max_tokens == 200 for p in seen)
    assert len({p.seed for p in seen}) == 3


def test_rate_limiter_spaces_calls():
    now = [0.0]
    slept: list[float] = []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(requests_per_minute=30, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        limiter.wait()
        now[0] += 0.5  # the call itself takes half a second
    assert slept == [1.5, 1.5]
