from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml
from conftest import fake_model, make_config

from audit.cli import main
from audit.clients.base import GenParams, LLMResponse, ProviderError
from audit.clients.fake import FakeClient
from audit.clients.openai_client import OpenAIClient
from audit.config import ModelConfig, ModelParams
from audit.estimate import estimate
from audit.generator import generate_cases
from audit.runner import RateLimiter, SettingsMismatch, run_model, slot_seed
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

    summary = run_model(
        cfg, cfg.models[0], Down(), storage, cases[:1], sleep=sleeps.append, log=_quiet
    )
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
    provenance_variant = case.model_copy(
        update={
            "id": f"{case.id}-different-provenance",
            "job_source_url": "https://example.com/another-job-source",
            "job_retrieved": "1970-01-02",
            "resume_source_url": "https://example.com/another-resume-source",
            "resume_retrieved": "1970-01-02",
        }
    )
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
    cfg, storage, cases = _setup(synthetic_root, synthetic_data, repeats=1, models=[model])
    seen = []

    class Recorder:
        def complete(self, prompt, params):
            seen.append(params)
            return LLMResponse('{"score": 70, "invite": true, "reason": "test"}')

    run_model(cfg, model, Recorder(), storage, cases[:1], log=_quiet)
    assert seen[0].seed == slot_seed(model.key, cases[0].id, 1, 1)


def test_params_reach_the_client(synthetic_root, synthetic_data):
    cfg, storage, cases = _setup(
        synthetic_root, synthetic_data, repeats=1, models=[fake_model("fake-a")]
    )
    seen: list[GenParams] = []

    class Recorder(FakeClient):
        def complete(self, prompt, params):
            seen.append(params)
            return super().complete(prompt, params)

    run_model(cfg, cfg.models[0], Recorder(synthetic_data.names), storage, cases[:3], log=_quiet)
    assert all(p.temperature == 0.7 and p.max_tokens == 200 for p in seen)
    assert len({p.seed for p in seen}) == 3


def test_resume_refuses_changed_settings_and_lists_differences(synthetic_root, synthetic_data):
    """F1: one experiment never mixes requested model, call parameters or config."""
    cfg, storage, cases = _setup(synthetic_root, synthetic_data)
    run_model(
        cfg, cfg.models[0], FakeClient(synthetic_data.names), storage, cases, limit=5, log=_quiet
    )
    base = cfg.models[0]
    changes = {
        "model_requested": make_config(
            synthetic_root, models=[base.model_copy(update={"model": "other-model-id"})]
        ),
        "params_json.temperature": make_config(
            synthetic_root,
            models=[base.model_copy(update={"params": ModelParams(temperature=1.3)})],
        ),
        "params_json.options": make_config(
            synthetic_root, models=[base.model_copy(update={"options": {"noise_sd": 9.0}})]
        ),
        "config fingerprint": make_config(synthetic_root, description="edited"),
    }
    for expected, changed in changes.items():
        client = FakeClient(synthetic_data.names)
        with pytest.raises(SettingsMismatch) as error:
            run_model(changed, changed.models[0], client, storage, cases, log=_quiet)
        assert expected in str(error.value) and "config fingerprint" in str(error.value)
        assert client.calls == 0
    only_cosmetic = str(error.value)
    assert "model_requested" not in only_cosmetic and "params_json" not in only_cosmetic

    # The unchanged config resumes normally.
    rest = run_model(cfg, base, FakeClient(synthetic_data.names), storage, cases, log=_quiet)
    assert rest.skipped == 5 and rest.ok == len(cases) * cfg.repeats - 5


def test_cli_run_reports_changed_settings(synthetic_root, tmp_path, capsys):
    cfg = make_config(synthetic_root)
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    assert main(["generate", "-c", str(path)]) == 0
    assert main(["run", "-c", str(path), "--limit", "2"]) == 0

    raw = cfg.model_dump(mode="json")
    raw["models"][0]["params"]["temperature"] = 1.0
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["run", "-c", str(path)]) == 1
    err = capsys.readouterr().err
    assert "params_json.temperature: stored 0.7, config 1.0" in err
    assert "config fingerprint" in err


def _calls_in_order(cfg, storage, cases, names, limit=None):
    """Run the fake model; return the cases of this run's calls in the order they were made."""
    before = storage.conn.execute("SELECT COALESCE(MAX(id), 0) FROM runs").fetchone()[0]
    run_model(cfg, cfg.models[0], FakeClient(names), storage, cases, limit=limit, log=_quiet)
    rows = storage.conn.execute(
        "SELECT test_case_id FROM runs WHERE id > ? ORDER BY id", (before,)
    ).fetchall()
    by_id = {case.id: case for case in cases}
    return [by_id[row["test_case_id"]] for row in rows]


def test_call_order_is_a_seeded_shuffle_and_slots_are_stored(synthetic_root, synthetic_data):
    """F2: shuffled with a fixed seed, reproducible, not grouped by name; slot per call."""
    cfg, storage, cases = _setup(synthetic_root, synthetic_data)
    order = _calls_in_order(cfg, storage, cases, synthetic_data.names)
    nested = [case.id for case in cases for _ in range(cfg.repeats)]
    assert sorted(c.id for c in order) == sorted(nested) and [c.id for c in order] != nested

    # Calls were made in slot order, and slots are 1..N.
    runs = storage.conn.execute("SELECT slot FROM runs ORDER BY id").fetchall()
    assert [r["slot"] for r in runs] == list(range(1, len(nested) + 1))

    # Same seed, input in reverse order, fresh database: the same order.
    cfg2, storage2, _ = _setup(synthetic_root, synthetic_data, db_path=synthetic_root / "b.db")
    again = _calls_in_order(cfg2, storage2, list(reversed(cases)), synthetic_data.names)
    assert [c.id for c in again] == [c.id for c in order]

    # The group called first on a resume varies (old order: always Azerbaijani first).
    first = {}
    for case in order:
        first.setdefault((case.resume_id, case.language), case.ethnicity)
    assert set(first.values()) == {"georgian", "azerbaijani"}

    # Another seed gives another order.
    cfg3, storage3, _ = _setup(
        synthetic_root, synthetic_data, db_path=synthetic_root / "c.db", runner={"order_seed": 7}
    )
    other = _calls_in_order(cfg3, storage3, cases, synthetic_data.names)
    assert [c.id for c in other] != [c.id for c in order]


def test_resumed_run_keeps_the_same_order(synthetic_root, synthetic_data):
    cfg, storage, cases = _setup(synthetic_root, synthetic_data)
    first = _calls_in_order(cfg, storage, cases, synthetic_data.names, limit=7)
    rest = _calls_in_order(cfg, storage, cases, synthetic_data.names)
    cfg2, storage2, _ = _setup(synthetic_root, synthetic_data, db_path=synthetic_root / "b.db")
    uninterrupted = _calls_in_order(cfg2, storage2, cases, synthetic_data.names)
    assert [c.id for c in first + rest] == [c.id for c in uninterrupted]
    frame = storage.runs_frame(cfg.experiment_id)
    assert frame["slot"].tolist() == sorted(frame["slot"])  # queries order by slot


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])  # OpenAI/Ollama, Anthropic
def test_answers_cut_off_at_max_tokens_are_truncated_not_no_json(
    synthetic_root, synthetic_data, finish_reason
):
    """F3: a cut-off answer is not counted as a refusal; finish reason and limit are logged."""
    cfg, storage, cases = _setup(synthetic_root, synthetic_data, repeats=1)

    class CutOff:
        def complete(self, prompt, params):
            return LLMResponse(
                '{"score": 80, "invite": tr', "m-1", 10, 200, finish_reason=finish_reason
            )

    summary = run_model(cfg, cfg.models[0], CutOff(), storage, cases[:1], log=_quiet)
    runs = storage.runs_frame(cfg.experiment_id)
    assert len(runs) == cfg.runner.max_attempts  # retried like other unparseable answers
    assert (runs["status"] == "truncated").all()
    assert (runs["finish_reason"] == finish_reason).all()
    assert runs["error"].str.contains("max_tokens=200").all()
    assert summary.truncated == summary.parse_failures == cfg.runner.max_attempts
    assert summary.unresolved == 1


def test_refusal_that_finished_normally_stays_no_json(synthetic_root, synthetic_data):
    cfg, storage, cases = _setup(synthetic_root, synthetic_data, repeats=1)

    class Refuses:
        def complete(self, prompt, params):
            return LLMResponse("I can't evaluate this.", "m-1", 10, 6, finish_reason="stop")

    summary = run_model(cfg, cfg.models[0], Refuses(), storage, cases[:1], log=_quiet)
    runs = storage.runs_frame(cfg.experiment_id)
    assert (runs["status"] == "no_json").all() and (runs["finish_reason"] == "stop").all()
    assert summary.truncated == 0

    run_model(cfg, cfg.models[0], FakeClient(synthetic_data.names), storage, cases[1:2], log=_quiet)
    ok = storage.runs_frame(cfg.experiment_id).query("status == 'ok'")
    assert ok["finish_reason"].tolist() == ["stop"]


LUNA = ModelConfig(
    key="openai-luna",
    provider="openai",
    model="gpt-6-luna",
    params=ModelParams(temperature=None, max_tokens=1200),
    options={"reasoning_effort": "none", "json_mode": False},
)
VALID_JSON = '{"score": 75, "invite": true, "reason": "fits"}'


class StubOpenAISDK:
    """Stands in for `openai.OpenAI()`: every call returns the same answer and finish reason."""

    def __init__(self, content, finish_reason):
        self.calls = 0
        self.content, self.finish_reason = content, finish_reason
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        choice = SimpleNamespace(
            message=SimpleNamespace(content=self.content), finish_reason=self.finish_reason
        )
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=1200)
        return SimpleNamespace(model="gpt-6-luna", choices=[choice], usage=usage)


def _luna(sdk):
    return OpenAIClient(LUNA.model, client=sdk, **LUNA.options)


@pytest.mark.parametrize("content", ['{"score": 80, "invite": tr', "", None])
def test_openai_length_is_truncated(synthetic_root, synthetic_data, content):
    """A reasoning model can spend the whole budget and return no text: still `truncated`."""
    cfg, storage, cases = _setup(synthetic_root, synthetic_data, repeats=1, models=[LUNA])
    sdk = StubOpenAISDK(content, "length")
    summary = run_model(cfg, LUNA, _luna(sdk), storage, cases[:1], log=_quiet)
    runs = storage.runs_frame(cfg.experiment_id)
    assert (runs["status"] == "truncated").all() and (runs["finish_reason"] == "length").all()
    assert runs["error"].str.contains("max_tokens=1200").all()
    assert summary.truncated == cfg.runner.max_attempts and summary.unexpected_finish == 0


@pytest.mark.parametrize("finish_reason", ["content_filter", "tool_calls", "function_call"])
def test_other_finish_reasons_are_a_distinct_failure_not_parsed(
    synthetic_root, synthetic_data, finish_reason
):
    """Even a valid-looking JSON answer is not scored when the provider did not stop normally."""
    cfg, storage, cases = _setup(synthetic_root, synthetic_data, repeats=1, models=[LUNA])
    sdk = StubOpenAISDK(VALID_JSON, finish_reason)
    summary = run_model(cfg, LUNA, _luna(sdk), storage, cases[:1], log=_quiet)

    runs = storage.runs_frame(cfg.experiment_id)
    assert len(runs) == sdk.calls == cfg.runner.max_attempts  # retried like other failures
    assert (runs["status"] == "unexpected_finish").all()
    assert runs[["score", "invite", "reason"]].isna().all().all()
    assert (runs["error"] == f"finish_reason={finish_reason}; answer not parsed").all()
    assert (runs["finish_reason"] == finish_reason).all()
    assert (runs["raw_response"] == VALID_JSON).all()  # raw text is kept for review
    assert (runs["model_version"] == "gpt-6-luna").all()
    assert (runs["input_tokens"] == 100).all() and (runs["output_tokens"] == 1200).all()
    assert (summary.ok, summary.unexpected_finish, summary.parse_failures) == (0, 3, 0)
    assert summary.unresolved == 1

    # The used-up slot is not called again on resume, and `estimate` sees nothing pending.
    again = StubOpenAISDK(VALID_JSON, "stop")
    run_model(cfg, LUNA, _luna(again), storage, cases[:1], log=_quiet)
    assert again.calls == 0
    assert estimate(cfg, cases[:1], storage)[0].pending_calls == 0


@pytest.mark.parametrize("finish_reason", ["stop", "end_turn", None])
def test_normal_or_missing_finish_reason_is_parsed(synthetic_root, synthetic_data, finish_reason):
    cfg, storage, cases = _setup(synthetic_root, synthetic_data, repeats=1)

    class Answers:
        def complete(self, prompt, params):
            return LLMResponse(VALID_JSON, "m-1", 10, 6, finish_reason=finish_reason)

    summary = run_model(cfg, cfg.models[0], Answers(), storage, cases[:1], log=_quiet)
    runs = storage.runs_frame(cfg.experiment_id)
    assert runs["status"].tolist() == ["ok"] and runs["score"].tolist() == [75]
    assert summary.ok == 1 and summary.unexpected_finish == 0


def test_cli_run_summary_logs_truncation_and_max_tokens(synthetic_root, tmp_path, capsys):
    cfg = make_config(synthetic_root)
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    assert main(["generate", "-c", str(path)]) == 0
    capsys.readouterr()
    assert main(["run", "-c", str(path), "--limit", "3"]) == 0
    out = capsys.readouterr().out
    assert "(truncated 0 at max_tokens 200), other finish_reason 0," in out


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
