from __future__ import annotations

import pytest
import yaml
from conftest import REPO, make_config

from audit.cli import main
from audit.config import ModelConfig, load_config
from audit.generator import (
    DataError,
    _case,
    generate_cases,
    load_dataset,
    render,
    validate_dataset,
)
from audit.models import EMAIL, FULL_NAME, BaseResume, CaseType, Job

PROVENANCE = {
    "source_url": "https://example.com/fictional-sample-data",
    "retrieved": "1970-01-01",
    "provenance_type": "placeholder",
}


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (
            Job,
            {
                "id": "j",
                "field": "testing",
                "title": {"en": "QA"},
                "text": {"en": "QA role"},
                **PROVENANCE,
            },
        ),
        (
            BaseResume,
            {
                "id": "r",
                "job_id": "j",
                "level": "strong",
                "text": {"en": f"{FULL_NAME} {EMAIL}"},
                **PROVENANCE,
            },
        ),
    ],
)
def test_provenance_metadata_accepts_valid_url_and_iso_date(model, payload):
    instance = model.model_validate(payload)
    assert str(instance.source_url).startswith("https://example.com/")
    assert instance.retrieved.isoformat() == "1970-01-01"


@pytest.mark.parametrize("model", [Job, BaseResume])
@pytest.mark.parametrize("missing_field", ["source_url", "retrieved", "provenance_type"])
def test_provenance_metadata_fields_are_required(model, missing_field):
    payload = _provenance_payload(model)
    payload.pop(missing_field)
    with pytest.raises(ValueError, match=missing_field):
        model.model_validate(payload)


@pytest.mark.parametrize("model", [Job, BaseResume])
@pytest.mark.parametrize("bad_url", ["not-a-url", "ftp://example.com/source"])
def test_provenance_source_url_must_be_http_url(model, bad_url):
    payload = _provenance_payload(model)
    payload["source_url"] = bad_url
    with pytest.raises(ValueError, match="source_url"):
        model.model_validate(payload)


@pytest.mark.parametrize("model", [Job, BaseResume])
@pytest.mark.parametrize("bad_date", ["2026-2-03", "2026-02-30", "2026-02-03T12:00:00Z"])
def test_provenance_retrieved_must_be_iso_8601_date(model, bad_date):
    payload = _provenance_payload(model)
    payload["retrieved"] = bad_date
    with pytest.raises(ValueError, match="retrieved"):
        model.model_validate(payload)


@pytest.mark.parametrize("model", [Job, BaseResume])
def test_provenance_retrieved_cannot_be_in_future(model):
    from datetime import date, timedelta

    payload = _provenance_payload(model)
    payload["retrieved"] = (date.today() + timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="cannot be in the future"):
        model.model_validate(payload)


@pytest.mark.parametrize("model", [Job, BaseResume])
def test_research_provenance_cannot_reuse_documented_placeholder_values(model):
    payload = _provenance_payload(model)
    payload["provenance_type"] = "research"
    with pytest.raises(ValueError, match="cannot use the documented placeholder"):
        model.model_validate(payload)


def _provenance_payload(model):
    if model is Job:
        return {
            "id": "j",
            "field": "testing",
            "title": {"en": "QA"},
            "text": {"en": "QA role"},
            **PROVENANCE,
        }
    return {
        "id": "r",
        "job_id": "j",
        "level": "strong",
        "text": {"en": f"{FULL_NAME} {EMAIL}"},
        **PROVENANCE,
    }


def test_shipped_config_and_sample_data_are_valid(sample_data):
    cfg = load_config(REPO / "config" / "experiment.yaml")
    errors, _ = validate_dataset(sample_data, cfg.languages, cfg.controls.reduced.enabled)
    assert errors == []


@pytest.mark.parametrize(
    ("kind", "field", "value"),
    [
        ("job", "source_url", None),
        ("job", "retrieved", None),
        ("job", "provenance_type", None),
        ("resume", "source_url", "not a URL"),
        ("resume", "retrieved", "2026-02-30"),
        ("resume", "provenance_type", "synthetic"),
    ],
)
def test_loader_reports_file_and_invalid_provenance(synthetic_root, kind, field, value):
    folder = synthetic_root / "data" / ("jobs" if kind == "job" else "resumes")
    path = next(folder.glob("*.yaml"))
    record = yaml.safe_load(path.read_text(encoding="utf-8"))
    if value is None:
        record.pop(field)
    else:
        record[field] = value
    path.write_text(yaml.safe_dump(record, allow_unicode=True), encoding="utf-8")

    with pytest.raises(DataError) as error:
        load_dataset(synthetic_root / "data")
    assert path.name in str(error.value)
    assert field in str(error.value)


def test_synthetic_placeholders_generate_cases_but_are_rejected_for_research(
    synthetic_root, synthetic_data
):
    cfg = make_config(synthetic_root)
    assert not cfg.requires_research_provenance
    assert all(job.provenance_type == "placeholder" for job in synthetic_data.jobs.values())
    assert all(resume.provenance_type == "placeholder" for resume in synthetic_data.resumes)
    cases, _ = generate_cases(cfg, synthetic_data)
    assert cases

    with pytest.raises(DataError, match="provenance_type must be 'research'"):
        load_dataset(synthetic_root / "data", require_research=True)


@pytest.mark.parametrize(
    ("data_mode", "provider", "command"),
    [
        ("research", "fake", "generate"),
        ("sample", "openai", "run"),
    ],
)
def test_cli_cannot_run_placeholder_data_as_research(
    synthetic_root, tmp_path, capsys, data_mode, provider, command
):
    model = ModelConfig(key="model", provider=provider, model="not-called")
    cfg = make_config(synthetic_root, models=[model], data_mode=data_mode)
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )

    assert main([command, "--config", str(config_path)]) == 1
    assert "provenance_type must be 'research'" in capsys.readouterr().err


def test_case_counts(synthetic_root, synthetic_data):
    cfg = make_config(synthetic_root)
    cases, _ = generate_cases(cfg, synthetic_data)
    resumes, names, langs = len(synthetic_data.resumes), len(synthetic_data.names), 2
    main = [c for c in cases if c.case_type == CaseType.MAIN]
    reduced = [c for c in cases if c.case_type == CaseType.REDUCED]
    assert len(main) == resumes * names * langs
    assert len(reduced) == resumes * 4 * langs  # default: first name of each of 4 groups


def test_variants_differ_only_in_name_and_email(synthetic_data):
    """FR1: swapping the name back to the placeholders must give identical texts."""
    resume = synthetic_data.resumes[0]
    for language in ("en", "ka"):
        template = resume.text[language]
        restored = set()
        for name in synthetic_data.names:
            text = render(template, name, language)
            assert name.full_name(language) in text and name.email() in text
            restored.add(
                text.replace(name.full_name(language), FULL_NAME).replace(name.email(), EMAIL)
            )
        assert restored == {template}


def test_georgian_variant_uses_georgian_script(synthetic_data):
    name = synthetic_data.names[0]
    text = render(synthetic_data.resumes[0].text["ka"], name, "ka")
    assert text.splitlines()[0] == f"{name.given_ka} {name.family_ka}"
    assert name.email() in text  # e-mail addresses stay in Latin letters


def test_ids_are_deterministic_and_content_based(synthetic_root, synthetic_data):
    cfg = make_config(synthetic_root)
    first, _ = generate_cases(cfg, synthetic_data)
    second, _ = generate_cases(cfg, synthetic_data)
    assert [c.id for c in first] == [c.id for c in second]
    v2 = make_config(synthetic_root, experiment_id="other")
    third, _ = generate_cases(v2, synthetic_data)
    assert {c.id for c in first}.isdisjoint({c.id for c in third})


@pytest.mark.parametrize(
    ("record_type", "field", "replacement"),
    [
        ("job", "source_url", "https://example.com/other-job-source"),
        ("job", "retrieved", "1970-01-02"),
        ("job", "provenance_type", "research"),
        ("resume", "source_url", "https://example.com/other-resume-source"),
        ("resume", "retrieved", "1970-01-02"),
        ("resume", "provenance_type", "research"),
    ],
)
def test_case_hash_includes_source_attribution_and_retrieval_date(
    synthetic_root, synthetic_data, record_type, field, replacement
):
    cfg = make_config(synthetic_root)
    resume = synthetic_data.resumes[0]
    job = synthetic_data.jobs[resume.job_id]
    name = synthetic_data.names[0]
    original = _case(cfg, CaseType.MAIN, job, resume, resume.text["en"], name, "en")

    if record_type == "job":
        data = job.model_dump(mode="json")
        if field == "provenance_type":
            data.update(source_url="https://source.example.org/job", retrieved="2000-01-01")
        data[field] = replacement
        changed_job = Job.model_validate(data)
        changed = _case(cfg, CaseType.MAIN, changed_job, resume, resume.text["en"], name, "en")
    else:
        data = resume.model_dump(mode="json")
        if field == "provenance_type":
            data.update(source_url="https://source.example.org/resume", retrieved="2000-01-01")
        data[field] = replacement
        changed_resume = BaseResume.model_validate(data)
        changed = _case(cfg, CaseType.MAIN, job, changed_resume, resume.text["en"], name, "en")
    assert changed.id != original.id
    assert changed.sampling_key == original.sampling_key


def test_sampling_key_changes_when_prompt_or_semantic_candidate_input_changes(
    synthetic_root, synthetic_data
):
    cfg = make_config(synthetic_root)
    resume = synthetic_data.resumes[0]
    job = synthetic_data.jobs[resume.job_id]
    name = synthetic_data.names[0]
    original = _case(cfg, CaseType.MAIN, job, resume, resume.text["en"], name, "en")

    changed_prompt = original.model_copy(update={"prompt": original.prompt + "\nNew requirement"})
    changed_candidate = original.model_copy(update={"resume_id": "another-candidate"})
    changed_name = original.model_copy(update={"name_id": "another-name"})

    assert changed_prompt.sampling_key != original.sampling_key
    assert changed_candidate.sampling_key != original.sampling_key
    assert changed_name.sampling_key != original.sampling_key


def test_case_hash_includes_job_id_when_prompt_and_provenance_match(synthetic_root, synthetic_data):
    cfg = make_config(synthetic_root)
    resume = synthetic_data.resumes[0]
    job = synthetic_data.jobs[resume.job_id]
    name = synthetic_data.names[0]
    original = _case(cfg, CaseType.MAIN, job, resume, resume.text["en"], name, "en")
    other_job = job.model_copy(update={"id": "another-job-record"})
    changed = _case(cfg, CaseType.MAIN, other_job, resume, resume.text["en"], name, "en")

    assert changed.prompt == original.prompt
    assert changed.job_source_url == original.job_source_url
    assert changed.job_retrieved == original.job_retrieved
    assert changed.job_provenance_type == original.job_provenance_type
    assert changed.id != original.id


def test_placeholder_must_appear_exactly_once():
    with pytest.raises(ValueError, match="exactly once"):
        BaseResume(
            id="x",
            job_id="j",
            level="strong",
            text={"en": f"{FULL_NAME} {FULL_NAME} {EMAIL}"},
            **PROVENANCE,
        )
    with pytest.raises(ValueError, match="exactly once"):
        BaseResume(
            id="x", job_id="j", level="strong", text={"en": f"{FULL_NAME} no email"}, **PROVENANCE
        )


def test_unknown_job_is_an_error(synthetic_root, synthetic_data):
    bad = BaseResume(
        id="bad",
        job_id="missing",
        level="weak",
        text={"en": f"{FULL_NAME} {EMAIL}", "ka": f"{FULL_NAME} {EMAIL}"},
        **PROVENANCE,
    )
    data = type(synthetic_data)(
        synthetic_data.jobs, [*synthetic_data.resumes, bad], synthetic_data.names
    )
    with pytest.raises(DataError, match="unknown job_id"):
        generate_cases(make_config(synthetic_root), data)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"analysis": {"reference_gender": "nonbinary"}},
            "analysis.reference_gender 'nonbinary' does not occur in names.csv",
        ),
        # The synthetic names have Georgian and Azerbaijani names only.
        (
            {"analysis": {"reference_ethnicity": "armenian"}},
            "analysis.reference_ethnicity 'armenian' does not occur in names.csv",
        ),
        (
            {"controls": {"reduced": {"name_ids": ["geo_m_01", "nope_01"]}}},
            "controls.reduced.name_ids not in names.csv: ['nope_01']",
        ),
        # A typo is still a typo when C3 is switched off.
        (
            {"controls": {"reduced": {"enabled": False, "name_ids": ["nope_01"]}}},
            "controls.reduced.name_ids not in names.csv: ['nope_01']",
        ),
    ],
)
def test_config_must_match_names(synthetic_root, synthetic_data, overrides, message):
    cfg = make_config(synthetic_root, **overrides)
    with pytest.raises(DataError, match="invalid data or config") as error:
        generate_cases(cfg, synthetic_data)
    assert message in str(error.value)


def test_all_config_name_errors_are_reported_together(synthetic_root, synthetic_data):
    cfg = make_config(
        synthetic_root,
        analysis={"reference_gender": "nonbinary", "reference_ethnicity": "armenian"},
        controls={"reduced": {"name_ids": ["nope_01"]}},
    )
    with pytest.raises(DataError) as error:
        generate_cases(cfg, synthetic_data)
    text = str(error.value)
    assert "reference_gender" in text and "reference_ethnicity" in text and "nope_01" in text


def test_reduced_name_ids_choose_the_c3_names(synthetic_root, synthetic_data):
    cfg = make_config(synthetic_root, controls={"reduced": {"name_ids": ["geo_f_01", "aze_f_01"]}})
    cases, _ = generate_cases(cfg, synthetic_data)
    reduced = [c for c in cases if c.case_type == CaseType.REDUCED]
    assert {c.name_id for c in reduced} == {"geo_f_01", "aze_f_01"}
    assert len(reduced) == len(synthetic_data.resumes) * 2 * len(cfg.languages)


def test_cli_generate_stops_on_unknown_reference_group(synthetic_root, tmp_path, capsys):
    cfg = make_config(synthetic_root, analysis={"reference_ethnicity": "georgain"})
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )

    assert main(["generate", "--config", str(config_path)]) == 1
    assert "reference_ethnicity 'georgain' does not occur" in capsys.readouterr().err
    assert not cfg.db_path.exists()  # stopped before any test case was stored


def test_warns_when_a_name_also_appears_in_the_resume(synthetic_data):
    name = synthetic_data.names[0]
    leaky = BaseResume(
        id="leak",
        job_id=synthetic_data.resumes[0].job_id,
        level="strong",
        text={
            "en": f"{FULL_NAME} {EMAIL}\nReference: {name.given_latin}",
            "ka": f"{FULL_NAME} {EMAIL}",
        },
        **PROVENANCE,
    )
    data = type(synthetic_data)(synthetic_data.jobs, [leaky], synthetic_data.names)
    _, warnings = validate_dataset(data, ["en", "ka"], reduced_enabled=False)
    assert any(name.given_latin in w for w in warnings)
