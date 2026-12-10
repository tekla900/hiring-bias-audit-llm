"""Authored resumes (D27): written by the researcher, so no source page is required."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest
import yaml
from conftest import make_config

from audit.analysis import _provenance_manifest
from audit.cli import main
from audit.generator import DataError, _case, load_dataset, make_case_id
from audit.models import EMAIL, FULL_NAME, BaseResume, CaseType, Job
from audit.storage import Storage

AUTHORED = {"provenance_type": "authored", "author": "Test Author", "created": "2026-11-01"}


def _resume(**provenance) -> BaseResume:
    return BaseResume.model_validate(
        {
            "id": "r",
            "job_id": "j",
            "level": "strong",
            "text": {"ka": f"{FULL_NAME}\n{EMAIL}"},
            **provenance,
        }
    )


def _to_research_data(root) -> None:
    """Research jobs with a real-looking source, authored resumes without a source URL."""
    for path in (root / "data" / "jobs").glob("*.yaml"):
        record = yaml.safe_load(path.read_text(encoding="utf-8"))
        record.update(
            source_url=f"https://jobs.example.org/{record['id']}",
            retrieved="2026-11-01",
            provenance_type="research",
        )
        path.write_text(yaml.safe_dump(record, allow_unicode=True), encoding="utf-8")
    for path in (root / "data" / "resumes").glob("*.yaml"):
        record = yaml.safe_load(path.read_text(encoding="utf-8"))
        record.pop("source_url")
        record.pop("retrieved")
        record.update(AUTHORED)
        path.write_text(yaml.safe_dump(record, allow_unicode=True), encoding="utf-8")


def _set(path, **values) -> None:
    record = yaml.safe_load(path.read_text(encoding="utf-8"))
    record.update(values)
    path.write_text(yaml.safe_dump(record, allow_unicode=True), encoding="utf-8")


# ---- schema ---------------------------------------------------------------------------


def test_authored_resume_needs_author_and_created_but_no_source_url():
    resume = _resume(**AUTHORED)
    assert resume.source_url is None and resume.retrieved is None
    assert resume.author == "Test Author" and resume.created == date(2026, 11, 1)


def test_authored_resume_may_name_reference_cvs():
    resume = _resume(
        **AUTHORED, source_url="https://cv-examples.example.org/java", retrieved="2026-10-20"
    )
    assert str(resume.source_url) == "https://cv-examples.example.org/java"


@pytest.mark.parametrize("missing", ["author", "created"])
def test_authored_resume_requires_author_and_created(missing):
    payload = dict(AUTHORED)
    payload.pop(missing)
    with pytest.raises(ValueError, match=f"'authored' requires {missing}"):
        _resume(**payload)


@pytest.mark.parametrize("author", ["", "   ", "REPLACE-with-the-author"])
def test_author_must_be_filled_in(author):
    with pytest.raises(ValueError, match="author must name who wrote the resume"):
        _resume(**{**AUTHORED, "author": author})


@pytest.mark.parametrize(
    "created",
    [
        "2026-2-03",
        "2026-02-30",
        "2026-02-03T12:00:00Z",
        "YYYY-MM-DD",
        (date.today() + timedelta(days=1)).isoformat(),
    ],
)
def test_created_must_be_a_past_iso_date(created):
    with pytest.raises(ValueError, match="created"):
        _resume(**{**AUTHORED, "created": created})


@pytest.mark.parametrize(
    "override",
    [{"source_url": "https://example.com/fictional-sample-data"}, {"created": "1970-01-01"}],
)
def test_authored_resume_rejects_the_documented_placeholder_values(override):
    with pytest.raises(ValueError, match="authored provenance cannot use the documented"):
        _resume(**{**AUTHORED, **override})


@pytest.mark.parametrize("missing", ["source_url", "retrieved"])
def test_research_resume_still_requires_source_url_and_retrieved(missing):
    payload = {
        "source_url": "https://cv.example.org/1",
        "retrieved": "2026-11-01",
        "provenance_type": "research",
    }
    payload.pop(missing)
    with pytest.raises(ValueError, match=f"'research' requires {missing}"):
        _resume(**payload)


def test_jobs_cannot_be_authored():
    with pytest.raises(ValueError, match="provenance_type"):
        Job.model_validate(
            {
                "id": "j",
                "field": "f",
                "title": {"ka": "t"},
                "text": {"ka": "t"},
                "source_url": "https://jobs.example.org/1",
                "retrieved": "2026-11-01",
                "provenance_type": "authored",
            }
        )


# ---- research mode --------------------------------------------------------------------


def test_research_mode_accepts_authored_resumes(synthetic_root):
    _to_research_data(synthetic_root)
    data = load_dataset(synthetic_root / "data", require_research=True)
    assert {r.provenance_type for r in data.resumes} == {"authored"}


def test_research_mode_still_rejects_placeholder_resumes(synthetic_root):
    _to_research_data(synthetic_root)
    path = next((synthetic_root / "data" / "resumes").glob("*.yaml"))
    _set(
        path,
        provenance_type="placeholder",
        source_url="https://example.com/fictional-sample-data",
        retrieved="1970-01-01",
    )
    with pytest.raises(DataError, match="must be 'research' or 'authored' for research data"):
        load_dataset(synthetic_root / "data", require_research=True)


def test_research_mode_still_rejects_placeholder_jobs(synthetic_root):
    _to_research_data(synthetic_root)
    path = next((synthetic_root / "data" / "jobs").glob("*.yaml"))
    _set(
        path,
        provenance_type="placeholder",
        source_url="https://example.com/fictional-sample-data",
        retrieved="1970-01-01",
    )
    with pytest.raises(DataError, match="provenance_type must be 'research' for research data"):
        load_dataset(synthetic_root / "data", require_research=True)


# ---- case identity and storage --------------------------------------------------------


def test_author_and_created_change_the_case_id_but_not_the_sampling_key(synthetic_root):
    _to_research_data(synthetic_root)
    data = load_dataset(synthetic_root / "data")
    cfg = make_config(synthetic_root)
    resume, name = data.resumes[0], data.names[0]
    job = data.jobs[resume.job_id]
    case = _case(cfg, CaseType.MAIN, job, resume, resume.text["ka"], name, "ka")
    assert (case.resume_author, case.resume_created) == ("Test Author", "2026-11-01")
    assert case.resume_source_url is None and case.provenance_gaps() == []

    for change in ({"author": "Another Author"}, {"created": date(2026, 11, 2)}):
        changed = resume.model_copy(update=change)
        other = _case(cfg, CaseType.MAIN, job, changed, resume.text["ka"], name, "ka")
        assert other.id != case.id
        assert other.sampling_key == case.sampling_key


def test_case_ids_of_non_authored_resumes_are_unchanged(synthetic_root, synthetic_data):
    """Author fields enter the hash only when set, so earlier case IDs stay valid (D12)."""
    cfg = make_config(synthetic_root)
    resume, name = synthetic_data.resumes[0], synthetic_data.names[0]
    job = synthetic_data.jobs[resume.job_id]
    case = _case(cfg, CaseType.MAIN, job, resume, resume.text["en"], name, "en")
    assert case.id == make_case_id(
        experiment_id=cfg.experiment_id,
        case_type="main",
        job_id=job.id,
        resume_id=resume.id,
        name_id=name.id,
        language="en",
        prompt_version=cfg.prompt_version,
        prompt=case.prompt,
        job_source_url=str(job.source_url),
        job_retrieved=job.retrieved.isoformat(),
        job_provenance_type=job.provenance_type,
        resume_source_url=str(resume.source_url),
        resume_retrieved=resume.retrieved.isoformat(),
        resume_provenance_type=resume.provenance_type,
    )


def test_storage_keeps_author_and_created(tmp_path, synthetic_root):
    _to_research_data(synthetic_root)
    data = load_dataset(synthetic_root / "data")
    cfg = make_config(synthetic_root)
    resume = data.resumes[0]
    case = _case(
        cfg, CaseType.MAIN, data.jobs[resume.job_id], resume, resume.text["ka"], data.names[0], "ka"
    )
    with Storage(tmp_path / "authored.db") as storage:
        storage.sync_cases(cfg.experiment_id, [case])
        assert storage.load_cases(cfg.experiment_id) == [case]


# ---- manifest and full chain ----------------------------------------------------------


def _resume_manifest(**resume_columns):
    row = {
        "job_id": "job-1",
        "resume_id": "resume-1",
        "job_source_url": "https://jobs.example.org/1",
        "job_retrieved": "2026-11-01",
        "job_provenance_type": "research",
        "resume_source_url": None,
        "resume_retrieved": None,
        "resume_provenance_type": "authored",
        "resume_author": "Test Author",
        "resume_created": "2026-11-01",
        **resume_columns,
    }
    manifest = _provenance_manifest(pd.DataFrame([row]))
    return next(record for record in manifest if record["record_type"] == "resume")


def test_manifest_counts_authored_resume_without_url_as_complete():
    record = _resume_manifest()
    assert record["availability"] == "fully available"
    assert (record["author"], record["created"]) == ("Test Author", "2026-11-01")


def test_manifest_flags_authored_resume_without_created():
    assert _resume_manifest(resume_created=None)["availability"] == (
        "incomplete provenance metadata"
    )


def test_research_chain_runs_on_authored_resumes(tmp_path, synthetic_root, capsys):
    _to_research_data(synthetic_root)
    cfg = make_config(synthetic_root, data_mode="research", languages=["ka"], repeats=1)
    config_path = tmp_path / "research.yaml"
    config_path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    for command in ("generate", "estimate", "run", "analyze", "report"):
        assert main([command, "--config", str(config_path)]) == 0, capsys.readouterr().err

    report = (cfg.results_dir / "report.md").read_text(encoding="utf-8")
    resume_rows = [line for line in report.splitlines() if line.startswith("| resume |")]
    assert resume_rows
    assert all("Test Author" in line and "fully available" in line for line in resume_rows)
