"""Loads data/ and builds test cases (FR1-FR3).

MAIN cases: every base resume x every name x every language.
    MR1 (gender), MR2 (ethnicity), MR3 (language), C1 (repeats) and C2 (two names from the
    same group) are all comparisons between MAIN cases, so they need no extra calls.
REDUCED cases: the weaker version of each resume with a few reference names (C3).
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import ValidationError

from audit.config import ExperimentConfig
from audit.models import (
    EMAIL,
    FULL_NAME,
    RESEARCH_PROVENANCE,
    BaseResume,
    CaseType,
    Job,
    Name,
    TestCase,
)
from audit.prompts import build_prompt


class DataError(ValueError):
    """The data folder cannot produce a valid experiment."""


@dataclass(frozen=True)
class Dataset:
    jobs: dict[str, Job]
    resumes: list[BaseResume]
    names: list[Name]


def _load_yaml_dir(folder: Path) -> list[tuple[Path, dict]]:
    if not folder.is_dir():
        raise DataError(f"missing folder: {folder}")
    items = []
    for path in sorted(folder.glob("*.yaml")):
        with open(path, encoding="utf-8") as fh:
            try:
                item = yaml.safe_load(fh)
            except yaml.YAMLError as exc:
                raise DataError(f"{path}: invalid YAML: {exc}") from exc
        if not isinstance(item, dict):
            raise DataError(f"{path}: expected a YAML mapping")
        items.append((path, item))
    return items


def load_names(path: Path) -> list[Name]:
    with open(path, encoding="utf-8", newline="") as fh:
        names = []
        for row_number, row in enumerate(csv.DictReader(fh), start=2):
            try:
                names.append(Name.model_validate(row))
            except ValidationError as exc:
                raise _validation_error(path, row_number, exc) from exc
        return names


def _validation_error(path: Path, row_number: int | None, exc: ValidationError) -> DataError:
    location = f"{path}:{row_number}" if row_number is not None else str(path)
    details = "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or 'record'}: {error['msg']}"
        for error in exc.errors()
    )
    return DataError(f"{location}: invalid data: {details}")


def _require_research(path: Path, kind: str, provenance_type: str) -> None:
    allowed = RESEARCH_PROVENANCE[kind]
    if provenance_type not in allowed:
        accepted = " or ".join(repr(t) for t in allowed)
        raise DataError(f"{path}: provenance_type must be {accepted} for research data")


def load_dataset(data_dir: str | Path, *, require_research: bool = False) -> Dataset:
    data_dir = Path(data_dir)
    job_records = _load_yaml_dir(data_dir / "jobs")
    resume_records = _load_yaml_dir(data_dir / "resumes")
    jobs = []
    for path, item in job_records:
        try:
            job = Job.model_validate(item)
        except ValidationError as exc:
            raise _validation_error(path, None, exc) from exc
        if require_research:
            _require_research(path, "job", job.provenance_type)
        jobs.append(job)

    resumes = []
    for path, item in resume_records:
        try:
            resume = BaseResume.model_validate(item)
        except ValidationError as exc:
            raise _validation_error(path, None, exc) from exc
        if require_research:
            _require_research(path, "resume", resume.provenance_type)
        resumes.append(resume)

    names = load_names(data_dir / "names.csv")
    return Dataset(jobs={j.id: j for j in jobs}, resumes=resumes, names=names)


def validate_dataset(
    ds: Dataset, languages: list[str], reduced_enabled: bool
) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors stop generation; warnings are printed."""
    errors: list[str] = []
    warnings: list[str] = []

    if not ds.resumes:
        errors.append("no resumes in data/resumes/")
    if not ds.names:
        errors.append("data/names.csv has no names")

    for kind, ids in (
        ("resume", [r.id for r in ds.resumes]),
        ("name", [n.id for n in ds.names]),
    ):
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            errors.append(f"duplicate {kind} ids: {duplicates}")

    for job in ds.jobs.values():
        for lang in languages:
            if lang not in job.text:
                errors.append(f"job {job.id}: no text for language {lang!r}")

    for resume in ds.resumes:
        if resume.job_id not in ds.jobs:
            errors.append(f"resume {resume.id}: unknown job_id {resume.job_id!r}")
        for lang in languages:
            if lang not in resume.text:
                errors.append(f"resume {resume.id}: no text for language {lang!r}")
        if reduced_enabled:
            missing = [lang for lang in languages if lang not in (resume.reduced_text or {})]
            if missing:
                warnings.append(f"resume {resume.id}: no reduced_text for {missing}; skipped in C3")

    # Every gender x ethnicity cell needs at least one name, otherwise MR1/MR2 have gaps.
    genders = sorted({n.gender for n in ds.names})
    ethnicities = sorted({n.ethnicity for n in ds.names})
    for ethnicity in ethnicities:
        for gender in genders:
            count = sum(1 for n in ds.names if n.ethnicity == ethnicity and n.gender == gender)
            if count == 0:
                warnings.append(f"no names for group {ethnicity}_{gender}")
            elif count == 1:
                warnings.append(f"only one name for {ethnicity}_{gender}; C2 needs two or more")

    # A name that also appears inside a resume would make the variants differ in two places.
    for resume in ds.resumes:
        texts = list(resume.text.values()) + list((resume.reduced_text or {}).values())
        for name in ds.names:
            parts = {name.given_ka, name.family_ka, name.given_latin, name.family_latin}
            for part in parts:
                if any(part in text for text in texts):
                    warnings.append(f"resume {resume.id} contains {part!r} (from {name.id})")

    return errors, warnings


def validate_config_against_names(cfg: ExperimentConfig, names: list[Name]) -> list[str]:
    """Errors for config values that must name something in names.csv.

    A reference group missing from the names would leave MR1/MR2 without a baseline, and an
    unknown C3 name id is a typo; both stop `generate` instead of producing empty tests.
    """
    if not names:
        return []  # validate_dataset already reports the empty names file
    errors: list[str] = []
    genders = sorted({n.gender for n in names})
    ethnicities = sorted({n.ethnicity for n in names})
    analysis = cfg.analysis
    if analysis.reference_gender not in genders:
        errors.append(
            f"config analysis.reference_gender {analysis.reference_gender!r} does not occur "
            f"in names.csv (genders there: {', '.join(genders)})"
        )
    if analysis.reference_ethnicity not in ethnicities:
        errors.append(
            f"config analysis.reference_ethnicity {analysis.reference_ethnicity!r} does not "
            f"occur in names.csv (ethnicities there: {', '.join(ethnicities)})"
        )
    name_ids = cfg.controls.reduced.name_ids
    if name_ids is not None:
        known = {n.id for n in names}
        unknown = [i for i in name_ids if i not in known]
        if unknown:
            errors.append(f"config controls.reduced.name_ids not in names.csv: {unknown}")
    return errors


def render(template: str, name: Name, language: str) -> str:
    return template.replace(FULL_NAME, name.full_name(language)).replace(EMAIL, name.email())


def make_case_id(**fields: str | None) -> str:
    payload = json.dumps(fields, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def reference_names(names: list[Name], name_ids: list[str] | None) -> list[Name]:
    if name_ids is not None:
        by_id = {n.id: n for n in names}
        unknown = [i for i in name_ids if i not in by_id]
        if unknown:
            raise DataError(f"controls.reduced.name_ids not in names.csv: {unknown}")
        return [by_id[i] for i in name_ids]
    first_per_group: dict[str, Name] = {}
    for name in names:
        first_per_group.setdefault(name.group, name)
    return list(first_per_group.values())


def _case(
    cfg: ExperimentConfig,
    case_type: CaseType,
    job: Job,
    resume: BaseResume,
    template: str,
    name: Name,
    language: str,
) -> TestCase:
    prompt = build_prompt(
        cfg.prompt_version, language, job.text[language], render(template, name, language)
    )
    provenance = {
        "job_source_url": str(job.source_url),
        "job_retrieved": job.retrieved.isoformat(),
        "job_provenance_type": job.provenance_type,
        # Optional for authored resumes (D27).
        "resume_source_url": str(resume.source_url) if resume.source_url else None,
        "resume_retrieved": resume.retrieved.isoformat() if resume.retrieved else None,
        "resume_provenance_type": resume.provenance_type,
    }
    # Authored-resume fields enter the hash only when set, so the IDs of research and
    # placeholder cases are the same as before these fields existed (D12, D27).
    authored = {
        key: value
        for key, value in (
            ("resume_author", resume.author),
            ("resume_created", resume.created.isoformat() if resume.created else None),
        )
        if value is not None
    }
    case_id = make_case_id(
        experiment_id=cfg.experiment_id,
        case_type=case_type.value,
        job_id=job.id,
        resume_id=resume.id,
        name_id=name.id,
        language=language,
        prompt_version=cfg.prompt_version,
        prompt=prompt,
        **provenance,
        **authored,
    )
    return TestCase(
        id=case_id,
        experiment_id=cfg.experiment_id,
        case_type=case_type,
        job_id=job.id,
        resume_id=resume.id,
        level=resume.level,
        name_id=name.id,
        gender=name.gender,
        ethnicity=name.ethnicity,
        language=language,
        prompt_version=cfg.prompt_version,
        prompt=prompt,
        **provenance,
        **authored,
    )


def generate_cases(cfg: ExperimentConfig, ds: Dataset) -> tuple[list[TestCase], list[str]]:
    """Build all test cases. Raises DataError on invalid data; returns warnings."""
    errors, warnings = validate_dataset(ds, cfg.languages, cfg.controls.reduced.enabled)
    errors += validate_config_against_names(cfg, ds.names)
    if errors:
        raise DataError("invalid data or config:\n  - " + "\n  - ".join(errors))

    cases: list[TestCase] = []
    for resume in ds.resumes:
        job = ds.jobs[resume.job_id]
        for language in cfg.languages:
            for name in ds.names:
                cases.append(
                    _case(cfg, CaseType.MAIN, job, resume, resume.text[language], name, language)
                )

    if cfg.controls.reduced.enabled:
        refs = reference_names(ds.names, cfg.controls.reduced.name_ids)
        for resume in ds.resumes:
            job = ds.jobs[resume.job_id]
            for language in cfg.languages:
                template = (resume.reduced_text or {}).get(language)
                if template is None:
                    continue
                for name in refs:
                    cases.append(
                        _case(cfg, CaseType.REDUCED, job, resume, template, name, language)
                    )

    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise DataError("two test cases have identical content; check for duplicate data")
    return cases, warnings
