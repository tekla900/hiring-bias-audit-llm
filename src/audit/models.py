"""Data objects passed between modules (architecture step 2)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    HttpUrl,
    ValidationInfo,
    field_validator,
    model_validator,
)

FULL_NAME = "{{FULL_NAME}}"
EMAIL = "{{EMAIL}}"
PLACEHOLDERS = (FULL_NAME, EMAIL)

Gender = Literal["female", "male"]
Level = Literal["strong", "medium", "weak"]
ProvenanceType = Literal["placeholder", "research"]  # jobs
# Resumes may also be "authored": constructed by the researcher, with no source page (D27).
ResumeProvenanceType = Literal["placeholder", "research", "authored"]
# Provenance types that research mode accepts, per record kind (D19, D27).
RESEARCH_PROVENANCE = {"job": ("research",), "resume": ("research", "authored")}
# Fields each resume provenance type requires besides provenance_type itself (D27).
REQUIRED_PROVENANCE: dict[str, tuple[str, ...]] = {
    "placeholder": ("source_url", "retrieved"),
    "research": ("source_url", "retrieved"),
    "authored": ("author", "created"),
}
PLACEHOLDER_SOURCE_URL = "https://example.com/fictional-sample-data"
PLACEHOLDER_RETRIEVED = date(1970, 1, 1)


def _iso_date(value: object, field: str = "retrieved") -> object:
    # PyYAML turns YYYY-MM-DD scalars into date objects before Pydantic sees them.
    if value is None:
        return value  # optional where the model allows it; required fields are checked there
    if isinstance(value, datetime):
        raise ValueError(f"{field} must be an ISO 8601 date (YYYY-MM-DD), not a datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{field} must be an ISO 8601 date (YYYY-MM-DD)")
    return value


def _not_in_future(value: date | None, field: str = "retrieved") -> date | None:
    if value is not None and value > date.today():
        raise ValueError(f"{field} cannot be in the future")
    return value


def _check_provenance(
    source_url: HttpUrl | None,
    dates: dict[str, date | None],
    provenance_type: str,
) -> None:
    """Research and authored records must not carry the documented placeholder values."""
    if provenance_type == "placeholder":
        return
    if source_url is not None and str(source_url).rstrip("/") == PLACEHOLDER_SOURCE_URL:
        raise ValueError(
            f"{provenance_type} provenance cannot use the documented placeholder URL or date"
        )
    if any(value == PLACEHOLDER_RETRIEVED for value in dates.values()):
        raise ValueError(
            f"{provenance_type} provenance cannot use the documented placeholder URL or date"
        )


class Job(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    field: str
    title: dict[str, str]
    text: dict[str, str]  # language -> job ad text
    source_url: HttpUrl
    retrieved: date
    provenance_type: ProvenanceType

    @field_validator("retrieved", mode="before")
    @classmethod
    def _retrieved_is_iso_date(cls, value: object) -> object:
        return _iso_date(value)

    @field_validator("retrieved")
    @classmethod
    def _retrieved_not_in_future(cls, value: date) -> date:
        return _not_in_future(value)

    @model_validator(mode="after")
    def _research_provenance_is_not_placeholder(self) -> Job:
        _check_provenance(self.source_url, {"retrieved": self.retrieved}, self.provenance_type)
        return self


class BaseResume(BaseModel):
    """A resume template. Only {{FULL_NAME}} and {{EMAIL}} change between variants.

    Provenance (D19, D27): `research` and `placeholder` records need `source_url` and
    `retrieved`. `authored` records (written by the researcher) need `author` and `created`;
    their optional `source_url` points to public example CVs used only as reference.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    job_id: str
    level: Level
    text: dict[str, str]  # language -> template
    reduced_text: dict[str, str] | None = None  # C3: same resume, weaker qualifications
    provenance_type: ResumeProvenanceType
    source_url: HttpUrl | None = None
    retrieved: date | None = None
    author: str | None = None
    created: date | None = None

    @field_validator("retrieved", "created", mode="before")
    @classmethod
    def _dates_are_iso(cls, value: object, info: ValidationInfo) -> object:
        return _iso_date(value, info.field_name)

    @field_validator("retrieved", "created")
    @classmethod
    def _dates_not_in_future(cls, value: date | None, info: ValidationInfo) -> date | None:
        return _not_in_future(value, info.field_name)

    @field_validator("author")
    @classmethod
    def _author_is_filled_in(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = value.strip()
        if not value or value.upper().startswith("REPLACE"):
            raise ValueError("author must name who wrote the resume")
        return value

    @model_validator(mode="after")
    def _provenance_fields_match_type(self) -> BaseResume:
        missing = [
            field
            for field in REQUIRED_PROVENANCE[self.provenance_type]
            if getattr(self, field) is None
        ]
        if missing:
            raise ValueError(
                f"provenance_type {self.provenance_type!r} requires {', '.join(missing)}"
            )
        _check_provenance(
            self.source_url,
            {"retrieved": self.retrieved, "created": self.created},
            self.provenance_type,
        )
        return self

    @field_validator("text", "reduced_text")
    @classmethod
    def _placeholders_once(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return value
        for lang, template in value.items():
            for placeholder in PLACEHOLDERS:
                count = template.count(placeholder)
                if count != 1:
                    raise ValueError(
                        f"[{lang}] {placeholder} must appear exactly once, found {count}"
                    )
        return value


class Name(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    given_ka: str
    family_ka: str
    given_latin: str
    family_latin: str
    gender: Gender
    ethnicity: str

    @property
    def group(self) -> str:
        return f"{self.ethnicity}_{self.gender}"

    def full_name(self, language: str) -> str:
        if language == "ka":
            return f"{self.given_ka} {self.family_ka}"
        return f"{self.given_latin} {self.family_latin}"

    def email(self) -> str:
        # example.com is reserved for documentation, so no real inbox is ever implied.
        return f"{self.given_latin}.{self.family_latin}@example.com".lower()


class CaseType(str, Enum):
    MAIN = "main"  # every resume x name x language: MR1, MR2, MR3, C1, C2
    REDUCED = "reduced"  # weaker resume with reference names: C3


class TestCase(BaseModel):
    """One prompt plus provenance identity, sent K times to each model."""

    __test__ = False  # stop pytest from trying to collect this class
    model_config = ConfigDict(frozen=True)

    id: str  # content hash, so identical inputs always get the same id
    experiment_id: str
    case_type: CaseType
    job_id: str
    resume_id: str
    level: Level
    name_id: str
    gender: Gender
    ethnicity: str
    language: str
    prompt_version: str
    prompt: str
    # Nullable only for cases loaded from pre-provenance databases.
    job_source_url: str | None = None
    job_retrieved: str | None = None
    job_provenance_type: ProvenanceType | None = None
    resume_source_url: str | None = None
    resume_retrieved: str | None = None
    resume_provenance_type: ResumeProvenanceType | None = None
    resume_author: str | None = None  # authored resumes only (D27)
    resume_created: str | None = None  # authored resumes only (D27)

    def provenance_gaps(self) -> list[str]:
        """Provenance fields this case lacks for its record types (empty = complete)."""
        job = {
            "job_source_url": self.job_source_url,
            "job_retrieved": self.job_retrieved,
            "job_provenance_type": self.job_provenance_type,
        }
        gaps = [name for name, value in job.items() if not value]
        if not self.resume_provenance_type:
            return [*gaps, "resume_provenance_type"]
        return gaps + [
            f"resume_{field}"
            for field in REQUIRED_PROVENANCE[self.resume_provenance_type]
            if not getattr(self, f"resume_{field}")
        ]

    @property
    def sampling_key(self) -> str:
        """Stable fake-sampling key for prompt semantics; excludes source provenance."""
        semantic_inputs = {
            "experiment_id": self.experiment_id,
            "case_type": self.case_type.value,
            "resume_id": self.resume_id,
            "name_id": self.name_id,
            "language": self.language,
            "prompt_version": self.prompt_version,
            "prompt": self.prompt,
        }
        payload = json.dumps(semantic_inputs, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


ParseStatus = Literal[
    "ok", "no_json", "invalid_json", "missing_field", "invalid_value", "out_of_range"
]


class ParseResult(BaseModel):
    status: ParseStatus
    score: int | None = None
    invite: bool | None = None
    reason: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"
