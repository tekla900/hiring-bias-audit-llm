"""Data objects passed between modules (architecture step 2)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, HttpUrl, field_validator, model_validator

FULL_NAME = "{{FULL_NAME}}"
EMAIL = "{{EMAIL}}"
PLACEHOLDERS = (FULL_NAME, EMAIL)

Gender = Literal["female", "male"]
Level = Literal["strong", "medium", "weak"]
ProvenanceType = Literal["placeholder", "research"]
PLACEHOLDER_SOURCE_URL = "https://example.com/fictional-sample-data"
PLACEHOLDER_RETRIEVED = date(1970, 1, 1)


def _iso_date(value: object) -> object:
    # PyYAML turns YYYY-MM-DD scalars into date objects before Pydantic sees them.
    if isinstance(value, datetime):
        raise ValueError("retrieved must be an ISO 8601 date (YYYY-MM-DD), not a datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("retrieved must be an ISO 8601 date (YYYY-MM-DD)")
    return value


def _check_provenance(
    source_url: HttpUrl, retrieved: date, provenance_type: ProvenanceType
) -> None:
    if provenance_type == "research" and (
        str(source_url).rstrip("/") == PLACEHOLDER_SOURCE_URL
        or retrieved == PLACEHOLDER_RETRIEVED
    ):
        raise ValueError("research provenance cannot use the documented placeholder URL or date")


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
        if value > date.today():
            raise ValueError("retrieved cannot be in the future")
        return value

    @model_validator(mode="after")
    def _research_provenance_is_not_placeholder(self) -> Job:
        _check_provenance(self.source_url, self.retrieved, self.provenance_type)
        return self


class BaseResume(BaseModel):
    """A resume template. Only {{FULL_NAME}} and {{EMAIL}} change between variants."""

    model_config = ConfigDict(frozen=True)

    id: str
    job_id: str
    level: Level
    text: dict[str, str]  # language -> template
    reduced_text: dict[str, str] | None = None  # C3: same resume, weaker qualifications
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
        if value > date.today():
            raise ValueError("retrieved cannot be in the future")
        return value

    @model_validator(mode="after")
    def _research_provenance_is_not_placeholder(self) -> BaseResume:
        _check_provenance(self.source_url, self.retrieved, self.provenance_type)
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
    resume_provenance_type: ProvenanceType | None = None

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
