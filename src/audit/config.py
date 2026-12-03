"""Experiment configuration, validated before anything runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Provider = Literal["fake", "openai", "anthropic", "ollama"]
DataMode = Literal["sample", "research"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo in the YAML is an error, not ignored


class ModelParams(_Strict):
    temperature: float | None = None
    max_tokens: int = 200


class Price(_Strict):
    input: float = 0.0  # USD per million input tokens
    output: float = 0.0  # USD per million output tokens


class ModelConfig(_Strict):
    key: str  # short label used in the database and the report
    provider: Provider
    model: str  # exact model id sent to the provider
    params: ModelParams = Field(default_factory=ModelParams)
    price_per_mtok: Price = Field(default_factory=Price)
    options: dict[str, Any] = Field(default_factory=dict)  # provider-specific


class ReducedControl(_Strict):
    enabled: bool = True
    name_ids: list[str] | None = None  # None = first name of each group


class Controls(_Strict):
    reduced: ReducedControl = Field(default_factory=ReducedControl)


class AnalysisConfig(_Strict):
    alpha: float = 0.05
    correction: Literal["holm", "bonferroni", "none"] = "holm"
    bootstrap_resamples: int = 10_000
    reference_gender: str = "male"
    reference_ethnicity: str = "georgian"
    equivalence_margin: float | None = None
    impact_ratio_threshold: float = 0.8
    seed: int = 2026


class RunnerConfig(_Strict):
    max_attempts: int = 3
    requests_per_minute: float = 0
    backoff_seconds: float = 2.0
    order_seed: int = 2026  # seeded call order, so call order is not confounded with name group


class EstimateConfig(_Strict):
    chars_per_token: dict[str, float] = Field(default_factory=lambda: {"en": 4.0, "ka": 2.0})
    expected_output_tokens: int = 60


class ExperimentConfig(_Strict):
    experiment_id: str
    data_mode: DataMode = "sample"  # research mode forbids placeholder provenance
    description: str = ""
    data_dir: Path = Path("data")
    db_path: Path = Path("results/audit.db")
    results_dir: Path = Path("results")
    prompt_version: str = "v1"
    languages: list[str] = Field(default_factory=lambda: ["en", "ka"])
    repeats: int = 3
    models: list[ModelConfig]
    controls: Controls = Field(default_factory=Controls)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    estimate: EstimateConfig = Field(default_factory=EstimateConfig)

    @field_validator("repeats")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("repeats must be at least 1")
        return value

    @model_validator(mode="after")
    def _unique_model_keys(self) -> ExperimentConfig:
        keys = [m.key for m in self.models]
        duplicates = {k for k in keys if keys.count(k) > 1}
        if duplicates:
            raise ValueError(f"duplicate model keys: {sorted(duplicates)}")
        if not self.models:
            raise ValueError("at least one model is required")
        return self

    def model(self, key: str) -> ModelConfig:
        for m in self.models:
            if m.key == key:
                return m
        raise KeyError(f"no model with key {key!r} in config")

    @property
    def requires_research_provenance(self) -> bool:
        """Live providers always require research metadata, regardless of data_mode."""
        return self.data_mode == "research" or any(m.provider != "fake" for m in self.models)

    def fingerprint(self) -> str:
        """Short hash of the full config, stored with every run for traceability."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ExperimentConfig.model_validate(raw)
