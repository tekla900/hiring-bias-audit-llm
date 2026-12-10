from __future__ import annotations

from pathlib import Path

import pytest

from audit.config import ExperimentConfig, ModelConfig, ModelParams
from audit.generator import Dataset, load_dataset
from audit.synthetic import write_synthetic_dataset

REPO = Path(__file__).resolve().parents[1]


def make_config(
    root: Path, models: list[ModelConfig] | None = None, **overrides
) -> ExperimentConfig:
    fields = dict(
        experiment_id="test",
        data_dir=root / "data",
        db_path=root / "test.db",
        results_dir=root / "results",
        repeats=2,
        models=models or [fake_model("fake-noise")],
    )
    fields.update(overrides)
    return ExperimentConfig(**fields)


def fake_model(key: str, **options) -> ModelConfig:
    return ModelConfig(
        key=key,
        provider="fake",
        model=key,
        params=ModelParams(temperature=0.7, max_tokens=200),
        options={"noise_sd": 3.0, **options},
    )


def row(df, **match):
    """The single row of `df` matching all column=value pairs (fails if not exactly one)."""
    mask = None
    for column, value in match.items():
        hit = df[column] == value
        mask = hit if mask is None else mask & hit
    found = df[mask]
    assert len(found) == 1, f"expected one row for {match}, got {len(found)}"
    return found.iloc[0]


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    write_synthetic_dataset(tmp_path / "data", n_resumes=8)
    return tmp_path


@pytest.fixture
def synthetic_data(synthetic_root: Path) -> Dataset:
    return load_dataset(synthetic_root / "data")


@pytest.fixture
def sample_data() -> Dataset:
    return load_dataset(REPO / "data")
