from __future__ import annotations

import pytest
from conftest import REPO, fake_model, make_config
from pydantic import ValidationError

from audit.config import load_config
from audit.generator import generate_cases
from audit.models import CaseType


def test_shipped_config_loads():
    cfg = load_config(REPO / "config" / "experiment.yaml")
    assert cfg.models[0].provider == "fake"
    assert len(cfg.fingerprint()) == 12


def test_pilot_config_matches_the_current_design(sample_data):
    """config/pilot.yaml: Georgian only, 10 repeats, Georgian/male references, C3 with 3 names."""
    cfg = load_config(REPO / "config" / "pilot.yaml")
    assert cfg.experiment_id == "pilot-v1"
    assert cfg.data_mode == "research"  # placeholder records are rejected (D19, D27)
    assert str(cfg.db_path) == "results/pilot-v1.db"
    assert str(cfg.results_dir) == "results/pilot-v1"
    assert cfg.languages == ["ka"]
    assert cfg.repeats == 10  # the pilot measures noise to choose K; the main run uses K = 5
    assert [(m.provider, m.model) for m in cfg.models] == [
        ("fake", "fake-noise-v1"),
        ("anthropic", "claude-haiku-5-5"),
    ]  # second real model: TBD
    # The installed Anthropic SDK has no temperature argument, so none may be configured (D5).
    assert all(m.params.temperature is None for m in cfg.models if m.provider == "anthropic")
    assert (cfg.analysis.reference_gender, cfg.analysis.reference_ethnicity) == ("male", "georgian")

    # C3 names: one per ethnicity, and each must still exist in data/names.csv. If the name
    # review changes the list, this fails until the provisional ids in pilot.yaml are updated.
    names = {n.id: n for n in sample_data.names}
    c3_ids = cfg.controls.reduced.name_ids
    assert c3_ids is not None and set(c3_ids) <= set(names)
    ethnicities = sorted({n.ethnicity for n in names.values()})
    assert sorted(names[i].ethnicity for i in c3_ids) == ethnicities

    cases, _ = generate_cases(cfg, sample_data)
    reduced = [c for c in cases if c.case_type == CaseType.REDUCED]
    assert {c.language for c in cases} == {"ka"}
    # A resume without reduced_text (for example r003) is left out of C3.
    with_reduced = [r for r in sample_data.resumes if "ka" in (r.reduced_text or {})]
    assert len(reduced) == len(with_reduced) * len(c3_ids)


def test_typo_in_config_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        make_config(tmp_path, repeatz=3)


def test_duplicate_model_keys_are_rejected(tmp_path):
    with pytest.raises(ValidationError, match="duplicate"):
        make_config(tmp_path, models=[fake_model("a"), fake_model("a")])


def test_fingerprint_changes_with_config(tmp_path):
    assert make_config(tmp_path).fingerprint() != make_config(tmp_path, repeats=5).fingerprint()
