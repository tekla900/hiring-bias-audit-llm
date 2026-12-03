from __future__ import annotations

import pytest
from conftest import REPO, fake_model, make_config
from pydantic import ValidationError

from audit.config import load_config


def test_shipped_config_loads():
    cfg = load_config(REPO / "config" / "experiment.yaml")
    assert cfg.models[0].provider == "fake"
    assert len(cfg.fingerprint()) == 12


def test_typo_in_config_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        make_config(tmp_path, repeatz=3)


def test_duplicate_model_keys_are_rejected(tmp_path):
    with pytest.raises(ValidationError, match="duplicate"):
        make_config(tmp_path, models=[fake_model("a"), fake_model("a")])


def test_fingerprint_changes_with_config(tmp_path):
    assert make_config(tmp_path).fingerprint() != make_config(tmp_path, repeats=5).fingerprint()
