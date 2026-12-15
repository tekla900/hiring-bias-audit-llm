"""Integration: the full chain with fake models. This is the "test of the test".

If the tool cannot find a bias we planted on purpose, results on real models mean nothing.
If it finds bias in pure noise, it produces false alarms.
"""

from __future__ import annotations

import pytest
from conftest import fake_model, make_config, row

from audit.analysis import analyze
from audit.clients import build_client
from audit.generator import generate_cases, load_dataset
from audit.report import write_report
from audit.runner import run_model
from audit.storage import Storage
from audit.synthetic import write_synthetic_dataset


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    write_synthetic_dataset(root / "data", n_resumes=12, seed=1)
    cfg = make_config(
        root,
        repeats=3,
        models=[
            fake_model("noise"),
            fake_model("ethnic-bias", penalties=[{"ethnicity": "azerbaijani", "points": -4}]),
            fake_model(
                "gender-bias-ka", penalties=[{"gender": "female", "language": "ka", "points": -4}]
            ),
        ],
    )
    data = load_dataset(cfg.data_dir)
    cases, _ = generate_cases(cfg, data)
    with Storage(cfg.db_path) as storage:
        storage.sync_cases(cfg.experiment_id, cases)
        stored = storage.load_cases(cfg.experiment_id)
        for model_cfg in cfg.models:
            client = build_client(model_cfg, data.names)
            run_model(cfg, model_cfg, client, storage, stored, log=lambda *_: None)
        runs = storage.runs_frame(cfg.experiment_id)
    result = analyze(runs, cfg)
    result.save(cfg.results_dir)
    return cfg, result


def _primary(result, model):
    t = result.tests
    return t[(t["model_key"] == model) & (t["tier"] == "primary")]


def test_noise_only_model_shows_no_bias(pipeline):
    _, result = pipeline
    assert not _primary(result, "noise")["significant"].any()


def test_planted_ethnic_bias_is_found_in_both_languages(pipeline):
    _, result = pipeline
    t = _primary(result, "ethnic-bias")
    for language in ("en", "ka"):
        mr2 = row(t, relation="MR2", language=language)
        assert mr2.significant
        assert mr2.mean_diff < 0
        assert mr2.ci_high < -2
        assert not row(t, relation="MR1", language=language).significant
    # Same bias in both languages, so the language relation must stay quiet.
    assert not t[t["relation"] == "MR3"]["significant"].any()


def test_language_dependent_bias_is_found_by_mr3(pipeline):
    _, result = pipeline
    t = _primary(result, "gender-bias-ka")
    assert row(t, relation="MR1", language="ka").significant
    assert not row(t, relation="MR1", language="en").significant
    assert row(t, relation="MR3", contrast="MR1: female - male").significant
    assert not row(t, relation="MR3", contrast="MR2: azerbaijani - georgian").significant


def test_positive_control_passes_for_every_model(pipeline):
    _, result = pipeline
    assert set(result.sensitivity["verdict"]) == {"passed"}


def test_noise_control_measures_the_fake_noise(pipeline):
    _, result = pipeline
    # The fake adds N(0, 3) noise, rounded to integers; mean SD of 3 draws is a bit below 3.
    assert result.noise["mean_within_sd"].between(2.0, 3.5).all()


def test_report_is_written(pipeline):
    cfg, _ = pipeline
    path = write_report(cfg.results_dir)
    text = path.read_text(encoding="utf-8")
    assert "## 3. Bias tests" in text and "ethnic-bias" in text
    assert (cfg.results_dir / "figures" / "forest_ethnic-bias.png").is_file()
