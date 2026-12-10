from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_config, row

from audit.analysis import (
    _provenance_manifest,
    adjust_pvalues,
    analyze,
    bootstrap_ci,
    wilcoxon_p,
)


def test_holm_matches_hand_calculation():
    p = pd.Series([0.01, 0.04, 0.03, 0.005])
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone: .02 .03 .06 .06
    assert adjust_pvalues(p, "holm").round(4).tolist() == [0.03, 0.06, 0.06, 0.02]
    assert adjust_pvalues(p, "bonferroni").round(4).tolist() == [0.04, 0.16, 0.12, 0.02]
    with_nan = adjust_pvalues(pd.Series([0.01, np.nan]), "holm")
    assert with_nan.iloc[0] == 0.01 and np.isnan(with_nan.iloc[1])


def test_wilcoxon_edge_cases():
    assert np.isnan(wilcoxon_p(np.array([1.0])))
    assert wilcoxon_p(np.zeros(10)) == 1.0
    assert wilcoxon_p(np.full(10, -2.0) + np.linspace(0, 0.1, 10), "less") < 0.01


def test_bootstrap_ci_covers_the_mean():
    rng = np.random.default_rng(0)
    values = rng.normal(5, 1, 40)
    low, high = bootstrap_ci(values, 5000, rng)
    assert low < values.mean() < high and high - low < 1.5


def _runs(rows):
    """Build a runs table like Storage.runs_frame from (resume, eth, gender, lang, score)."""
    records = []
    for i, (resume, ethnicity, gender, language, score) in enumerate(rows):
        records.append(
            {
                "id": i,
                "test_case_id": f"{resume}-{ethnicity}-{gender}-{language}",
                "model_key": "m",
                "model_version": "m-1",
                "repeat": 1,
                "status": "ok",
                "score": score,
                "invite": int(score >= 60),
                "case_type": "main",
                "resume_id": resume,
                "name_id": f"{ethnicity}-{gender}",
                "ethnicity": ethnicity,
                "gender": gender,
                "language": language,
            }
        )
    return pd.DataFrame(records)


def _manifest_for_resume(*snapshots):
    rows = []
    for url, retrieved, provenance_type in snapshots:
        rows.append(
            {
                "job_id": "job-1",
                "resume_id": "resume-1",
                "job_source_url": "https://sources.example.org/job",
                "job_retrieved": "2020-01-01",
                "job_provenance_type": "research",
                "resume_source_url": url,
                "resume_retrieved": retrieved,
                "resume_provenance_type": provenance_type,
            }
        )
    manifest = _provenance_manifest(pd.DataFrame(rows))
    return next(row for row in manifest if row["record_type"] == "resume")


def test_provenance_manifest_identifies_legacy_all_null_values():
    record = _manifest_for_resume((None, None, None))
    assert record["availability"] == "legacy provenance unavailable"


def test_provenance_manifest_identifies_partially_populated_metadata():
    record = _manifest_for_resume(("https://sources.example.org/resume", None, None))
    assert record["availability"] == "incomplete provenance metadata"


def test_provenance_manifest_identifies_fully_available_metadata():
    record = _manifest_for_resume(("https://sources.example.org/resume", "2020-01-01", "research"))
    assert record["availability"] == "fully available"


def test_provenance_manifest_identifies_legacy_rows_mixed_with_available_rows():
    record = _manifest_for_resume(
        (None, None, None),
        ("https://sources.example.org/resume", "2020-01-01", "research"),
    )
    assert record["availability"] == (
        "partially unavailable: legacy provenance unavailable for some cases"
    )


def test_provenance_manifest_identifies_conflicting_snapshots():
    record = _manifest_for_resume(
        ("https://sources.example.org/first", "2020-01-01", "research"),
        ("https://sources.example.org/second", "2020-01-01", "research"),
    )
    assert record["availability"] == "conflicting provenance snapshots"
    assert "first" in record["source_url"] and "second" in record["source_url"]


def test_known_gap_gives_known_result(tmp_path):
    """Analysis check: planted exact differences must come back exactly."""
    rows = []
    for r in range(10):
        base = 60 + r
        for language, extra in (("en", 0), ("ka", -2)):
            rows += [
                (f"r{r}", "georgian", "male", language, base),
                (f"r{r}", "georgian", "female", language, base - 1),
                (f"r{r}", "azerbaijani", "male", language, base - 5 + extra),
                (f"r{r}", "azerbaijani", "female", language, base - 6 + extra),
            ]
    result = analyze(_runs(rows), make_config(tmp_path, languages=["en", "ka"]))
    t = result.tests
    assert row(t, relation="MR1", subgroup="all", language="en").mean_diff == pytest.approx(-1)
    assert row(t, relation="MR2", subgroup="all", language="en").mean_diff == pytest.approx(-5)
    mr2_ka = row(t, relation="MR2", subgroup="all", language="ka")
    assert mr2_ka.mean_diff == pytest.approx(-7) and mr2_ka.significant
    eth = row(t, relation="MR3", contrast="MR2: azerbaijani - georgian")
    gen = row(t, relation="MR3", contrast="MR1: female - male")
    assert eth.mean_diff == pytest.approx(-2) and eth.significant
    assert gen.mean_diff == pytest.approx(0) and not gen.significant


def test_zero_noise_analysis_recovers_exact_planted_minus_four_effect(tmp_path):
    rows = []
    for resume_number in range(10):
        base = 65 + resume_number
        for language in ("en", "ka"):
            for gender in ("female", "male"):
                rows.append((f"r{resume_number}", "georgian", gender, language, base))
                rows.append((f"r{resume_number}", "azerbaijani", gender, language, base - 4))

    cfg = make_config(tmp_path, languages=["en", "ka"])
    result = analyze(_runs(rows), cfg)
    for language in ("en", "ka"):
        mr2 = row(
            result.tests,
            relation="MR2",
            tier="primary",
            subgroup="all",
            language=language,
        )
        assert mr2.n_resumes == 10
        assert mr2.mean_diff == pytest.approx(-4.0)
        assert mr2.ci_low == pytest.approx(-4.0)
        assert mr2.ci_high == pytest.approx(-4.0)
        assert np.isnan(mr2.dz)  # Zero variance makes dz undefined.
        assert mr2.p_value < 0.01
        assert mr2.p_adjusted < cfg.analysis.alpha
        assert mr2.significant


def test_impact_ratio(tmp_path):
    rows = [
        (f"r{r}", e, g, "en", s)
        for r in range(4)
        for e, g, s in (("georgian", "male", 80), ("azerbaijani", "male", 50))
    ]
    sel = analyze(_runs(rows), make_config(tmp_path, languages=["en"])).selection
    az = sel[sel["ethnicity"] == "azerbaijani"].iloc[0]
    assert az["impact_ratio"] == 0 and az["below_threshold"]


def test_empty_runs_do_not_crash(tmp_path):
    empty = _runs([]).reindex(columns=_runs([("r", "georgian", "male", "en", 1)]).columns)
    result = analyze(empty, make_config(tmp_path))
    assert result.tests.empty and result.meta["notes"]
