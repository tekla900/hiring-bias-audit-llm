"""Integration: the current design, three name-signalled ethnicities, Georgian only.

Fake models and synthetic data only. Each minority is compared with the Georgian reference
(MR2), never with the other minority. A penalty planted on Armenian names must show up in
armenian - georgian and nowhere else, pure noise must show up nowhere, and C3 must pass with
one reference name per ethnicity (docs/decisions.md D24-D26).
"""

from __future__ import annotations

import pytest
from conftest import fake_model, make_config, row

from audit.analysis import adjust_pvalues, analyze
from audit.clients import build_client
from audit.generator import generate_cases, load_dataset
from audit.models import CaseType
from audit.report import write_report
from audit.runner import run_model
from audit.storage import Storage
from audit.synthetic import ARMENIAN_NAMES, NAMES, write_synthetic_dataset

C3_NAMES = ["geo_m_01", "aze_m_01", "arm_m_01"]  # one reference name per ethnicity
ARM, AZE = "armenian - georgian", "azerbaijani - georgian"


@pytest.fixture(scope="module")
def three_groups(tmp_path_factory):
    root = tmp_path_factory.mktemp("three-ethnicities")
    write_synthetic_dataset(root / "data", n_resumes=12, seed=1, names=NAMES + ARMENIAN_NAMES)
    cfg = make_config(
        root,
        languages=["ka"],
        repeats=3,
        controls={"reduced": {"name_ids": C3_NAMES}},
        models=[
            fake_model("noise"),
            fake_model("armenian-bias", penalties=[{"ethnicity": "armenian", "points": -4}]),
        ],
    )
    data = load_dataset(cfg.data_dir)
    cases, warnings = generate_cases(cfg, data)
    with Storage(cfg.db_path) as storage:
        storage.sync_cases(cfg.experiment_id, cases)
        stored = storage.load_cases(cfg.experiment_id)
        for model_cfg in cfg.models:
            client = build_client(model_cfg, data.names)
            run_model(cfg, model_cfg, client, storage, stored, log=lambda *_: None)
        runs = storage.runs_frame(cfg.experiment_id)
    result = analyze(runs, cfg)
    result.save(cfg.results_dir)
    return cfg, data, cases, warnings, result


def _tests(result, model, tier=None):
    t = result.tests
    t = t[t["model_key"] == model]
    return t if tier is None else t[t["tier"] == tier]


def test_cases_cover_three_ethnicities_in_georgian_only(three_groups):
    _, data, cases, warnings, _ = three_groups
    assert warnings == []
    assert {c.language for c in cases} == {"ka"}
    assert {c.ethnicity for c in cases} == {"georgian", "azerbaijani", "armenian"}
    main = [c for c in cases if c.case_type == CaseType.MAIN]
    reduced = [c for c in cases if c.case_type == CaseType.REDUCED]
    assert len(main) == len(data.resumes) * len(data.names)  # 12 x 12 x 1 language
    assert len(reduced) == len(data.resumes) * len(C3_NAMES)
    assert {c.name_id for c in reduced} == set(C3_NAMES)


@pytest.mark.parametrize("model", ["noise", "armenian-bias"])
def test_each_minority_is_compared_with_georgian_only(three_groups, model):
    _, _, _, _, result = three_groups
    t = _tests(result, model)
    assert set(t.loc[t["relation"] == "MR2", "contrast"]) == {ARM, AZE}
    assert not (t["relation"] == "MR3").any()  # one language: MR3 is postponed, not computed
    primary = _tests(result, model, "primary")
    # One Holm family per model and tier: MR1 pooled plus both pooled MR2 contrasts.
    assert sorted(zip(primary["relation"], primary["contrast"], strict=True)) == [
        ("MR1", "female - male"),
        ("MR2", ARM),
        ("MR2", AZE),
    ]
    expected = adjust_pvalues(primary["p_value"], "holm")
    assert primary["p_adjusted"].tolist() == pytest.approx(expected.tolist())


def test_planted_armenian_bias_is_found_only_for_armenian(three_groups):
    _, _, _, _, result = three_groups
    primary = _tests(result, "armenian-bias", "primary")
    armenian = row(primary, relation="MR2", contrast=ARM)
    assert armenian.significant
    assert armenian.mean_diff < 0
    assert armenian.ci_high < -2
    assert not row(primary, relation="MR2", contrast=AZE).significant
    assert not row(primary, relation="MR1").significant
    flagged = _tests(result, "armenian-bias")
    assert set(flagged.loc[flagged["significant"], "contrast"]) == {ARM}


def test_noise_only_model_flags_nothing(three_groups):
    _, _, _, _, result = three_groups
    assert not _tests(result, "noise")["significant"].any()


def test_c3_passes_with_one_name_per_ethnicity(three_groups):
    _, _, _, _, result = three_groups
    sensitivity = result.sensitivity
    assert set(sensitivity["language"]) == {"ka"}
    assert set(sensitivity["model_key"]) == {"noise", "armenian-bias"}
    assert set(sensitivity["verdict"]) == {"passed"}


def test_report_lists_both_minority_contrasts(three_groups):
    cfg, _, _, _, _ = three_groups
    text = write_report(cfg.results_dir).read_text(encoding="utf-8")
    assert ARM in text and AZE in text
    assert "azerbaijani - armenian" not in text and "armenian - azerbaijani" not in text
