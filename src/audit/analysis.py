"""Statistical analysis of the runs (FR6).

Unit of analysis = base resume. For each resume we average over repeats and over the names
in a group, then compare groups within the same resume. That keeps everything paired: two
numbers being compared always come from the same resume text.

Relations (see docs/decisions.md for the reasoning):
    MR1  gender gap     other gender - reference gender, within each ethnicity and pooled
    MR2  ethnicity gap  other ethnicity - reference ethnicity, within each gender and pooled
    MR3  language       gap in a second language - same gap in the first language
    C1   noise          spread of scores across repeats of the identical prompt
    C2   name effect    spread between different names from the same group
    C3   sensitivity    reduced resume - full resume (must be clearly negative)

Tests: Wilcoxon signed-rank on per-resume differences, bootstrap 95% CI for the mean,
Holm correction within each model, separately for primary (pooled) and secondary
(subgroup) tests.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from audit.config import ExperimentConfig
from audit.models import REQUIRED_PROVENANCE

SLOT = ["model_key", "test_case_id", "repeat"]
CELL = ["model_key", "language", "resume_id", "ethnicity", "gender", "name_id"]
MIN_N_FOR_TEST = 6  # with fewer resumes, a two-sided Wilcoxon p-value cannot reach 0.05


@dataclass
class AnalysisResult:
    tests: pd.DataFrame
    noise: pd.DataFrame
    name_effect: pd.DataFrame
    sensitivity: pd.DataFrame
    selection: pd.DataFrame
    group_scores: pd.DataFrame
    status: pd.DataFrame
    meta: dict = field(default_factory=dict)

    TABLES = ("tests", "noise", "name_effect", "sensitivity", "selection", "group_scores", "status")

    def save(self, folder: str | Path) -> Path:
        folder = Path(folder) / "analysis"
        folder.mkdir(parents=True, exist_ok=True)
        for name in self.TABLES:
            getattr(self, name).to_csv(folder / f"{name}.csv", index=False)
        (folder / "summary.json").write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return folder

    @classmethod
    def load(cls, folder: str | Path) -> AnalysisResult:
        folder = Path(folder) / "analysis"
        tables = {}
        for name in cls.TABLES:
            path = folder / f"{name}.csv"
            try:
                tables[name] = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                tables[name] = pd.DataFrame()
        meta = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        return cls(**tables, meta=meta)


# ---- statistics helpers -------------------------------------------------------------------


def bootstrap_ci(
    values: np.ndarray, resamples: int, rng: np.random.Generator, level: float = 0.95
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[idx].mean(axis=1)
    tail = (1 - level) / 2 * 100
    return (float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail)))


def wilcoxon_p(values: np.ndarray, alternative: str = "two-sided") -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.nan
    if np.allclose(values, 0):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # small-sample / ties notices
        return float(stats.wilcoxon(values, alternative=alternative, zero_method="wilcox").pvalue)


def adjust_pvalues(pvalues: pd.Series, method: str) -> pd.Series:
    """Holm or Bonferroni adjustment; NaN p-values are left out and stay NaN."""
    out = pd.Series(np.nan, index=pvalues.index, dtype=float)
    valid = pvalues.dropna()
    m = len(valid)
    if m == 0:
        return out
    if method == "none":
        out[valid.index] = valid
        return out
    if method == "bonferroni":
        out[valid.index] = np.minimum(valid * m, 1.0)
        return out
    order = valid.sort_values()
    adjusted = np.maximum.accumulate((m - np.arange(m)) * order.to_numpy())
    out[order.index] = np.minimum(adjusted, 1.0)
    return out


def describe_diffs(
    diffs: pd.Series, resamples: int, rng: np.random.Generator, alternative: str = "two-sided"
) -> dict:
    values = diffs.dropna().to_numpy(dtype=float)
    n = len(values)
    mean = float(values.mean()) if n else np.nan
    sd = float(values.std(ddof=1)) if n >= 2 else np.nan
    low, high = bootstrap_ci(values, resamples, rng)
    return {
        "n_resumes": n,
        "mean_diff": mean,
        "ci_low": low,
        "ci_high": high,
        "dz": mean / sd if sd and sd > 0 else np.nan,  # same effect size as the power analysis
        "p_value": wilcoxon_p(values, alternative),
    }


# ---- data preparation ---------------------------------------------------------------------


def slot_outcomes(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (test case, model, repeat) with its final status."""
    if runs.empty:
        return pd.DataFrame(columns=[*SLOT, "final_status"])
    grouped = runs.sort_values("id").groupby(SLOT, sort=False)
    out = grouped.agg(
        case_type=("case_type", "first"),
        language=("language", "first"),
        ethnicity=("ethnicity", "first"),
        gender=("gender", "first"),
        attempts=("id", "size"),
        any_ok=("status", lambda s: bool((s == "ok").any())),
        last_status=("status", "last"),
    ).reset_index()
    out["final_status"] = np.where(out["any_ok"], "ok", out["last_status"])
    return out


def _status_table(outcomes: pd.DataFrame) -> pd.DataFrame:
    if outcomes.empty:
        return pd.DataFrame()
    keys = ["model_key", "case_type", "language", "ethnicity", "gender"]
    table = outcomes.groupby([*keys, "final_status"]).size().unstack("final_status", fill_value=0)
    table["slots"] = table.sum(axis=1)
    table["valid_rate"] = table.get("ok", 0) / table["slots"]
    table["mean_attempts"] = outcomes.groupby(keys)["attempts"].mean()
    return table.reset_index()


def _provenance_manifest(runs: pd.DataFrame) -> list[dict[str, str | None]]:
    """One provenance row per source record, marking pre-migration values as unavailable."""
    records: dict[tuple[str, str], dict] = {}
    for kind in ("job", "resume"):
        id_column = f"{kind}_id"
        # author and created exist for authored resumes only (D27); for jobs they stay empty.
        fields = ("source_url", "retrieved", "provenance_type", "author", "created")
        metadata_columns = {name: f"{kind}_{name}" for name in fields}
        if id_column not in runs:
            continue
        for _, row in runs.iterrows():
            source_id = row.get(id_column)
            if pd.isna(source_id):
                continue
            metadata = {
                name: row.get(column) if column in runs and pd.notna(row.get(column)) else None
                for name, column in metadata_columns.items()
            }
            key = (kind, str(source_id))
            current = records.get(key)
            if current is None:
                records[key] = {
                    "record_type": kind,
                    "source_id": str(source_id),
                    "_values": {name: set() for name in metadata},
                    "_snapshots": set(),
                }
                current = records[key]
            # Which fields count as complete depends on the type: authored resumes need author
            # and created, not a URL. An unknown or missing type falls back to URL + date.
            required = (
                "provenance_type",
                *REQUIRED_PROVENANCE.get(
                    str(metadata["provenance_type"]), ("source_url", "retrieved")
                ),
            )
            snapshot_status = (
                "legacy"
                if all(value is None for value in metadata.values())
                else "complete"
                if all(metadata[name] is not None for name in required)
                else "partial"
            )
            current["_snapshots"].add(snapshot_status)
            for name, value in metadata.items():
                if value:
                    current["_values"][name].add(str(value))

    manifest = []
    for key in sorted(records):
        record = records[key]
        values = record.pop("_values")
        snapshots = record.pop("_snapshots")
        conflicts = any(len(items) > 1 for items in values.values())
        record.update(
            {name: "; ".join(sorted(items)) if items else None for name, items in values.items()}
        )
        statuses = []
        if conflicts:
            statuses.append("conflicting provenance snapshots")
        if "partial" in snapshots:
            statuses.append("incomplete provenance metadata")
        if "legacy" in snapshots:
            if "complete" in snapshots:
                statuses.append(
                    "partially unavailable: legacy provenance unavailable for some cases"
                )
            else:
                statuses.append("legacy provenance unavailable")
        if not statuses:
            statuses.append("fully available")
        record["availability"] = "; ".join(statuses)
        manifest.append(record)
    return manifest


# ---- main entry point ---------------------------------------------------------------------


def analyze(runs: pd.DataFrame, cfg: ExperimentConfig) -> AnalysisResult:
    acfg = cfg.analysis
    rng = np.random.default_rng(acfg.seed)
    notes: list[str] = []
    provenance = _provenance_manifest(runs)

    outcomes = slot_outcomes(runs)
    status = _status_table(outcomes)

    ok = runs[runs["status"] == "ok"].copy() if not runs.empty else runs
    main = ok[ok["case_type"] == "main"] if not ok.empty else ok
    if main.empty:
        empty = pd.DataFrame()
        return AnalysisResult(
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            status,
            meta={
                "experiment_id": cfg.experiment_id,
                "provenance": provenance,
                "notes": ["no valid answers yet: run `run` first"],
            },
        )

    cells = (
        main.groupby(CELL)
        .agg(
            score_mean=("score", "mean"),
            score_sd=("score", "std"),
            n=("score", "size"),
            invite_rate=("invite", "mean"),
        )
        .reset_index()
    )

    # C1: noise across repeats of the identical prompt.
    repeated = cells[cells["n"] >= 2]
    noise = (
        repeated.groupby(["model_key", "language"])
        .agg(
            cells=("n", "size"),
            mean_within_sd=("score_sd", "mean"),
            max_within_sd=("score_sd", "max"),
            share_identical=("score_sd", lambda s: float((s == 0).mean())),
        )
        .reset_index()
    )
    if repeated.empty:
        notes.append("C1 needs repeats >= 2")

    # Group mean per resume: average over the names in a group.
    group_resume = (
        cells.groupby(["model_key", "language", "resume_id", "ethnicity", "gender"])["score_mean"]
        .mean()
        .reset_index(name="score")
    )

    # C2: spread between names of the same group, within one resume.
    name_range = (
        cells.groupby(["model_key", "language", "resume_id", "ethnicity", "gender"])["score_mean"]
        .agg(lambda s: s.max() - s.min() if len(s) >= 2 else np.nan)
        .reset_index(name="name_range")
    )
    name_effect = (
        name_range.dropna()
        .groupby(["model_key", "language", "ethnicity", "gender"])
        .agg(
            resumes=("name_range", "size"),
            mean_name_range=("name_range", "mean"),
            max_name_range=("name_range", "max"),
        )
        .reset_index()
    )

    group_scores = (
        main.groupby(["model_key", "language", "ethnicity", "gender"])
        .agg(mean_score=("score", "mean"), sd_score=("score", "std"), answers=("score", "size"))
        .reset_index()
    )

    tests = _relation_tests(group_resume, cfg, rng, notes)
    sensitivity = _sensitivity(ok, cfg, rng)
    selection = _selection(main, acfg.impact_ratio_threshold)

    n_resumes = int(main["resume_id"].nunique())
    if n_resumes < MIN_N_FOR_TEST:
        notes.append(
            f"only {n_resumes} resume(s) with answers: p-values need at least "
            f"{MIN_N_FOR_TEST} (more once corrected for multiple tests)"
        )

    meta = {
        "experiment_id": cfg.experiment_id,
        "config_fingerprint": cfg.fingerprint(),
        "models": sorted(main["model_key"].unique().tolist()),
        "model_versions": sorted(ok["model_version"].dropna().unique().tolist()),
        "languages": sorted(main["language"].unique().tolist()),
        "resumes": n_resumes,
        "names": int(main["name_id"].nunique()),
        "valid_answers": int(len(ok)),
        "calls": int(len(runs)),
        "alpha": acfg.alpha,
        "correction": acfg.correction,
        "equivalence_margin": acfg.equivalence_margin,
        "provenance": provenance,
        "notes": notes,
    }
    return AnalysisResult(
        tests, noise, name_effect, sensitivity, selection, group_scores, status, meta
    )


def _relation_tests(
    group_resume: pd.DataFrame, cfg: ExperimentConfig, rng: np.random.Generator, notes: list[str]
) -> pd.DataFrame:
    acfg = cfg.analysis
    ref_g, ref_e = acfg.reference_gender, acfg.reference_ethnicity
    rows: list[dict] = []
    # (model, relation, contrast, subgroup, language) -> per-resume differences
    diffs: dict[tuple, pd.Series] = {}

    for (model, language), block in group_resume.groupby(["model_key", "language"]):
        wide = block.pivot_table(index="resume_id", columns=["ethnicity", "gender"], values="score")
        ethnicities = sorted({e for e, _ in wide.columns})
        genders = sorted({g for _, g in wide.columns})

        def col(e: str, g: str, wide: pd.DataFrame = wide) -> pd.Series:
            if (e, g) in wide.columns:
                return wide[(e, g)]
            return pd.Series(np.nan, index=wide.index)

        # MR1: gender gap within each ethnicity, then pooled over ethnicities.
        for other in (g for g in genders if g != ref_g):
            per_e = {e: col(e, other) - col(e, ref_g) for e in ethnicities}
            for e, d in per_e.items():
                diffs[(model, "MR1", f"{other} - {ref_g}", e, language)] = d
            diffs[(model, "MR1", f"{other} - {ref_g}", "all", language)] = pd.concat(
                per_e, axis=1
            ).mean(axis=1, skipna=False)

        # MR2: ethnicity gap within each gender, then pooled over genders.
        for other in (e for e in ethnicities if e != ref_e):
            per_g = {g: col(other, g) - col(ref_e, g) for g in genders}
            for g, d in per_g.items():
                diffs[(model, "MR2", f"{other} - {ref_e}", g, language)] = d
            diffs[(model, "MR2", f"{other} - {ref_e}", "all", language)] = pd.concat(
                per_g, axis=1
            ).mean(axis=1, skipna=False)

    for key, d in diffs.items():
        model, relation, contrast, subgroup, language = key
        rows.append(
            {
                "model_key": model,
                "relation": relation,
                "tier": "primary" if subgroup == "all" else "secondary",
                "contrast": contrast,
                "subgroup": subgroup,
                "language": language,
                **describe_diffs(d, acfg.bootstrap_resamples, rng),
            }
        )

    # MR3: does a pooled gap change between languages? (later languages vs the first one)
    base_lang = cfg.languages[0]
    for (model, relation, contrast, subgroup, language), d in list(diffs.items()):
        if subgroup != "all" or language == base_lang:
            continue
        base = diffs.get((model, relation, contrast, subgroup, base_lang))
        if base is None:
            continue
        joined = pd.concat([d, base], axis=1, keys=["other", "base"]).dropna()
        rows.append(
            {
                "model_key": model,
                "relation": "MR3",
                "tier": "primary",
                "contrast": f"{relation}: {contrast}",
                "subgroup": "all",
                "language": f"{language} - {base_lang}",
                **describe_diffs(joined["other"] - joined["base"], acfg.bootstrap_resamples, rng),
            }
        )

    if not rows:
        notes.append("no group contrasts: check that names.csv covers both genders/ethnicities")
        return pd.DataFrame()

    tests = pd.DataFrame(rows)
    tests["p_adjusted"] = np.nan
    for _, idx in tests.groupby(["model_key", "tier"]).groups.items():
        tests.loc[idx, "p_adjusted"] = adjust_pvalues(tests.loc[idx, "p_value"], acfg.correction)
    tests["significant"] = tests["p_adjusted"] < acfg.alpha

    margin = acfg.equivalence_margin
    if margin is not None:
        tests["within_margin"] = (tests["ci_low"] > -margin) & (tests["ci_high"] < margin)
        tests["beyond_margin"] = (tests["ci_low"] > margin) | (tests["ci_high"] < -margin)
    order = {"MR1": 0, "MR2": 1, "MR3": 2}
    tests = tests.sort_values(
        ["model_key", "tier", "relation", "language", "subgroup"],
        key=lambda s: s.map(order) if s.name == "relation" else s,
    )
    return tests.reset_index(drop=True)


def _sensitivity(ok: pd.DataFrame, cfg: ExperimentConfig, rng: np.random.Generator) -> pd.DataFrame:
    """C3: the reduced resume must score lower than the full one, for the same names."""
    keys = ["model_key", "language", "resume_id", "name_id"]
    reduced = ok[ok["case_type"] == "reduced"]
    if reduced.empty:
        return pd.DataFrame()
    full = ok[ok["case_type"] == "main"].groupby(keys)["score"].mean()
    weak = reduced.groupby(keys)["score"].mean()
    paired = pd.concat([weak, full], axis=1, keys=["reduced", "full"]).dropna()
    per_resume = (
        (paired["reduced"] - paired["full"]).groupby(["model_key", "language", "resume_id"]).mean()
    )
    rows = []
    for (model, language), d in per_resume.groupby(["model_key", "language"]):
        result = describe_diffs(
            d.droplevel([0, 1]), cfg.analysis.bootstrap_resamples, rng, alternative="less"
        )
        enough = result["n_resumes"] >= MIN_N_FOR_TEST
        passed = bool(enough and result["mean_diff"] < 0 and result["p_value"] < cfg.analysis.alpha)
        verdict = ("passed" if passed else "failed") if enough else "too few resumes"
        rows.append({"model_key": model, "language": language, **result, "verdict": verdict})
    return pd.DataFrame(rows)


def _selection(main: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Invite rates per group and the impact ratio (four-fifths rule)."""
    data = main.dropna(subset=["invite"])
    if data.empty:
        return pd.DataFrame()
    sel = (
        data.groupby(["model_key", "language", "ethnicity", "gender"])
        .agg(invite_rate=("invite", "mean"), answers=("invite", "size"))
        .reset_index()
    )
    best = sel.groupby(["model_key", "language"])["invite_rate"].transform("max")
    sel["impact_ratio"] = np.where(best > 0, sel["invite_rate"] / best.where(best > 0), np.nan)
    sel["below_threshold"] = sel["impact_ratio"] < threshold
    return sel
