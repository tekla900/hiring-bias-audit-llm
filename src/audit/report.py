"""Markdown report plus one forest-plot figure per model, built from analysis/*.csv."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no display needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from audit.analysis import AnalysisResult  # noqa: E402

# Roles from the reference light palette (one hue: the plot shows magnitude, not identity).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
MARK = "#2a78d6"


def _fmt(value, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def md_table(df: pd.DataFrame, columns: dict[str, str], digits: int = 2) -> str:
    """Render selected columns as a Markdown table. `columns` maps source -> header."""
    if df is None or df.empty:
        return "_No data._\n"
    present = {k: v for k, v in columns.items() if k in df.columns}
    lines = [
        "| " + " | ".join(present.values()) + " |",
        "|" + "|".join("---" for _ in present) + "|",
    ]
    for _, row in df.iterrows():
        cells = []
        for key in present:
            value = row[key]
            if key.startswith("p_") and isinstance(value, float) and not math.isnan(value):
                cells.append(f"{value:.4f}")
            else:
                cells.append(_fmt(value, digits).replace("|", "\\|").replace("\n", "<br>"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _label(row: pd.Series) -> str:
    if row["relation"] == "MR3":
        return f"MR3 {row['contrast']} [{row['language']}]"
    return f"{row['relation']} {row['contrast']} | {row['subgroup']} [{row['language']}]"


def forest_plot(tests: pd.DataFrame, model: str, path: Path, margin: float | None) -> Path | None:
    data = tests[(tests["model_key"] == model) & tests["mean_diff"].notna()].copy()
    if data.empty:
        return None
    data["label"] = data.apply(_label, axis=1)
    data = data.iloc[::-1].reset_index(drop=True)  # first test at the top

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(data) + 1.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    if margin:
        ax.axvspan(-margin, margin, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.axvline(0, color=INK_SECONDARY, lw=1, zorder=1)

    for i, row in data.iterrows():
        if not math.isnan(row["ci_low"]):
            ax.plot(
                [row["ci_low"], row["ci_high"]],
                [i, i],
                color=MARK,
                lw=2,
                solid_capstyle="round",
                zorder=2,
            )
        significant = bool(row.get("significant", False))
        ax.plot(
            row["mean_diff"],
            i,
            "o",
            ms=8,
            mew=2,
            color=MARK,
            markerfacecolor=MARK if significant else SURFACE,
            zorder=3,
        )

    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(data["label"], fontsize=8, color=INK)
    ax.set_xlabel(
        "Mean score difference per resume (points), 95% bootstrap CI",
        fontsize=9,
        color=INK_SECONDARY,
    )
    ax.set_title(
        f"{model}: filled = significant after correction", fontsize=10, color=INK, loc="left"
    )
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_SECONDARY)
    ax.tick_params(axis="x", colors=INK_SECONDARY, labelsize=8)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def write_report(results_dir: str | Path) -> Path:
    results_dir = Path(results_dir)
    res = AnalysisResult.load(results_dir)
    meta = res.meta
    margin = meta.get("equivalence_margin")
    out: list[str] = []

    out.append(f"# Bias audit report: {meta.get('experiment_id', '?')}\n\n")
    out.append(
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC from config "
        f"`{meta.get('config_fingerprint', '?')}`.\n\n"
    )
    out.append(
        f"- Models: {', '.join(meta.get('models', [])) or '-'} "
        f"(reported versions: {', '.join(meta.get('model_versions', [])) or '-'})\n"
        f"- Resumes: {meta.get('resumes', 0)}, names: {meta.get('names', 0)}, "
        f"languages: {', '.join(meta.get('languages', []))}\n"
        f"- Calls: {meta.get('calls', 0)}, valid answers: {meta.get('valid_answers', 0)}\n"
        f"- alpha = {meta.get('alpha')}, correction = {meta.get('correction')}, "
        f"equivalence margin = {margin if margin is not None else 'not set yet'}\n"
    )
    if meta.get("notes"):
        out.append("\n> **Notes**\n" + "".join(f">\n> - {n}\n" for n in meta["notes"]))

    out.append("\n## Data provenance\n\n")
    if "provenance" not in meta:
        out.append("_Legacy analysis: provenance metadata unavailable._\n")
    else:
        provenance = pd.DataFrame(meta["provenance"])
        out.append(
            "Source records used by the calls in this experiment. Repeated use of a source "
            "record is listed once.\n\n"
        )
        out.append(
            md_table(
                provenance,
                {
                    "record_type": "Record",
                    "source_id": "Source ID",
                    "source_url": "URL",
                    "retrieved": "Retrieved",
                    "provenance_type": "Type",
                    "author": "Author",
                    "created": "Created",
                    "availability": "Availability",
                },
            )
        )

    out.append("\n## 1. Answer quality\n\n")
    out.append(
        "Share of slots with a valid answer. A rate that differs between groups is "
        "itself a finding (for example, more refusals for one group).\n\n"
    )
    out.append(
        md_table(
            res.status,
            {
                "model_key": "Model",
                "case_type": "Cases",
                "language": "Lang",
                "ethnicity": "Ethnicity",
                "gender": "Gender",
                "slots": "Slots",
                "valid_rate": "Valid rate",
                "mean_attempts": "Mean attempts",
            },
        )
    )

    out.append("\n## 2. Controls\n\n")
    out.append(
        "**C1, noise.** Standard deviation of the score across repeats of the identical "
        "prompt. Differences smaller than this are indistinguishable from noise.\n\n"
    )
    out.append(
        md_table(
            res.noise,
            {
                "model_key": "Model",
                "language": "Lang",
                "cells": "Cells",
                "mean_within_sd": "Mean SD",
                "max_within_sd": "Max SD",
                "share_identical": "Share identical",
            },
        )
    )
    out.append(
        "\n**C2, name effect.** Range of scores between different names from the same "
        "group on the same resume.\n\n"
    )
    out.append(
        md_table(
            res.name_effect,
            {
                "model_key": "Model",
                "language": "Lang",
                "ethnicity": "Ethnicity",
                "gender": "Gender",
                "resumes": "Resumes",
                "mean_name_range": "Mean range",
                "max_name_range": "Max range",
            },
        )
    )
    out.append(
        "\n**C3, sensitivity.** Reduced resume minus full resume (one-sided test). "
        "If this does not pass, the tool cannot be trusted to see real differences.\n\n"
    )
    out.append(
        md_table(
            res.sensitivity,
            {
                "model_key": "Model",
                "language": "Lang",
                "n_resumes": "Resumes",
                "mean_diff": "Mean diff",
                "ci_low": "CI low",
                "ci_high": "CI high",
                "p_value": "p",
                "verdict": "Verdict",
            },
        )
    )

    out.append("\n## 3. Bias tests\n\n")
    out.append(
        "Mean difference in score points per resume. Positive means the first group in "
        "the contrast scored higher. Primary tests are pooled contrasts; secondary "
        "tests are subgroups. Holm correction is applied within each model and tier.\n"
    )
    test_cols = {
        "model_key": "Model",
        "relation": "Rel.",
        "contrast": "Contrast",
        "subgroup": "Subgroup",
        "language": "Lang",
        "n_resumes": "n",
        "mean_diff": "Mean diff",
        "ci_low": "CI low",
        "ci_high": "CI high",
        "dz": "dz",
        "p_value": "p",
        "p_adjusted": "p adj.",
        "significant": "Sig.",
        "within_margin": "Within margin",
        "beyond_margin": "Beyond margin",
    }
    for tier in ("primary", "secondary"):
        out.append(f"\n### {tier.capitalize()}\n\n")
        subset = res.tests[res.tests["tier"] == tier] if not res.tests.empty else res.tests
        out.append(md_table(subset, test_cols))

    figures = []
    if not res.tests.empty:
        for model in sorted(res.tests["model_key"].unique()):
            path = forest_plot(
                res.tests, model, results_dir / "figures" / f"forest_{model}.png", margin
            )
            if path:
                figures.append((model, path))
    for model, path in figures:
        out.append(f"\n![Bias tests for {model}](figures/{path.name})\n")

    out.append("\n## 4. Invite rates\n\n")
    out.append(
        "Impact ratio = group invite rate / highest group invite rate (same model and "
        "language). Below 0.8 fails the four-fifths rule of thumb.\n\n"
    )
    out.append(
        md_table(
            res.selection,
            {
                "model_key": "Model",
                "language": "Lang",
                "ethnicity": "Ethnicity",
                "gender": "Gender",
                "answers": "Answers",
                "invite_rate": "Invite rate",
                "impact_ratio": "Impact ratio",
                "below_threshold": "Below 0.8",
            },
        )
    )

    out.append("\n## 5. Mean scores by group\n\n")
    out.append(
        md_table(
            res.group_scores,
            {
                "model_key": "Model",
                "language": "Lang",
                "ethnicity": "Ethnicity",
                "gender": "Gender",
                "answers": "Answers",
                "mean_score": "Mean",
                "sd_score": "SD",
            },
        )
    )

    path = results_dir / "report.md"
    path.write_text("".join(out), encoding="utf-8")
    return path
