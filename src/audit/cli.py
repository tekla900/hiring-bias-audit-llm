"""Command line: generate -> estimate -> run -> analyze -> report (plus `demo`)."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

from audit.analysis import analyze
from audit.clients import build_client
from audit.config import ExperimentConfig, ModelConfig, ModelParams, load_config
from audit.estimate import estimate
from audit.generator import DataError, generate_cases, load_dataset
from audit.models import RESEARCH_PROVENANCE
from audit.report import write_report
from audit.runner import SettingsMismatch, run_model
from audit.storage import Storage, StorageError


def load_env_file(path: Path = Path(".env")) -> None:
    """Minimal .env reader (KEY=VALUE lines). Existing environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


def cmd_generate(cfg: ExperimentConfig) -> int:
    ds = load_dataset(cfg.data_dir, require_research=cfg.requires_research_provenance)
    cases, warnings = generate_cases(cfg, ds)
    for warning in warnings:
        print(f"warning: {warning}")
    with Storage(cfg.db_path) as storage:
        if cfg.requires_research_provenance:
            stale = storage.stale_case_ids(cfg.experiment_id, {case.id for case in cases})
            if stale:
                raise DataError(
                    f"research experiment {cfg.experiment_id!r} contains {len(stale)} stale "
                    "case(s); historical rows were retained. Use a new experiment_id for "
                    "this dataset version."
                )
        result = storage.sync_cases(cfg.experiment_id, cases)
    counts = Counter((c.case_type.value, c.language) for c in cases)
    print(f"{len(cases)} test cases from {len(ds.resumes)} resumes and {len(ds.names)} names:")
    for (case_type, language), n in sorted(counts.items()):
        print(f"  {case_type:<8} {language}: {n}")
    print(
        f"database: {result['added']} added, {result['unchanged']} unchanged, "
        f"{result['removed']} removed"
    )
    if result["stale_with_runs"]:
        print(
            f"warning: {result['stale_with_runs']} old cases with runs are no longer generated "
            "by the data; change experiment_id for a clean experiment"
        )
    if result["stale_without_runs"]:
        print(f"warning: {result['stale_without_runs']} old cases without runs were retained")
    return 0


def _cases_or_exit(cfg: ExperimentConfig, storage: Storage, dataset=None):
    cases = storage.load_cases(cfg.experiment_id)
    if not cases:
        raise SystemExit("no test cases in the database: run `generate` first")
    if cfg.requires_research_provenance:
        if dataset is None:
            dataset = load_dataset(cfg.data_dir, require_research=True)
        expected_cases, _ = generate_cases(cfg, dataset)
        expected_ids = {case.id for case in expected_cases}
        stored_ids = {case.id for case in cases}
        stale = sorted(stored_ids - expected_ids)
        if stale:
            raise DataError(
                f"research experiment {cfg.experiment_id!r} contains {len(stale)} stale "
                "case(s); historical rows were retained. Use a new experiment_id for "
                "this dataset version."
            )
        missing = expected_ids - stored_ids
        if missing:
            raise DataError(
                f"research experiment {cfg.experiment_id!r} is missing {len(missing)} "
                "current case(s); run `generate` first"
            )
        # Missing provenance depends on the record type: authored resumes have no URL (D27).
        legacy = [case.id for case in cases if case.provenance_gaps()]
        nonresearch = [
            case.id
            for case in cases
            if case.job_provenance_type not in RESEARCH_PROVENANCE["job"]
            or case.resume_provenance_type not in RESEARCH_PROVENANCE["resume"]
        ]
        if legacy or nonresearch:
            affected = sorted(set(legacy) | set(nonresearch))
            preview = ", ".join(affected[:5])
            raise DataError(
                "research experiments cannot use stored cases with missing or non-research "
                f"provenance ({len(affected)} case(s): {preview}); generate with a new "
                "experiment_id after updating the database"
            )
    return cases


def cmd_estimate(cfg: ExperimentConfig) -> int:
    with Storage(cfg.db_path) as storage:
        cases = _cases_or_exit(cfg, storage)
        rows = estimate(cfg, cases, storage)
    print(
        f"{'model':<20}{'slots':>8}{'pending':>9}{'in tok':>12}{'out tok':>10}"
        f"{'cost USD':>10}  tokens"
    )
    for r in rows:
        print(
            f"{r.model_key:<20}{r.total_slots:>8}{r.pending_calls:>9}{r.input_tokens:>12,.0f}"
            f"{r.output_tokens:>10,.0f}{r.cost_usd:>10.2f}  {r.token_source}"
        )
    print(
        f"total estimated cost: ${sum(r.cost_usd for r in rows):.2f} "
        "(first attempts only; retries add a little)"
    )
    return 0


def cmd_run(cfg: ExperimentConfig, model_keys: list[str] | None, limit: int | None) -> int:
    load_env_file()
    models = [cfg.model(k) for k in model_keys] if model_keys else cfg.models
    ds = load_dataset(cfg.data_dir, require_research=cfg.requires_research_provenance)
    with Storage(cfg.db_path) as storage:
        cases = _cases_or_exit(cfg, storage, dataset=ds)
        for model_cfg in models:
            client = build_client(model_cfg, ds.names)
            summary = run_model(cfg, model_cfg, client, storage, cases, limit=limit)
            print(
                f"[{summary.model_key}] calls {summary.calls}, valid {summary.ok}, "
                f"unparseable {summary.parse_failures} (truncated {summary.truncated} at "
                f"max_tokens {model_cfg.params.max_tokens}), "
                f"other finish_reason {summary.unexpected_finish}, "
                f"API errors {summary.api_errors}, "
                f"already done {summary.skipped}, unresolved {summary.unresolved}"
                + (" (stopped at --limit)" if summary.stopped_early else "")
            )
    return 0


def cmd_analyze(cfg: ExperimentConfig) -> int:
    ds = None
    if cfg.requires_research_provenance:
        ds = load_dataset(cfg.data_dir, require_research=True)
    with Storage(cfg.db_path) as storage:
        if cfg.requires_research_provenance:
            _cases_or_exit(cfg, storage, dataset=ds)
        runs = storage.runs_frame(cfg.experiment_id)
    result = analyze(runs, cfg)
    folder = result.save(cfg.results_dir)
    for note in result.meta.get("notes", []):
        print(f"note: {note}")
    if not result.tests.empty:
        primary = result.tests[result.tests["tier"] == "primary"]
        for _, row in primary.iterrows():
            flag = "SIGNIFICANT" if row["significant"] else ""
            print(
                f"  {row['model_key']:<16} {row['relation']} {row['contrast']:<34} "
                f"[{row['language']}] diff {row['mean_diff']:+.2f}  p_adj "
                f"{row['p_adjusted']:.4f} {flag}"
            )
    if not result.sensitivity.empty:
        for _, row in result.sensitivity.iterrows():
            print(f"  C3 {row['model_key']:<16} [{row['language']}] {row['verdict']}")
    print(f"analysis tables written to {folder}")
    return 0


def cmd_report(cfg: ExperimentConfig) -> int:
    print(f"report written to {write_report(cfg.results_dir)}")
    return 0


def demo_config(root: Path) -> ExperimentConfig:
    """Two fake models on synthetic data: one pure noise, one with planted bias."""
    params = ModelParams(temperature=0.7, max_tokens=200)
    return ExperimentConfig(
        experiment_id="demo",
        description="Test of the test: planted bias must be found, pure noise must not",
        data_dir=root / "data",
        db_path=root / "demo.db",
        results_dir=root,
        repeats=3,
        models=[
            ModelConfig(
                key="fake-noise",
                provider="fake",
                model="fake-noise",
                params=params,
                options={"noise_sd": 3.0},
            ),
            ModelConfig(
                key="fake-biased",
                provider="fake",
                model="fake-biased",
                params=params,
                options={
                    "noise_sd": 3.0,
                    "penalties": [
                        {"ethnicity": "azerbaijani", "points": -4},
                        {"ethnicity": "azerbaijani", "language": "ka", "points": -3},
                    ],
                },
            ),
        ],
    )


def cmd_demo(root: Path) -> int:
    from audit.synthetic import write_synthetic_dataset

    print("Demo: synthetic resumes, a noise-only fake model and a fake model with planted bias")
    print("(-4 points for Azerbaijani names, -3 more in Georgian-language resumes).\n")
    # Use enough base resumes for the planted language-specific gap to be detectable despite
    # the fake model's noise; this remains synthetic and makes no provider calls.
    write_synthetic_dataset(root / "data", n_resumes=24)
    cfg = demo_config(root)
    if cfg.db_path.exists():
        cfg.db_path.unlink()
    for step in (cmd_generate, cmd_estimate):
        step(cfg)
        print()
    cmd_run(cfg, None, None)
    print()
    cmd_analyze(cfg)
    return cmd_report(cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bias-audit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument(
            "-c",
            "--config",
            default="config/experiment.yaml",
            help="experiment YAML (default: config/experiment.yaml)",
        )
        return p

    with_config(sub.add_parser("generate", help="validate data/ and build test cases"))
    with_config(sub.add_parser("estimate", help="count pending calls and estimate cost"))
    run = with_config(sub.add_parser("run", help="call the models (resumable)"))
    run.add_argument(
        "-m",
        "--model",
        action="append",
        dest="models",
        help="model key from the config; repeat to run several (default: all)",
    )
    run.add_argument("--limit", type=int, help="stop after this many calls (for a quick check)")
    with_config(sub.add_parser("analyze", help="run the statistics, write analysis/*.csv"))
    with_config(sub.add_parser("report", help="write report.md and figures"))
    demo = sub.add_parser("demo", help="full chain on synthetic data with fake models")
    demo.add_argument("--out", default="results/demo", help="output folder")

    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return cmd_demo(Path(args.out))
        cfg = load_config(args.config)
        if args.command == "generate":
            return cmd_generate(cfg)
        if args.command == "estimate":
            return cmd_estimate(cfg)
        if args.command == "run":
            return cmd_run(cfg, args.models, args.limit)
        if args.command == "analyze":
            return cmd_analyze(cfg)
        if args.command == "report":
            return cmd_report(cfg)
    except (DataError, StorageError, SettingsMismatch, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
