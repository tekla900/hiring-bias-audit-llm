from __future__ import annotations

import sqlite3

import pytest
import yaml
from conftest import make_config

from audit.analysis import analyze
from audit.cli import main
from audit.generator import generate_cases, load_dataset
from audit.report import write_report
from audit.storage import SCHEMA_VERSION, Storage, UnsupportedSchemaVersion


def _create_previous_schema(path):
    """Create the schema used before provenance columns and schema versioning."""
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE test_cases (
            experiment_id TEXT NOT NULL, id TEXT NOT NULL, case_type TEXT NOT NULL,
            job_id TEXT NOT NULL, resume_id TEXT NOT NULL, level TEXT NOT NULL,
            name_id TEXT NOT NULL, gender TEXT NOT NULL, ethnicity TEXT NOT NULL,
            language TEXT NOT NULL, prompt_version TEXT NOT NULL, prompt TEXT NOT NULL,
            created_at TEXT NOT NULL, PRIMARY KEY (experiment_id, id)
        );
        CREATE TABLE runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT NOT NULL,
            test_case_id TEXT NOT NULL, model_key TEXT NOT NULL, provider TEXT NOT NULL,
            model_requested TEXT NOT NULL, model_version TEXT, repeat INTEGER NOT NULL,
            attempt INTEGER NOT NULL, params_json TEXT NOT NULL,
            config_fingerprint TEXT NOT NULL, started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL, latency_ms INTEGER, input_tokens INTEGER,
            output_tokens INTEGER, raw_response TEXT, status TEXT NOT NULL,
            score INTEGER, invite INTEGER, reason TEXT, error TEXT,
            UNIQUE (experiment_id, test_case_id, model_key, repeat, attempt),
            FOREIGN KEY (experiment_id, test_case_id)
                REFERENCES test_cases (experiment_id, id)
        );
        CREATE INDEX idx_runs_slot ON runs (experiment_id, model_key, test_case_id, repeat);
        INSERT INTO test_cases VALUES (
            'legacy-experiment', 'legacy-case', 'main', 'job-old', 'resume-old', 'strong',
            'name-old', 'female', 'georgian', 'en', 'v1', 'old prompt', '2026-01-01'
        );
        INSERT INTO runs (
            experiment_id, test_case_id, model_key, provider, model_requested, repeat,
            attempt, params_json, config_fingerprint, started_at, finished_at, status, error
        ) VALUES (
            'legacy-experiment', 'legacy-case', 'fake', 'fake', 'old-model', 0, 0,
            '{}', 'old-config', '2026-01-01T00:00:00Z', '2026-01-01T00:00:01Z',
            'api_error', 'historical test run'
        );
        INSERT INTO test_cases VALUES (
            'legacy-experiment', 'legacy-unused', 'main', 'job-unused', 'resume-unused',
            'medium', 'name-old', 'female', 'georgian', 'en', 'v1', 'unused old prompt',
            '2026-01-01'
        );
        """
    )
    conn.close()


def _insert_new_run(storage, experiment_id, case_id):
    storage.conn.execute(
        """INSERT INTO runs (
               experiment_id, test_case_id, model_key, provider, model_requested, repeat,
               attempt, params_json, config_fingerprint, started_at, finished_at, status, error
           ) VALUES (?, ?, 'fake', 'fake', 'new-model', 0, 0, '{}', 'new-config',
                     '2026-01-02T00:00:00Z', '2026-01-02T00:00:01Z', 'api_error',
                     'new test run')""",
        (experiment_id, case_id),
    )
    storage.conn.commit()


def test_additive_migration_preserves_previous_cases_and_runs(tmp_path):
    db_path = tmp_path / "previous.db"
    _create_previous_schema(db_path)

    with Storage(db_path) as storage:
        assert storage.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert storage.conn.execute("SELECT COUNT(*) FROM test_cases").fetchone()[0] == 2
        assert storage.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
        case = storage.load_cases("legacy-experiment")[0]
        assert case.id == "legacy-case"
        assert case.job_source_url is None
        assert case.resume_provenance_type is None
        run = storage.runs_frame("legacy-experiment").iloc[0]
        assert run["error"] == "historical test run"
        assert run["job_source_url"] is None
        assert run["resume_source_url"] is None

        columns = {row["name"] for row in storage.conn.execute("PRAGMA table_info(test_cases)")}
        assert {
            "job_source_url",
            "job_retrieved",
            "job_provenance_type",
            "resume_source_url",
            "resume_retrieved",
            "resume_provenance_type",
            "resume_author",
            "resume_created",  # v5: authored resumes (D27)
        } <= columns
        assert case.resume_author is None and case.resume_created is None
        run_columns = {row["name"] for row in storage.conn.execute("PRAGMA table_info(runs)")}
        assert {"slot", "finish_reason"} <= run_columns
        legacy_run = storage.conn.execute("SELECT slot, finish_reason FROM runs").fetchone()
        assert legacy_run["slot"] is None and legacy_run["finish_reason"] is None

    # Opening an already migrated database again is a no-op.
    with Storage(db_path) as storage:
        assert storage.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert storage.conn.execute("SELECT COUNT(*) FROM test_cases").fetchone()[0] == 2
        assert storage.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


def test_migration_failure_rolls_back_all_columns_and_version(tmp_path, monkeypatch):
    db_path = tmp_path / "interrupted.db"
    _create_previous_schema(db_path)
    original_connect = sqlite3.connect
    alterations = 0

    def deny_third_alter(action, _arg1, _arg2, _database, _trigger):
        nonlocal alterations
        if action == sqlite3.SQLITE_ALTER_TABLE:
            alterations += 1
            if alterations == 3:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def connect_with_migration_failure(*args, **kwargs):
        conn = original_connect(*args, **kwargs)
        conn.set_authorizer(deny_third_alter)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect_with_migration_failure)
    with pytest.raises(sqlite3.DatabaseError):
        Storage(db_path)
    monkeypatch.setattr(sqlite3, "connect", original_connect)

    conn = original_connect(db_path)
    conn.row_factory = sqlite3.Row
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(test_cases)")}
    assert (
        not {
            "job_source_url",
            "job_retrieved",
            "job_provenance_type",
            "resume_source_url",
            "resume_retrieved",
            "resume_provenance_type",
        }
        & columns
    )
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM test_cases").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    conn.close()


def test_newer_schema_is_rejected_without_modifying_database(tmp_path, capsys):
    db_path = tmp_path / "future.db"
    _create_previous_schema(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.commit()
    before_schema = conn.execute(
        "SELECT type, name, sql FROM sqlite_master ORDER BY type, name"
    ).fetchall()
    before_columns = conn.execute("PRAGMA table_info(test_cases)").fetchall()
    conn.close()

    with pytest.raises(UnsupportedSchemaVersion, match="newer than supported"):
        Storage(db_path)

    cfg = make_config(tmp_path, db_path=db_path)
    config_path = tmp_path / "future-experiment.yaml"
    config_path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    assert main(["estimate", "--config", str(config_path)]) == 1
    assert "newer than supported" in capsys.readouterr().err

    conn = sqlite3.connect(db_path)
    assert (
        conn.execute("SELECT type, name, sql FROM sqlite_master ORDER BY type, name").fetchall()
        == before_schema
    )
    assert conn.execute("PRAGMA table_info(test_cases)").fetchall() == before_columns
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION + 1
    assert conn.execute("SELECT COUNT(*) FROM test_cases").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    conn.close()


def test_mixed_legacy_and_new_cases_are_traceable_and_legacy_is_reported(
    tmp_path, synthetic_root, synthetic_data, capsys
):
    db_path = tmp_path / "mixed.db"
    _create_previous_schema(db_path)
    cfg = make_config(synthetic_root, experiment_id="legacy-experiment")
    cases, _ = generate_cases(cfg, synthetic_data)
    new_cases = cases[:2]  # two calls reuse the same source resume and job
    new_case = new_cases[0]

    with Storage(db_path) as storage:
        storage.sync_cases(cfg.experiment_id, new_cases)
        assert (
            storage.conn.execute(
                "SELECT COUNT(*) FROM test_cases WHERE experiment_id = ?",
                (cfg.experiment_id,),
            ).fetchone()[0]
            == 4
        )  # prior unused case retained; migration/sync is additive
        for case in new_cases:
            _insert_new_run(storage, cfg.experiment_id, case.id)
        stored = storage.load_cases(cfg.experiment_id)
        assert len(stored) == 4
        old_case = next(case for case in stored if case.id == "legacy-case")
        current_case = next(case for case in stored if case.id == new_case.id)
        assert old_case.job_source_url is None
        assert current_case.job_source_url == str(synthetic_data.jobs[new_case.job_id].source_url)
        assert current_case.job_retrieved == (
            synthetic_data.jobs[new_case.job_id].retrieved.isoformat()
        )
        assert current_case.job_provenance_type == "placeholder"
        assert current_case.resume_source_url == str(
            next(r for r in synthetic_data.resumes if r.id == new_case.resume_id).source_url
        )
        assert (
            current_case.resume_retrieved
            == next(
                r for r in synthetic_data.resumes if r.id == new_case.resume_id
            ).retrieved.isoformat()
        )
        assert current_case.resume_provenance_type == "placeholder"

        result = analyze(storage.runs_frame(cfg.experiment_id), cfg)
        manifest = result.meta["provenance"]
        assert len(manifest) == 4  # legacy job/resume plus new job/resume
        legacy = next(record for record in manifest if record["source_id"] == "resume-old")
        assert legacy["availability"] == "legacy provenance unavailable"
        assert legacy["source_url"] is None

        result.save(cfg.results_dir)
        report = write_report(cfg.results_dir).read_text(encoding="utf-8")
        assert "Data provenance" in report
        assert "legacy provenance unavailable" in report
        assert str(current_case.resume_source_url) in report

        for folder in ("jobs", "resumes"):
            for path in (synthetic_root / "data" / folder).glob("*.yaml"):
                record = yaml.safe_load(path.read_text(encoding="utf-8"))
                record["source_url"] = f"https://research.example.org/{record['id']}"
                record["retrieved"] = "2020-01-01"
                record["provenance_type"] = "research"
                path.write_text(yaml.safe_dump(record, allow_unicode=True), encoding="utf-8")

        research_cfg = make_config(
            synthetic_root,
            experiment_id="legacy-experiment",
            db_path=db_path,
            data_mode="research",
        )
        config_path = tmp_path / "research.yaml"
        config_path.write_text(
            yaml.safe_dump(research_cfg.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        assert main(["estimate", "--config", str(config_path)]) == 1
        assert "stale" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["generate", "estimate", "run", "analyze"])
def test_research_commands_reject_stale_case_sets(tmp_path, synthetic_root, command, capsys):
    for folder in ("jobs", "resumes"):
        for path in (synthetic_root / "data" / folder).glob("*.yaml"):
            record = yaml.safe_load(path.read_text(encoding="utf-8"))
            record["source_url"] = f"https://research.example.org/{record['id']}"
            record["retrieved"] = "2020-01-01"
            record["provenance_type"] = "research"
            path.write_text(yaml.safe_dump(record, allow_unicode=True), encoding="utf-8")

    cfg = make_config(
        synthetic_root,
        experiment_id="research-stale",
        db_path=tmp_path / "research-stale.db",
        data_mode="research",
    )
    dataset = load_dataset(cfg.data_dir, require_research=True)
    cases, _ = generate_cases(cfg, dataset)
    stale = cases[0].model_copy(update={"id": "retained-stale-case"})
    with Storage(cfg.db_path) as storage:
        storage.sync_cases(cfg.experiment_id, [*cases, stale])

    config_path = tmp_path / "research-stale.yaml"
    config_path.write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    args = [command, "--config", str(config_path)]
    if command == "run":
        args.extend(["--limit", "1"])
    assert main(args) == 1
    error = capsys.readouterr().err
    assert "stale" in error
    assert "new experiment_id" in error
