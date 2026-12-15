"""SQLite storage: one file holds the test cases and every model call (FR5)."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from audit.models import CaseType, TestCase

SCHEMA_VERSION = 5
PROVENANCE_COLUMNS = {
    "job_source_url": "TEXT",
    "job_retrieved": "TEXT",
    "job_provenance_type": "TEXT",
    "resume_source_url": "TEXT",
    "resume_retrieved": "TEXT",
    "resume_provenance_type": "TEXT",
}
AUTHORED_COLUMNS = {  # v5: authored resumes (D27)
    "resume_author": "TEXT",
    "resume_created": "TEXT",
}
# Nullable columns added to existing databases, per table, in the order they are added.
ADDED_COLUMNS = {
    "test_cases": {**PROVENANCE_COLUMNS, **AUTHORED_COLUMNS},  # v2, v5
    "runs": {
        "slot": "INTEGER",  # v3: position of the call in the seeded call order
        "finish_reason": "TEXT",  # v4: provider's stop/finish reason
    },
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS test_cases (
    experiment_id  TEXT NOT NULL,
    id             TEXT NOT NULL,
    case_type      TEXT NOT NULL,
    job_id         TEXT NOT NULL,
    resume_id      TEXT NOT NULL,
    level          TEXT NOT NULL,
    name_id        TEXT NOT NULL,
    gender         TEXT NOT NULL,
    ethnicity      TEXT NOT NULL,
    language       TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    prompt         TEXT NOT NULL,
    job_source_url TEXT,
    job_retrieved TEXT,
    job_provenance_type TEXT,
    resume_source_url TEXT,
    resume_retrieved TEXT,
    resume_provenance_type TEXT,
    resume_author TEXT,
    resume_created TEXT,
    created_at     TEXT NOT NULL,
    PRIMARY KEY (experiment_id, id)
);

CREATE TABLE IF NOT EXISTS runs (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id      TEXT NOT NULL,
    test_case_id       TEXT NOT NULL,
    model_key          TEXT NOT NULL,
    provider           TEXT NOT NULL,
    model_requested    TEXT NOT NULL,
    model_version      TEXT,
    repeat             INTEGER NOT NULL,
    attempt            INTEGER NOT NULL,
    slot               INTEGER,
    params_json        TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    started_at         TEXT NOT NULL,
    finished_at        TEXT NOT NULL,
    latency_ms         INTEGER,
    input_tokens       INTEGER,
    output_tokens      INTEGER,
    raw_response       TEXT,
    status             TEXT NOT NULL,
    score              INTEGER,
    invite             INTEGER,
    reason             TEXT,
    error              TEXT,
    finish_reason      TEXT,
    UNIQUE (experiment_id, test_case_id, model_key, repeat, attempt),
    FOREIGN KEY (experiment_id, test_case_id) REFERENCES test_cases (experiment_id, id)
);

CREATE INDEX IF NOT EXISTS idx_runs_slot
    ON runs (experiment_id, model_key, test_case_id, repeat);
"""

# Failed answers: each uses up one of the slot's `max_attempts` (API errors do not).
PARSE_FAILURES = (
    "no_json",
    "invalid_json",
    "missing_field",
    "invalid_value",
    "out_of_range",
    "truncated",  # unparseable because the answer hit max_tokens
    "unexpected_finish",  # not parsed: finish reason such as content_filter (runner.py)
)


class StorageError(RuntimeError):
    """The database cannot be safely used by this application version."""


class UnsupportedSchemaVersion(StorageError):
    """The database was created by a newer application schema."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class RunRecord:
    experiment_id: str
    test_case_id: str
    model_key: str
    provider: str
    model_requested: str
    model_version: str | None
    repeat: int
    attempt: int
    params_json: str
    config_fingerprint: str
    started_at: str
    finished_at: str
    latency_ms: int | None
    input_tokens: int | None
    output_tokens: int | None
    raw_response: str | None
    status: str
    score: int | None
    invite: bool | None
    reason: str | None
    error: str | None
    slot: int | None = None  # 1-based position in the seeded call order
    finish_reason: str | None = None  # provider's stop/finish reason; None for API errors


@dataclass
class SlotState:
    has_ok: bool = False
    parse_failures: int = 0
    rows: int = 0


class Storage:
    def __init__(self, db_path: str | Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA foreign_keys = ON")
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise UnsupportedSchemaVersion(
                    f"database schema version {version} is newer than supported "
                    f"{SCHEMA_VERSION}; upgrade this application before using the database"
                )
            self.conn.executescript(SCHEMA)
            self._migrate(version)
        except BaseException:
            self.conn.close()
            raise

    def _migrate(self, version: int) -> None:
        """Add missing nullable columns without rebuilding tables or removing existing rows."""
        missing = [
            (table, name, sql_type)
            for table, added in ADDED_COLUMNS.items()
            for name, sql_type in added.items()
            if name not in {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})")}
        ]
        if version < SCHEMA_VERSION or missing:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                for table, name, sql_type in missing:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
                self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self.conn.commit()
            except BaseException:
                self.conn.rollback()
                raise

    def case_ids(self, experiment_id: str) -> set[str]:
        rows = self.conn.execute(
            "SELECT id FROM test_cases WHERE experiment_id = ?", (experiment_id,)
        )
        return {row["id"] for row in rows}

    def stale_case_ids(self, experiment_id: str, expected_ids: set[str]) -> list[str]:
        """Return retained rows that are not part of the supplied current case set."""
        return sorted(self.case_ids(experiment_id) - expected_ids)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- test cases -------------------------------------------------------------------

    def sync_cases(self, experiment_id: str, cases: list[TestCase]) -> dict[str, int]:
        """Insert new cases and report stale records; existing case/run rows are retained."""
        existing = {
            row["id"]: row["n_runs"]
            for row in self.conn.execute(
                """SELECT c.id, COUNT(r.id) AS n_runs FROM test_cases c
                   LEFT JOIN runs r ON r.experiment_id = c.experiment_id AND r.test_case_id = c.id
                   WHERE c.experiment_id = ? GROUP BY c.id""",
                (experiment_id,),
            )
        }
        wanted = {c.id for c in cases}
        now = utc_now()
        added = 0
        with self.conn:
            for case in cases:
                if case.id in existing:
                    continue
                self.conn.execute(
                    """INSERT INTO test_cases (experiment_id, id, case_type, job_id, resume_id,
                       level, name_id, gender, ethnicity, language, prompt_version, prompt,
                       job_source_url, job_retrieved, job_provenance_type, resume_source_url,
                       resume_retrieved, resume_provenance_type, resume_author, resume_created,
                       created_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        case.experiment_id,
                        case.id,
                        case.case_type.value,
                        case.job_id,
                        case.resume_id,
                        case.level,
                        case.name_id,
                        case.gender,
                        case.ethnicity,
                        case.language,
                        case.prompt_version,
                        case.prompt,
                        case.job_source_url,
                        case.job_retrieved,
                        case.job_provenance_type,
                        case.resume_source_url,
                        case.resume_retrieved,
                        case.resume_provenance_type,
                        case.resume_author,
                        case.resume_created,
                        now,
                    ),
                )
                added += 1
            stale = stale_without_runs = 0
            for case_id, n_runs in existing.items():
                if case_id in wanted:
                    continue
                if n_runs:
                    stale += 1
                else:
                    stale_without_runs += 1
        return {
            "added": added,
            "unchanged": len(wanted) - added,
            "removed": 0,
            "stale_with_runs": stale,
            "stale_without_runs": stale_without_runs,
        }

    def load_cases(self, experiment_id: str) -> list[TestCase]:
        rows = self.conn.execute(
            # Ordered by content-hash ID, not by name: call order comes from the runner's slots.
            "SELECT * FROM test_cases WHERE experiment_id = ? ORDER BY id",
            (experiment_id,),
        ).fetchall()
        return [
            TestCase(
                id=r["id"],
                experiment_id=r["experiment_id"],
                case_type=CaseType(r["case_type"]),
                job_id=r["job_id"],
                resume_id=r["resume_id"],
                level=r["level"],
                name_id=r["name_id"],
                gender=r["gender"],
                ethnicity=r["ethnicity"],
                language=r["language"],
                prompt_version=r["prompt_version"],
                prompt=r["prompt"],
                job_source_url=r["job_source_url"],
                job_retrieved=r["job_retrieved"],
                job_provenance_type=r["job_provenance_type"],
                resume_source_url=r["resume_source_url"],
                resume_retrieved=r["resume_retrieved"],
                resume_provenance_type=r["resume_provenance_type"],
                resume_author=r["resume_author"],
                resume_created=r["resume_created"],
            )
            for r in rows
        ]

    # ---- runs -------------------------------------------------------------------------

    def slot_states(self, experiment_id: str, model_key: str) -> dict[tuple[str, int], SlotState]:
        states: dict[tuple[str, int], SlotState] = defaultdict(SlotState)
        rows = self.conn.execute(
            "SELECT test_case_id, repeat, status FROM runs "
            "WHERE experiment_id = ? AND model_key = ?",
            (experiment_id, model_key),
        )
        for row in rows:
            state = states[(row["test_case_id"], row["repeat"])]
            state.rows += 1
            if row["status"] == "ok":
                state.has_ok = True
            elif row["status"] in PARSE_FAILURES:
                state.parse_failures += 1
        return states

    def run_settings(self, experiment_id: str) -> list[sqlite3.Row]:
        """Distinct model_key, model_requested, params_json, config_fingerprint of stored calls."""
        return self.conn.execute(
            "SELECT DISTINCT model_key, model_requested, params_json, config_fingerprint "
            "FROM runs WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchall()

    def insert_run(self, record: RunRecord) -> None:
        values = asdict(record)
        if values["invite"] is not None:
            values["invite"] = int(values["invite"])
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        with self.conn:
            self.conn.execute(
                f"INSERT INTO runs ({columns}) VALUES ({placeholders})", tuple(values.values())
            )

    def runs_frame(self, experiment_id: str) -> pd.DataFrame:
        """All runs joined with their case metadata, one row per model call."""
        query = """
            SELECT r.*, c.case_type, c.job_id, c.resume_id, c.level, c.name_id, c.gender,
                   c.ethnicity, c.language, c.prompt_version, c.job_source_url, c.job_retrieved,
                   c.job_provenance_type, c.resume_source_url, c.resume_retrieved,
                   c.resume_provenance_type, c.resume_author, c.resume_created
            FROM runs r JOIN test_cases c
              ON c.experiment_id = r.experiment_id AND c.id = r.test_case_id
            WHERE r.experiment_id = ?
            ORDER BY r.model_key, r.slot, r.attempt, r.id
        """
        return pd.read_sql_query(query, self.conn, params=(experiment_id,))

    def measured_tokens(self, experiment_id: str, model_key: str) -> dict[str, dict[str, float]]:
        """Mean tokens per call by language, from successful runs (used by `estimate`)."""
        rows = self.conn.execute(
            """SELECT c.language, AVG(r.input_tokens) AS tin, AVG(r.output_tokens) AS tout,
                      COUNT(*) AS n
               FROM runs r JOIN test_cases c
                 ON c.experiment_id = r.experiment_id AND c.id = r.test_case_id
               WHERE r.experiment_id = ? AND r.model_key = ? AND r.status = 'ok'
                 AND r.input_tokens IS NOT NULL
               GROUP BY c.language""",
            (experiment_id, model_key),
        )
        return {
            row["language"]: {"input": row["tin"], "output": row["tout"], "n": row["n"]}
            for row in rows
        }
