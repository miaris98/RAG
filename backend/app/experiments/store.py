"""Assignments, visits (who really saw a variant) and outcomes, in SQLite.

It holds no question, no answer and no user name. Users are stored as a hash that differs between experiments.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from app.config import settings
from app.experiments.plans import Plan

TABLES = """
CREATE TABLE IF NOT EXISTS experiments (name TEXT PRIMARY KEY, fingerprint TEXT, plan TEXT, started_at REAL);
CREATE TABLE IF NOT EXISTS assignments (
    experiment TEXT, user TEXT, variant TEXT, assigned_at REAL, PRIMARY KEY (experiment, user));
CREATE TABLE IF NOT EXISTS visits (
    trace_id TEXT PRIMARY KEY, experiment TEXT, user TEXT, variant TEXT, cache_hit INTEGER, at REAL);
CREATE TABLE IF NOT EXISTS outcomes (trace_id TEXT, metric TEXT, value REAL, at REAL, PRIMARY KEY (trace_id, metric));
"""


class ExperimentStore:
    def __init__(self, path: Optional[str] = None):
        self._path = path or settings.experiments_db
        self._lock = threading.RLock()
        self._db: Optional[sqlite3.Connection] = None

    def _run(self, sql: str, *values: Any) -> List[tuple]:
        with self._lock:
            if self._db is None:  # opened on first use, so that importing the app creates no file
                self._db = sqlite3.connect(self._path, check_same_thread=False)
                self._db.executescript(TABLES)
            with self._db:
                return self._db.execute(sql, values).fetchall()

    def start(self, plan: Plan) -> None:
        """Notes the plan at its first use. After that, a changed plan needs a new name, and so a new test."""
        saved = self._run("SELECT fingerprint FROM experiments WHERE name = ?", plan.name)
        if not saved:
            self._run(
                "INSERT OR IGNORE INTO experiments VALUES (?, ?, ?, ?)",
                plan.name, plan.fingerprint, json.dumps(asdict(plan)), time.time(),
            )  # fmt: skip
        elif saved[0][0] != plan.fingerprint:
            raise ValueError(f"The plan '{plan.name}' was changed after the test had started. Use a new name.")

    def assign(self, experiment: str, user: str, variant: str) -> str:
        """The first assignment counts for good, also if the percentage changes later."""
        self._run("INSERT OR IGNORE INTO assignments VALUES (?, ?, ?, ?)", experiment, user, variant, time.time())
        return self._run("SELECT variant FROM assignments WHERE experiment = ? AND user = ?", experiment, user)[0][0]

    def record_visit(
        self, experiment: str, user: str, variant: str, trace_id: str, cache_hit: bool, outcomes: Dict[str, float]
    ) -> None:
        self._run(
            "INSERT OR IGNORE INTO visits VALUES (?, ?, ?, ?, ?, ?)",
            trace_id, experiment, user, variant, int(cache_hit), time.time(),
        )  # fmt: skip
        for metric, value in outcomes.items():
            self.record_outcome(trace_id, metric, value)

    def record_outcome(self, trace_id: str, metric: str, value: float) -> None:
        """Ignores answers that belong to no experiment. A second rating of the same answer replaces the first."""
        self._run(
            "INSERT OR REPLACE INTO outcomes SELECT trace_id, ?, ?, ? FROM visits WHERE trace_id = ?",
            metric, float(value), time.time(), trace_id,
        )  # fmt: skip

    def visits(self, experiment: str) -> List[Dict[str, Any]]:
        columns = ("trace_id", "user", "variant", "cache_hit")
        rows = self._run(f"SELECT {', '.join(columns)} FROM visits WHERE experiment = ? ORDER BY rowid", experiment)
        found = {row[0]: {**dict(zip(columns, row)), "outcomes": {}} for row in rows}
        for trace_id, metric, value in self._run(
            "SELECT o.trace_id, o.metric, o.value FROM outcomes o JOIN visits v USING (trace_id) WHERE v.experiment = ?", experiment
        ):
            found[trace_id]["outcomes"][metric] = value
        return list(found.values())

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None


experiment_store = ExperimentStore()
