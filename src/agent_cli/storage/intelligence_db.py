"""Per-repository SQLite store for task outcomes and engineering decision records."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TaskOutcome:
    id: str
    task_type: str
    provider_id: str
    model_id: str
    strategy: str
    completed: bool
    tests_passed: bool | None
    retries: int
    tokens_used: int
    duration_ms: float
    user_feedback: float | None
    created_at: float


@dataclass(frozen=True)
class DecisionRecord:
    id: str
    topic: str
    decision: str
    alternatives: list[str]
    justification: str
    files: list[str]
    verification_status: str
    created_at: float


class IntelligenceDB:
    """Isolated per-repository SQLite database under .agent/intelligence.sqlite."""

    SCHEMA_VERSION = 1

    def __init__(self, workspace_root: str | Path, db_path: str | Path | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.db_path = (
            Path(db_path).resolve()
            if db_path
            else self.workspace_root / ".agent" / "intelligence.sqlite"
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_outcomes (
                    id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    provider_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    completed INTEGER NOT NULL,
                    tests_passed INTEGER,
                    retries INTEGER NOT NULL DEFAULT 0,
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    user_feedback REAL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decision_records (
                    id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    alternatives_json TEXT NOT NULL,
                    justification TEXT NOT NULL,
                    files_json TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hic_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT OR REPLACE INTO hic_meta (key, value) VALUES ('schema_version', ?)",
                (str(self.SCHEMA_VERSION),),
            )

    def record_outcome(
        self,
        *,
        task_type: str,
        provider_id: str,
        model_id: str,
        strategy: str = "default",
        completed: bool,
        tests_passed: bool | None = None,
        retries: int = 0,
        tokens_used: int = 0,
        duration_ms: float = 0.0,
        user_feedback: float | None = None,
    ) -> TaskOutcome:
        oid = f"out_{uuid.uuid4().hex[:10]}"
        now = time.time()
        tp = None if tests_passed is None else (1 if tests_passed else 0)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO task_outcomes (
                    id, task_type, provider_id, model_id, strategy, completed,
                    tests_passed, retries, tokens_used, duration_ms, user_feedback, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    oid,
                    task_type,
                    provider_id,
                    model_id,
                    strategy,
                    1 if completed else 0,
                    tp,
                    max(0, retries),
                    max(0, tokens_used),
                    max(0.0, duration_ms),
                    user_feedback,
                    now,
                ),
            )
        return TaskOutcome(
            id=oid,
            task_type=task_type,
            provider_id=provider_id,
            model_id=model_id,
            strategy=strategy,
            completed=completed,
            tests_passed=tests_passed,
            retries=retries,
            tokens_used=tokens_used,
            duration_ms=duration_ms,
            user_feedback=user_feedback,
            created_at=now,
        )

    def update_feedback(self, outcome_id: str, feedback: float) -> bool:
        clamped = max(-1.0, min(1.0, feedback))
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE task_outcomes SET user_feedback = ? WHERE id = ?",
                (clamped, outcome_id),
            )
            return cur.rowcount > 0

    def list_outcomes(self, *, task_type: str | None = None, limit: int = 200) -> list[TaskOutcome]:
        sql = "SELECT * FROM task_outcomes"
        params: list[Any] = []
        if task_type:
            sql += " WHERE task_type = ?"
            params.append(task_type)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            TaskOutcome(
                id=r["id"],
                task_type=r["task_type"],
                provider_id=r["provider_id"],
                model_id=r["model_id"],
                strategy=r["strategy"],
                completed=bool(r["completed"]),
                tests_passed=None if r["tests_passed"] is None else bool(r["tests_passed"]),
                retries=int(r["retries"]),
                tokens_used=int(r["tokens_used"]),
                duration_ms=float(r["duration_ms"]),
                user_feedback=r["user_feedback"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def clear_outcomes(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM task_outcomes")

    def record_decision(
        self,
        *,
        topic: str,
        decision: str,
        alternatives: list[str] | None = None,
        justification: str,
        files: list[str] | None = None,
        verification_status: str = "unverified",
    ) -> DecisionRecord:
        did = f"dec_{uuid.uuid4().hex[:8]}"
        now = time.time()
        alts = list(alternatives or [])
        flist = list(files or [])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO decision_records (
                    id, topic, decision, alternatives_json, justification,
                    files_json, verification_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did,
                    topic,
                    decision,
                    json.dumps(alts),
                    justification,
                    json.dumps(flist),
                    verification_status,
                    now,
                ),
            )
        return DecisionRecord(
            id=did,
            topic=topic,
            decision=decision,
            alternatives=alts,
            justification=justification,
            files=flist,
            verification_status=verification_status,
            created_at=now,
        )

    def list_decisions(self, *, limit: int = 50) -> list[DecisionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM decision_records ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            DecisionRecord(
                id=r["id"],
                topic=r["topic"],
                decision=r["decision"],
                alternatives=json.loads(r["alternatives_json"]),
                justification=r["justification"],
                files=json.loads(r["files_json"]),
                verification_status=r["verification_status"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def search_decisions(self, topic_query: str) -> list[DecisionRecord]:
        needle = f"%{topic_query.lower()}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM decision_records
                WHERE lower(topic) LIKE ? OR lower(decision) LIKE ? OR lower(justification) LIKE ?
                ORDER BY created_at DESC LIMIT 20
                """,
                (needle, needle, needle),
            ).fetchall()
        return [
            DecisionRecord(
                id=r["id"],
                topic=r["topic"],
                decision=r["decision"],
                alternatives=json.loads(r["alternatives_json"]),
                justification=r["justification"],
                files=json.loads(r["files_json"]),
                verification_status=r["verification_status"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]
