"""Failure DNA: persistent, secret-redacted failure memory and verified resolution lookup."""

from __future__ import annotations

import json
import platform
import re
import sqlite3
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(sk-[A-Za-z0-9_-]{10,})"),
    re.compile(r"(AIza[A-Za-z0-9_-]{10,})"),
    re.compile(r"(ghp_[A-Za-z0-9]{10,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9._-]+)", re.IGNORECASE),
    re.compile(r"([?&](?:key|api_key|token)=)([^&\s]+)", re.IGNORECASE),
)


def redact_secrets(text: str) -> str:
    """Strip common API key/token patterns before persisting failure records."""
    cleaned = text
    for pat in _SECRET_PATTERNS:
        if pat.groups == 2:
            cleaned = pat.sub(r"\1***", cleaned)
        else:
            cleaned = pat.sub("***", cleaned)
    return cleaned


@dataclass(frozen=True)
class FailureRecord:
    """A recorded failure and optional verified resolution."""

    id: str
    operation: str
    files: list[str]
    error_message: str
    environment: str
    attempted_solution: str
    root_cause: str
    resolution: str
    verification_evidence: str
    verified: bool
    applicable: bool
    created_at: float

    def format_for_llm(self) -> str:
        status = "VERIFIED RESOLUTION" if self.verified else "UNVERIFIED FAILURE"
        parts = [f"[{self.id} | {status}] op={self.operation}"]
        if self.files:
            parts.append(f"files={', '.join(self.files)}")
        parts.append(f"error={self.error_message[:180]}")
        if self.verified and self.resolution:
            parts.append(f"resolution={self.resolution} (evidence: {self.verification_evidence})")
        return " | ".join(parts)


class FailureDNA:
    """SQLite-backed failure memory sharing ``.agent/brain.sqlite``."""

    def __init__(self, workspace_root: str | Path, db_path: str | Path | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        default_db = self.workspace_root / ".agent" / "brain.sqlite"
        self.db_path = Path(db_path).resolve() if db_path else default_db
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
                CREATE TABLE IF NOT EXISTS failure_dna (
                    id TEXT PRIMARY KEY,
                    operation TEXT NOT NULL,
                    files_json TEXT NOT NULL,
                    error_message TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    attempted_solution TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    resolution TEXT NOT NULL,
                    verification_evidence TEXT NOT NULL,
                    verified INTEGER NOT NULL,
                    applicable INTEGER NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def _env_summary(self) -> str:
        return f"python={sys.version.split()[0]} os={platform.system()}"

    def record_failure(
        self,
        *,
        operation: str,
        error_message: str,
        files: list[str] | None = None,
        attempted_solution: str = "",
        root_cause: str = "",
        resolution: str = "",
        verification_evidence: str = "",
        verified: bool = False,
    ) -> FailureRecord:
        """Record a failure. Only mark ``verified=True`` when verification evidence exists."""
        if verified and not verification_evidence.strip():
            raise ValueError("Cannot mark a failure resolution verified without verification_evidence.")

        rec = FailureRecord(
            id=f"fail_{uuid.uuid4().hex[:8]}",
            operation=redact_secrets(operation.strip()),
            files=[str(f) for f in (files or [])],
            error_message=redact_secrets(error_message.strip())[:1000],
            environment=self._env_summary(),
            attempted_solution=redact_secrets(attempted_solution.strip()),
            root_cause=redact_secrets(root_cause.strip()),
            resolution=redact_secrets(resolution.strip()),
            verification_evidence=redact_secrets(verification_evidence.strip()),
            verified=verified,
            applicable=True,
            created_at=time.time(),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO failure_dna (
                    id, operation, files_json, error_message, environment,
                    attempted_solution, root_cause, resolution, verification_evidence,
                    verified, applicable, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id,
                    rec.operation,
                    json.dumps(rec.files),
                    rec.error_message,
                    rec.environment,
                    rec.attempted_solution,
                    rec.root_cause,
                    rec.resolution,
                    rec.verification_evidence,
                    1 if rec.verified else 0,
                    1,
                    rec.created_at,
                ),
            )
        return rec

    def verify_resolution(
        self,
        failure_id: str,
        *,
        root_cause: str,
        resolution: str,
        verification_evidence: str,
    ) -> FailureRecord:
        if not verification_evidence.strip():
            raise ValueError("verification_evidence is required to verify a resolution.")
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE failure_dna
                SET root_cause = ?, resolution = ?, verification_evidence = ?, verified = 1
                WHERE id = ?
                """,
                (
                    redact_secrets(root_cause.strip()),
                    redact_secrets(resolution.strip()),
                    redact_secrets(verification_evidence.strip()),
                    failure_id,
                ),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Failure record not found: {failure_id}")
            row = conn.execute("SELECT * FROM failure_dna WHERE id = ?", (failure_id,)).fetchone()
        return self._row_to_record(row)

    def find_relevant_failures(
        self,
        *,
        query: str = "",
        files: list[str] | None = None,
        verified_only: bool = False,
        limit: int = 10,
    ) -> list[FailureRecord]:
        """Retrieve applicable past failures matching ``query`` or ``files``."""
        with self._connect() as conn:
            sql = "SELECT * FROM failure_dna WHERE applicable = 1"
            if verified_only:
                sql += " AND verified = 1"
            sql += " ORDER BY verified DESC, created_at DESC LIMIT 100"
            rows = conn.execute(sql).fetchall()

        records = [self._row_to_record(r) for r in rows]
        tokens = {t for t in re.findall(r"[A-Za-z0-9_.-]+", query.lower()) if len(t) >= 3}
        file_set = {f.lower() for f in (files or [])}

        if not tokens and not file_set:
            return records[:limit]

        scored: list[tuple[int, FailureRecord]] = []
        for rec in records:
            hay = f"{rec.operation} {rec.error_message} {rec.resolution} {' '.join(rec.files)}".lower()
            score = sum(1 for tok in tokens if tok in hay)
            if file_set and any(f.lower() in file_set for f in rec.files):
                score += 3
            if score > 0:
                scored.append((score, rec))
        scored.sort(key=lambda item: (-item[0], -int(item[1].verified), -item[1].created_at))
        return [r for _, r in scored[:limit]]

    def _row_to_record(self, r: sqlite3.Row) -> FailureRecord:
        return FailureRecord(
            id=r["id"],
            operation=r["operation"],
            files=json.loads(r["files_json"]),
            error_message=r["error_message"],
            environment=r["environment"],
            attempted_solution=r["attempted_solution"],
            root_cause=r["root_cause"],
            resolution=r["resolution"],
            verification_evidence=r["verification_evidence"],
            verified=bool(r["verified"]),
            applicable=bool(r["applicable"]),
            created_at=float(r["created_at"]),
        )
