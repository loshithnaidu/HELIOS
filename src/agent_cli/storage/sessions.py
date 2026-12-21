"""Persistent SQLite session store for saving and resuming agent runs."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from agent_cli.core.guardrails import BudgetGuard
from agent_cli.core.memory import ChatMessage, WorkingMemory, WorkingState


@dataclass(frozen=True)
class SessionSummary:
    """Metadata summary for a saved session."""

    session_id: str
    goal: str
    updated_at: float
    total_tokens: int
    cost_usd: float


class SessionStore:
    """SQLite-backed store for ``WorkingMemory`` and ``BudgetGuard`` state."""

    def __init__(self, workspace_root: str | Path, db_path: str | Path | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        default_db = self.workspace_root / ".agent" / "sessions.sqlite"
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
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    history_json TEXT NOT NULL,
                    compacted_summary TEXT NOT NULL,
                    current_turn INTEGER NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def save(
        self,
        memory: WorkingMemory,
        budget: BudgetGuard,
        *,
        session_id: str | None = None,
    ) -> str:
        """Persist ``memory`` and ``budget`` and return the session ID."""
        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        state_json = memory.state.model_dump_json()
        history_json = json.dumps([m.model_dump() for m in memory.history])
        now = time.time()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    session_id, goal, state_json, history_json, compacted_summary,
                    current_turn, input_tokens, output_tokens, cost_usd, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    memory.state.goal,
                    state_json,
                    history_json,
                    memory._compacted_summary,
                    memory.current_turn,
                    budget.input_tokens,
                    budget.output_tokens,
                    budget.total_cost_usd,
                    now,
                ),
            )
        return sid

    def load(
        self,
        session_id: str,
        *,
        max_tokens: int | None = None,
        max_cost_usd: float | None = None,
    ) -> tuple[WorkingMemory, BudgetGuard]:
        """Restore ``WorkingMemory`` and ``BudgetGuard`` for ``session_id``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Session not found: {session_id}")

        memory = WorkingMemory()
        memory.state = WorkingState.model_validate_json(row["state_json"])
        memory.history = [ChatMessage(**item) for item in json.loads(row["history_json"])]
        memory._compacted_summary = row["compacted_summary"]
        memory.current_turn = int(row["current_turn"])

        budget = BudgetGuard(
            max_tokens=max_tokens,
            max_cost_usd=max_cost_usd,
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            total_cost_usd=float(row["cost_usd"]),
        )
        return memory, budget

    def list_sessions(self, limit: int = 20) -> list[SessionSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id, goal, updated_at, (input_tokens + output_tokens) AS total_tokens, cost_usd "
                "FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            SessionSummary(
                session_id=r["session_id"],
                goal=r["goal"],
                updated_at=float(r["updated_at"]),
                total_tokens=int(r["total_tokens"]),
                cost_usd=float(r["cost_usd"]),
            )
            for r in rows
        ]
