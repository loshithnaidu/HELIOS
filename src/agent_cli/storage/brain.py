"""Persistent local SQLite project brain for architecture, decisions, errors, and solutions."""

from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

BrainCategory = Literal[
    "architecture",
    "convention",
    "decision",
    "task_history",
    "known_error",
    "solution",
]

ALL_BRAIN_CATEGORIES: tuple[BrainCategory, ...] = (
    "architecture",
    "convention",
    "decision",
    "task_history",
    "known_error",
    "solution",
)


@dataclass(frozen=True)
class BrainEntry:
    """A single persisted project-brain record."""

    id: str
    category: BrainCategory
    title: str
    content: str
    created_at: float


class ProjectBrain:
    """Local SQLite store for long-lived project knowledge with explicit inspect & delete."""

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
                CREATE TABLE IF NOT EXISTS brain_entries (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_brain_cat ON brain_entries(category)"
            )

    def add(self, category: BrainCategory, title: str, content: str) -> BrainEntry:
        entry = BrainEntry(
            id=f"mem_{uuid.uuid4().hex[:8]}",
            category=category,
            title=title.strip(),
            content=content.strip(),
            created_at=time.time(),
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO brain_entries(id, category, title, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (entry.id, entry.category, entry.title, entry.content, entry.created_at),
            )
        return entry

    def list_entries(
        self, category: BrainCategory | None = None, *, limit: int = 50
    ) -> list[BrainEntry]:
        with self._connect() as conn:
            if category is not None:
                rows = conn.execute(
                    "SELECT * FROM brain_entries WHERE category = ? ORDER BY created_at DESC LIMIT ?",
                    (category, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM brain_entries ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            BrainEntry(
                id=r["id"],
                category=r["category"],
                title=r["title"],
                content=r["content"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def search(self, query: str, *, limit: int = 20) -> list[BrainEntry]:
        like = f"%{query.strip()}%"
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM brain_entries WHERE title LIKE ? OR content LIKE ? "
                "ORDER BY created_at DESC LIMIT ?",
                (like, like, limit),
            ).fetchall()
        return [
            BrainEntry(
                id=r["id"],
                category=r["category"],
                title=r["title"],
                content=r["content"],
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def delete(self, entry_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM brain_entries WHERE id = ?", (entry_id,))
            return cur.rowcount > 0

    def clear(self, category: BrainCategory | None = None) -> int:
        with self._connect() as conn:
            if category is not None:
                cur = conn.execute("DELETE FROM brain_entries WHERE category = ?", (category,))
            else:
                cur = conn.execute("DELETE FROM brain_entries")
            return cur.rowcount

    def render_context(self, *, limit: int = 10) -> str:
        entries = self.list_entries(limit=limit)
        if not entries:
            return ""
        lines = ["<project_brain>"]
        for e in entries:
            lines.append(f"- [{e.category}] {e.title}: {e.content[:180]}")
        lines.append("</project_brain>")
        return "\n".join(lines)
