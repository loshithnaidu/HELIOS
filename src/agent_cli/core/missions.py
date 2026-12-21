"""Goal-Based Autonomous Mission Engine with persistent pause/resume/cancel lifecycle."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

MissionPhase = Literal["active", "paused", "cancelled", "completed"]


@dataclass
class MissionStep:
    id: str
    title: str
    status: Literal["pending", "in_progress", "done", "blocked"] = "pending"
    depends_on: list[str] = field(default_factory=list)


@dataclass
class MissionRecord:
    mission_id: str
    goal: str
    status: MissionPhase = "active"
    steps: list[MissionStep] = field(default_factory=list)
    max_iterations: int = 10
    iterations_used: int = 0
    max_tokens: int = 100_000
    tokens_used: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class MissionEngine:
    """Persists and manages goal-based autonomous missions under .agent/missions.json."""

    def __init__(self, workspace_root: str | Path, path: str | Path | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.path = Path(path).resolve() if path else self.workspace_root / ".agent" / "missions.json"

    def _load_all(self) -> dict[str, dict]:
        if not self.path.is_file():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_all(self, data: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def create(self, goal: str, *, max_iterations: int = 10, max_tokens: int = 100_000) -> MissionRecord:
        mid = f"msn_{uuid.uuid4().hex[:8]}"
        rec = MissionRecord(
            mission_id=mid,
            goal=goal,
            steps=[
                MissionStep("s1", "Inspect repository context"),
                MissionStep("s2", "Plan implementation & dependencies", depends_on=["s1"]),
                MissionStep("s3", "Execute approved changes", depends_on=["s2"]),
                MissionStep("s4", "Verify results and report", depends_on=["s3"]),
            ],
            max_iterations=max_iterations,
            max_tokens=max_tokens,
        )
        all_data = self._load_all()
        all_data["active_id"] = mid
        all_data[mid] = asdict(rec)
        self._save_all(all_data)
        return rec

    def get_active(self) -> MissionRecord | None:
        data = self._load_all()
        aid = data.get("active_id")
        if not aid or aid not in data:
            return None
        raw = data[aid]
        steps = [MissionStep(**s) for s in raw.get("steps") or []]
        return MissionRecord(**{**raw, "steps": steps})

    def set_status(self, status: MissionPhase) -> MissionRecord | None:
        data = self._load_all()
        aid = data.get("active_id")
        if not aid or aid not in data:
            return None
        data[aid]["status"] = status
        data[aid]["updated_at"] = time.time()
        self._save_all(data)
        return self.get_active()

    def format_status(self) -> str:
        rec = self.get_active()
        if rec is None:
            return "No active mission. Start one with: /mission <goal>"
        lines = [
            f"Mission {rec.mission_id} [{rec.status.upper()}]: {rec.goal}",
            f"Iterations: {rec.iterations_used}/{rec.max_iterations}  │  Tokens: {rec.tokens_used}/{rec.max_tokens}",
        ]
        for s in rec.steps:
            icon = "✓" if s.status == "done" else ("◌" if s.status == "in_progress" else ("!" if s.status == "blocked" else "○"))
            lines.append(f"  {icon} {s.id}: {s.title}")
        return "\n".join(lines)
