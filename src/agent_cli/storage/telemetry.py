"""JSONL telemetry logger and headless replay/eval harness."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TraceRecord:
    """Single JSONL trace entry for replay and benchmarking."""

    timestamp: float
    session_id: str
    event_type: str
    turn: int
    data: dict[str, Any]


@dataclass(frozen=True)
class ReplaySummary:
    """Aggregated metrics computed from a JSONL trace file."""

    session_id: str
    total_events: int
    turns: int
    tool_calls: int
    tool_errors: int
    checkpoints: int
    final_status: str


class TelemetryLogger:
    """Appends structured JSONL trace events to ``.agent/traces/<session>.jsonl``."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        session_id: str | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.session_id = session_id or f"trace_{uuid.uuid4().hex[:8]}"
        self.traces_dir = self.workspace_root / ".agent" / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.traces_dir / f"{self.session_id}.jsonl"

    def log(self, event_type: str, turn: int, data: dict[str, Any] | None = None) -> None:
        record = TraceRecord(
            timestamp=time.time(),
            session_id=self.session_id,
            event_type=event_type,
            turn=turn,
            data=data or {},
        )
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), default=str) + "\n")


def load_trace(trace_path: str | Path) -> list[TraceRecord]:
    """Load all ``TraceRecord`` items from a JSONL file."""
    path = Path(trace_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Trace file not found: {path}")
    records: list[TraceRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        records.append(TraceRecord(**raw))
    return records


def summarize_trace(trace_path: str | Path) -> ReplaySummary:
    """Compute replay/eval metrics from a recorded JSONL trace."""
    records = load_trace(trace_path)
    session_id = records[0].session_id if records else Path(trace_path).stem
    turns = max((r.turn for r in records), default=0)
    tool_calls = sum(1 for r in records if r.event_type == "tool_call")
    tool_errors = sum(1 for r in records if r.event_type == "tool_result" and r.data.get("is_error"))
    checkpoints = sum(1 for r in records if r.event_type == "checkpoint_created")

    final_status = "unknown"
    for r in reversed(records):
        if r.event_type in ("done", "needs_user", "budget_exceeded", "error"):
            final_status = r.event_type
            break

    return ReplaySummary(
        session_id=session_id,
        total_events=len(records),
        turns=turns,
        tool_calls=tool_calls,
        tool_errors=tool_errors,
        checkpoints=checkpoints,
        final_status=final_status,
    )
