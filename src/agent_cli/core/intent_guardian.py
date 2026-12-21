"""Intent Guardian: persistent project objectives, constraints, provenance, and conflict detection."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

RequirementCategory = Literal[
    "objective",
    "constraint",
    "budget",
    "tech_pref",
    "rejected",
    "acceptance",
    "decision",
]

Provenance = Literal["user_confirmed", "inferred"]
Priority = Literal["must", "should", "may"]
RequirementStatus = Literal["active", "satisfied", "violated", "superseded"]


@dataclass
class RequirementRecord:
    """A single tracked project intent/constraint with provenance and evidence."""

    id: str
    statement: str
    category: RequirementCategory
    provenance: Provenance
    source: str
    created_at: float
    priority: Priority = "must"
    status: RequirementStatus = "active"
    evidence: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class IntentConflict:
    """Detected conflict between a new user request and a confirmed requirement."""

    requirement_id: str
    requirement_statement: str
    category: RequirementCategory
    reason: str


_CONFLICT_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...], str], ...] = (
    (
        "zero-cost / free constraint vs paid request",
        ("free", "zero cost", "zero-cost", "no paid", "completely free", "no cost"),
        ("paid", "paid api", "paid cloud", "billing", "subscription", "credit card"),
        "Active requirement mandates zero-cost / free operation, but the request asks for a paid service.",
    ),
    (
        "offline-only constraint vs remote/cloud request",
        ("offline", "no internet", "air-gapped", "local only", "local-only"),
        ("remote api", "cloud api", "external api", "upload to cloud", "send to server"),
        "Active requirement mandates offline/local-only operation, but the request asks for a remote/cloud call.",
    ),
    (
        "no-new-dependencies constraint vs install request",
        ("no new dependencies", "no external dependencies", "stdlib only"),
        ("pip install", "npm install", "install package", "add dependency"),
        "Active requirement restricts adding external dependencies.",
    ),
)

_EXPLICIT_INTENT_PATTERNS: tuple[tuple[re.Pattern[str], RequirementCategory, Provenance], ...] = (
    (
        re.compile(r"(?:remember|note)\s+that\s+(.+)", re.IGNORECASE),
        "constraint",
        "user_confirmed",
    ),
    (
        re.compile(r"^constraint:\s*(.+)", re.IGNORECASE),
        "constraint",
        "user_confirmed",
    ),
    (
        re.compile(r"^decision:\s*(.+)", re.IGNORECASE),
        "decision",
        "user_confirmed",
    ),
    (
        re.compile(r"(?:never|do not|don't)\s+use\s+(.+)", re.IGNORECASE),
        "rejected",
        "user_confirmed",
    ),
)


class IntentGuardian:
    """Versioned, recoverable store for project intent and conflict detection."""

    SCHEMA_VERSION = 1

    def __init__(self, workspace_root: str | Path, store_path: str | Path | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.store_path = (
            Path(store_path).resolve()
            if store_path
            else self.workspace_root / ".agent" / "intent.json"
        )
        self.store_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_all(self) -> list[RequirementRecord]:
        if not self.store_path.is_file():
            return []
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            items = raw.get("requirements") if isinstance(raw, dict) else []
            return [RequirementRecord(**item) for item in items if isinstance(item, dict)]
        except Exception:
            return []

    def _save_all(self, records: list[RequirementRecord]) -> None:
        payload = {
            "version": self.SCHEMA_VERSION,
            "requirements": [asdict(r) for r in records],
        }
        self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_requirements(
        self,
        *,
        status: RequirementStatus | None = None,
        confirmed_only: bool = False,
    ) -> list[RequirementRecord]:
        items = self._load_all()
        if status is not None:
            items = [r for r in items if r.status == status]
        if confirmed_only:
            items = [r for r in items if r.provenance == "user_confirmed"]
        return items

    def add_requirement(
        self,
        statement: str,
        *,
        category: RequirementCategory = "constraint",
        provenance: Provenance = "user_confirmed",
        source: str = "user",
        priority: Priority = "must",
    ) -> RequirementRecord:
        cleaned = " ".join(statement.strip().split())
        if not cleaned:
            raise ValueError("Requirement statement cannot be empty.")

        records = self._load_all()
        for existing in records:
            if existing.statement.lower() == cleaned.lower() and existing.status == "active":
                return existing

        next_num = len(records) + 1
        rec = RequirementRecord(
            id=f"REQ-{next_num:03d}",
            statement=cleaned,
            category=category,
            provenance=provenance,
            source=source,
            created_at=time.time(),
            priority=priority,
            status="active",
        )
        records.append(rec)
        self._save_all(records)
        return rec

    def update_status(
        self,
        req_id: str,
        status: RequirementStatus,
        *,
        evidence: str | None = None,
    ) -> RequirementRecord:
        records = self._load_all()
        for rec in records:
            if rec.id == req_id:
                rec.status = status
                if evidence and evidence not in rec.evidence:
                    rec.evidence.append(evidence)
                self._save_all(records)
                return rec
        raise KeyError(f"Requirement not found: {req_id}")

    def capture_explicit_intent(self, user_message: str) -> list[RequirementRecord]:
        """Extract explicit user-confirmed constraints/decisions from natural language."""
        added: list[RequirementRecord] = []
        for line in user_message.splitlines():
            stripped = line.strip()
            for pattern, cat, prov in _EXPLICIT_INTENT_PATTERNS:
                m = pattern.search(stripped)
                if m:
                    stmt = m.group(1).strip().rstrip(".")
                    if stmt:
                        added.append(
                            self.add_requirement(
                                stmt,
                                category=cat,
                                provenance=prov,
                                source="natural_language",
                            )
                        )
                    break
        return added

    def check_conflicts(self, user_message: str) -> list[IntentConflict]:
        """Check ``user_message`` against active ``user_confirmed`` requirements only."""
        msg_lower = user_message.lower()
        confirmed_active = self.list_requirements(status="active", confirmed_only=True)
        conflicts: list[IntentConflict] = []

        for req in confirmed_active:
            stmt_lower = req.statement.lower()
            for _label, req_markers, msg_markers, explanation in _CONFLICT_RULES:
                if any(m in stmt_lower for m in req_markers) and any(m in msg_lower for m in msg_markers):
                    conflicts.append(
                        IntentConflict(
                            requirement_id=req.id,
                            requirement_statement=req.statement,
                            category=req.category,
                            reason=explanation,
                        )
                    )
                    break

            if req.category == "rejected":
                # Extract rejected token(s) like "never use X"
                rejected_phrase = stmt_lower.strip()
                if rejected_phrase and rejected_phrase in msg_lower and "remember" not in msg_lower:
                    conflicts.append(
                        IntentConflict(
                            requirement_id=req.id,
                            requirement_statement=req.statement,
                            category=req.category,
                            reason=f"Request references previously rejected approach: '{req.statement}'.",
                        )
                    )

        return conflicts

    def render_pinned_intent(self, *, max_items: int = 10) -> str:
        confirmed = self.list_requirements(status="active", confirmed_only=True)[:max_items]
        if not confirmed:
            return ""
        lines = ["<confirmed_intent>"]
        for r in confirmed:
            lines.append(f"- [{r.id} | {r.category}] {r.statement}")
        lines.append("</confirmed_intent>")
        return "\n".join(lines)
