"""Decision Archaeology: concise engineering decision history (/decisions, /why <topic>)."""

from __future__ import annotations

from agent_cli.storage.intelligence_db import DecisionRecord, IntelligenceDB


class DecisionArchaeology:
    """Stores and retrieves structured architectural/engineering decisions (no chain-of-thought)."""

    def __init__(self, db: IntelligenceDB) -> None:
        self.db = db

    def record(
        self,
        topic: str,
        decision: str,
        *,
        alternatives: list[str] | None = None,
        justification: str,
        files: list[str] | None = None,
        verification_status: str = "unverified",
    ) -> DecisionRecord:
        return self.db.record_decision(
            topic=topic,
            decision=decision,
            alternatives=alternatives,
            justification=justification,
            files=files,
            verification_status=verification_status,
        )

    def list_recent(self, limit: int = 20) -> list[DecisionRecord]:
        return self.db.list_decisions(limit=limit)

    def why(self, topic: str) -> str:
        matches = self.db.search_decisions(topic.strip())
        if not matches:
            return f"No recorded decisions found for '{topic}'."
        lines: list[str] = []
        for rec in matches[:5]:
            alts = ", ".join(rec.alternatives) if rec.alternatives else "none recorded"
            files = ", ".join(rec.files) if rec.files else "none recorded"
            lines.append(
                f"[{rec.id}] {rec.topic}: {rec.decision}\n"
                f"  Alternatives: {alts}\n"
                f"  Justification: {rec.justification}\n"
                f"  Files: {files}  │  Verification: {rec.verification_status}"
            )
        return "\n\n".join(lines)
