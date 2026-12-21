"""Human Intent Debugger: Requirement -> Implementation -> Test -> Evidence -> Verdict."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from agent_cli.core.energy import AgentEnergyManager
from agent_cli.core.intent_guardian import IntentGuardian, RequirementRecord
from agent_cli.core.project_dna import ProjectDNA

VerdictStatus = Literal[
    "SATISFIED",
    "PARTIALLY_SATISFIED",
    "NOT_SATISFIED",
    "UNKNOWN",
]


@dataclass(frozen=True)
class RequirementVerdict:
    """Structured traceability verdict for a single confirmed requirement."""

    requirement_id: str
    statement: str
    status: VerdictStatus
    relevant_files: list[str]
    evidence_references: list[str]
    explanation: str
    confidence_limitations: str = ""


@dataclass(frozen=True)
class IntentDebugReport:
    """Aggregated requirement verification report for a task."""

    verdicts: list[RequirementVerdict] = field(default_factory=list)

    @property
    def satisfied_count(self) -> int:
        return sum(1 for v in self.verdicts if v.status == "SATISFIED")

    @property
    def unfinished(self) -> list[RequirementVerdict]:
        return [v for v in self.verdicts if v.status != "SATISFIED"]

    @property
    def has_violation(self) -> bool:
        return any(v.status == "NOT_SATISFIED" for v in self.verdicts)

    def format_summary(self) -> str:
        if not self.verdicts:
            return "No confirmed project requirements to verify."
        lines = [
            f"Intent Verification ({self.satisfied_count}/{len(self.verdicts)} satisfied):"
        ]
        for v in self.verdicts:
            lines.append(f"- [{v.requirement_id}] {v.status}: {v.statement} — {v.explanation}")
        return "\n".join(lines)

    def format_unfinished(self) -> str:
        items = self.unfinished
        if not items:
            return "All confirmed requirements are SATISFIED."
        lines = ["Unfinished / Unverified Requirements:"]
        for v in items:
            lines.append(
                f"- [{v.requirement_id}] {v.status}: {v.statement}\n"
                f"  Explanation: {v.explanation}\n"
                f"  Limitation: {v.confidence_limitations or 'None'}"
            )
        return "\n".join(lines)


_REMOTE_URL_RE = re.compile(r"https?://(?!(?:localhost|127\.0\.0\.1|0\.0\.0\.0)\b)[A-Za-z0-9.-]+")


class HumanIntentDebugger:
    """Verifies whether implementation & test evidence actually satisfy confirmed requirements."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        intent_guardian: IntentGuardian | None = None,
        project_dna: ProjectDNA | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.intent_guardian = intent_guardian or IntentGuardian(self.workspace_root)
        self.project_dna = project_dna or ProjectDNA(self.workspace_root)

    def verify(
        self,
        *,
        files_touched: list[str],
        open_errors: list[str],
        tests_passed: bool,
        tests_ran: bool,
        energy: AgentEnergyManager | None = None,
    ) -> IntentDebugReport:
        confirmed = self.intent_guardian.list_requirements(status="active", confirmed_only=True)
        if not confirmed:
            return IntentDebugReport(verdicts=[])

        dna_modules = {m.rel_path: m for m in self.project_dna.get_observed_modules()}
        verdicts: list[RequirementVerdict] = []

        for req in confirmed:
            verdict = self._evaluate_requirement(
                req,
                files_touched=files_touched,
                open_errors=open_errors,
                tests_passed=tests_passed,
                tests_ran=tests_ran,
                energy=energy,
                dna_modules=dna_modules,
            )
            verdicts.append(verdict)
            if verdict.status == "SATISFIED" and verdict.evidence_references:
                self.intent_guardian.update_status(
                    req.id, "satisfied", evidence=verdict.evidence_references[0]
                )

        return IntentDebugReport(verdicts=verdicts)

    def _read_touched_contents(self, files_touched: list[str]) -> dict[str, str]:
        contents: dict[str, str] = {}
        for rel in files_touched:
            p = (self.workspace_root / rel).resolve()
            if p.is_file():
                contents[rel] = p.read_text(encoding="utf-8", errors="replace")
        return contents

    def _evaluate_requirement(
        self,
        req: RequirementRecord,
        *,
        files_touched: list[str],
        open_errors: list[str],
        tests_passed: bool,
        tests_ran: bool,
        energy: AgentEnergyManager | None,
        dna_modules: dict[str, object],
    ) -> RequirementVerdict:
        stmt = req.statement.lower()
        touched_texts = self._read_touched_contents(files_touched)
        relevant = [f for f in files_touched if f in dna_modules or (self.workspace_root / f).exists()]

        # 1. Offline / local-only check (passing tests alone does NOT satisfy this!)
        if any(k in stmt for k in ("offline", "local only", "local-only", "no internet", "air-gapped")):
            remote_hits: list[str] = []
            for rel, text in touched_texts.items():
                for idx, line in enumerate(text.splitlines(), start=1):
                    if _REMOTE_URL_RE.search(line):
                        remote_hits.append(f"{rel}:{idx}")
            if remote_hits:
                return RequirementVerdict(
                    requirement_id=req.id,
                    statement=req.statement,
                    status="NOT_SATISFIED",
                    relevant_files=relevant,
                    evidence_references=remote_hits,
                    explanation=f"Detected remote URL call(s) in {', '.join(remote_hits)} despite offline requirement.",
                    confidence_limitations="Static URL scan of modified files.",
                )
            if files_touched:
                return RequirementVerdict(
                    requirement_id=req.id,
                    statement=req.statement,
                    status="SATISFIED",
                    relevant_files=relevant,
                    evidence_references=[f"static_scan:{f}" for f in relevant],
                    explanation="No remote HTTP/HTTPS endpoints detected in modified files.",
                    confidence_limitations="Static scan only; dynamic runtime network calls not intercepted.",
                )

        # 2. Free / zero-cost check
        if any(k in stmt for k in ("free", "zero cost", "zero-cost", "no paid")):
            if energy is not None and energy.known_cost_usd > 0.0:
                return RequirementVerdict(
                    requirement_id=req.id,
                    statement=req.statement,
                    status="NOT_SATISFIED",
                    relevant_files=relevant,
                    evidence_references=[f"energy_cost:${energy.known_cost_usd:.4f}"],
                    explanation=f"Task incurred ${energy.known_cost_usd:.4f} in paid inference.",
                    confidence_limitations="Based on reported model pricing.",
                )
            if energy is not None and energy.unknown_pricing_calls > 0:
                return RequirementVerdict(
                    requirement_id=req.id,
                    statement=req.statement,
                    status="PARTIALLY_SATISFIED",
                    relevant_files=relevant,
                    evidence_references=[f"unknown_pricing_calls:{energy.unknown_pricing_calls}"],
                    explanation="No known cost incurred, but some model calls had unknown pricing.",
                    confidence_limitations="Cannot confirm zero cost when provider pricing is unknown.",
                )
            return RequirementVerdict(
                requirement_id=req.id,
                statement=req.statement,
                status="SATISFIED",
                relevant_files=relevant,
                evidence_references=["energy_cost:$0.0000"],
                explanation="Zero known paid inference used.",
                confidence_limitations="Applies to tracked model calls in this task.",
            )

        # 3. Rejected approach check
        if req.category == "rejected":
            hits = [rel for rel, text in touched_texts.items() if stmt in text.lower()]
            if hits:
                return RequirementVerdict(
                    requirement_id=req.id,
                    statement=req.statement,
                    status="NOT_SATISFIED",
                    relevant_files=hits,
                    evidence_references=[f"text_match:{h}" for h in hits],
                    explanation=f"Rejected approach '{req.statement}' appears in {', '.join(hits)}.",
                )

        # 4. General requirement: requires actual implementation + test/verification evidence
        if open_errors:
            return RequirementVerdict(
                requirement_id=req.id,
                statement=req.statement,
                status="PARTIALLY_SATISFIED",
                relevant_files=relevant,
                evidence_references=open_errors[:3],
                explanation="Implementation has unresolved syntax/lint or runtime errors.",
                confidence_limitations="Open errors prevent full satisfaction.",
            )

        if files_touched and tests_ran and tests_passed:
            return RequirementVerdict(
                requirement_id=req.id,
                statement=req.statement,
                status="SATISFIED",
                relevant_files=relevant,
                evidence_references=["tests_passed", *[f"edited:{f}" for f in relevant[:3]]],
                explanation="Changes implemented and verified by passing test execution.",
                confidence_limitations="Test coverage reflects executed tests only, not exhaustive formal proof.",
            )

        if files_touched and not tests_ran:
            return RequirementVerdict(
                requirement_id=req.id,
                statement=req.statement,
                status="UNKNOWN",
                relevant_files=relevant,
                evidence_references=[f"edited:{f}" for f in relevant[:3]],
                explanation="Files were modified, but no test suite was executed to verify this requirement.",
                confidence_limitations="Insufficient runtime test evidence.",
            )

        return RequirementVerdict(
            requirement_id=req.id,
            statement=req.statement,
            status="UNKNOWN",
            relevant_files=relevant,
            evidence_references=[],
            explanation="Insufficient observable evidence to verify requirement satisfaction.",
            confidence_limitations="No matching file edits or test runs observed.",
        )
