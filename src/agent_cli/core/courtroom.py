"""Agent Courtroom: evidence-driven Builder / Critic / EvidenceReviewer / Judge review."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Literal

from agent_cli.core.intent_debugger import IntentDebugReport

CourtroomVerdict = Literal[
    "ACCEPTED",
    "NEEDS_REVISION",
    "BLOCKED",
    "INSUFFICIENT_EVIDENCE",
]


@dataclass(frozen=True)
class CourtroomEvidence:
    """Observable execution evidence gathered during a task."""

    files_touched: list[str]
    open_errors: list[str]
    edit_verifications_ok: int
    tests_ran: bool
    tests_passed: bool
    shell_failures: int
    intent_report: IntentDebugReport


@dataclass(frozen=True)
class CourtroomResult:
    """Structured verdict emitted by the Judge."""

    verdict: CourtroomVerdict
    review_mode: Literal["lightweight", "full"]
    critic_findings: list[str] = field(default_factory=list)
    evidence_summary: list[str] = field(default_factory=list)
    unresolved_issues: list[str] = field(default_factory=list)
    reason: str = ""

    def format_report(self) -> str:
        lines = [f"Courtroom verdict: {self.verdict} (mode={self.review_mode})"]
        if self.reason:
            lines.append(f"Reason: {self.reason}")
        if self.critic_findings:
            lines.append("Critic findings:")
            lines.extend(f"  - {f}" for f in self.critic_findings)
        if self.unresolved_issues:
            lines.append("Unresolved issues:")
            lines.extend(f"  - {u}" for u in self.unresolved_issues)
        if self.evidence_summary:
            lines.append("Evidence:")
            lines.extend(f"  - {e}" for e in self.evidence_summary)
        return "\n".join(lines)


OptionalCriticFn = Callable[[CourtroomEvidence], Awaitable[list[str]]]


class AgentCourtroom:
    """Evidence-driven review using deterministic checks first and bounded LLM critique if needed."""

    def __init__(
        self,
        *,
        max_revisions: int = 2,
        review_timeout_seconds: float = 15.0,
        optional_critic: OptionalCriticFn | None = None,
    ) -> None:
        self.max_revisions = max_revisions
        self.review_timeout_seconds = review_timeout_seconds
        self.optional_critic = optional_critic

    async def review(
        self,
        evidence: CourtroomEvidence,
        *,
        is_plan_only: bool = False,
    ) -> CourtroomResult:
        """Evaluate ``evidence`` and issue a Judge verdict. Never accepts on Builder say-so."""
        try:
            return await asyncio.wait_for(
                self._run_review(evidence, is_plan_only=is_plan_only),
                timeout=self.review_timeout_seconds,
            )
        except asyncio.TimeoutError:
            return CourtroomResult(
                verdict="INSUFFICIENT_EVIDENCE",
                review_mode="full",
                unresolved_issues=["Review timed out before verification could finish."],
                reason="Courtroom review timed out.",
            )

    async def _run_review(
        self,
        evidence: CourtroomEvidence,
        *,
        is_plan_only: bool,
    ) -> CourtroomResult:
        is_substantial = len(evidence.files_touched) >= 2
        review_mode: Literal["lightweight", "full"] = "full" if is_substantial else "lightweight"

        critic_findings: list[str] = []
        unresolved: list[str] = []
        ev_summary: list[str] = [
            f"files_touched={len(evidence.files_touched)}",
            f"edit_verifications_ok={evidence.edit_verifications_ok}",
            f"tests_ran={evidence.tests_ran} tests_passed={evidence.tests_passed}",
        ]

        # 1. Evidence Reviewer: check hard errors & requirement violations
        if evidence.open_errors:
            unresolved.extend(evidence.open_errors)
            critic_findings.append(f"{len(evidence.open_errors)} unresolved syntax/lint error(s) remain.")

        if evidence.intent_report.has_violation:
            for v in evidence.intent_report.verdicts:
                if v.status == "NOT_SATISFIED":
                    unresolved.append(f"[{v.requirement_id}] {v.explanation}")
            return CourtroomResult(
                verdict="BLOCKED",
                review_mode=review_mode,
                critic_findings=critic_findings or ["Confirmed requirement violated."],
                evidence_summary=ev_summary,
                unresolved_issues=unresolved,
                reason="One or more confirmed requirements are NOT_SATISFIED.",
            )

        if evidence.tests_ran and not evidence.tests_passed:
            critic_findings.append("Executed test/shell command failed.")
            unresolved.append("Failing test/command output must be resolved.")

        if unresolved:
            return CourtroomResult(
                verdict="NEEDS_REVISION",
                review_mode=review_mode,
                critic_findings=critic_findings,
                evidence_summary=ev_summary,
                unresolved_issues=unresolved,
                reason="Deterministic checks found unresolved errors or failing tests.",
            )

        # 2. Check evidence sufficiency for mutated code
        if not is_plan_only and evidence.files_touched:
            if is_substantial and not evidence.tests_ran:
                return CourtroomResult(
                    verdict="INSUFFICIENT_EVIDENCE",
                    review_mode="full",
                    critic_findings=["Multi-file changes were made without running tests."],
                    evidence_summary=ev_summary,
                    unresolved_issues=["No test suite execution observed for substantial change."],
                    reason="Multi-file edit requires test execution evidence.",
                )
            if evidence.edit_verifications_ok == 0 and not evidence.tests_ran:
                return CourtroomResult(
                    verdict="INSUFFICIENT_EVIDENCE",
                    review_mode=review_mode,
                    critic_findings=["Files were touched without edit verification or test evidence."],
                    evidence_summary=ev_summary,
                    unresolved_issues=["Missing verification evidence."],
                    reason="No verification evidence observed.",
                )

        # 3. Optional LLM Critic ONLY for substantial tasks when deterministic checks pass
        if is_substantial and self.optional_critic is not None:
            extra_findings = await self.optional_critic(evidence)
            if extra_findings:
                return CourtroomResult(
                    verdict="NEEDS_REVISION",
                    review_mode="full",
                    critic_findings=extra_findings,
                    evidence_summary=ev_summary,
                    unresolved_issues=extra_findings,
                    reason="Critic identified issues requiring revision.",
                )

        return CourtroomResult(
            verdict="ACCEPTED",
            review_mode=review_mode,
            critic_findings=[],
            evidence_summary=ev_summary,
            unresolved_issues=[],
            reason="All deterministic checks and available evidence passed.",
        )
