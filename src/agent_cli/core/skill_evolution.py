"""Agent Skill Evolution: extract reusable procedures from verified tasks with explicit user approval."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class SkillProposal:
    """Candidate reusable skill extracted from a verified successful task."""

    slug: str
    title: str
    purpose: str
    preconditions: list[str]
    steps: list[str]
    required_tools: list[str]
    verification_steps: list[str]
    known_limitations: list[str]
    evidence: list[str]

    def to_markdown(self) -> str:
        lines = [
            f"# {self.title}",
            "",
            "## Purpose",
            self.purpose,
            "",
            "## Preconditions",
            *(f"- {p}" for p in (self.preconditions or ["None"])),
            "",
            "## Steps",
            *(f"{i}. {s}" for i, s in enumerate(self.steps, start=1)),
            "",
            "## Required Tools",
            *(f"- `{t}`" for t in (self.required_tools or ["read_file", "edit_file"])),
            "",
            "## Verification Steps",
            *(f"- {v}" for v in (self.verification_steps or ["Run unit tests"])),
            "",
            "## Known Limitations",
            *(f"- {lim}" for lim in (self.known_limitations or ["Workspace-specific context may vary."])),
            "",
            "## Evidence",
            *(f"- {ev}" for ev in self.evidence),
            "",
        ]
        return "\n".join(lines)


_FORBIDDEN_POLICY_KEYWORDS = (
    "guardrails.py",
    "hooks.json",
    "intent.json",
    "bypass approval",
    "disable approval",
    "auto-approve all",
)


def _slugify(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())[:5]
    return "-".join(words) or "learned-skill"


class SkillEvolution:
    """Identifies reusable procedures from verified tasks and saves them only on explicit approval."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.skills_dir = self.workspace_root / ".agent" / "skills"

    def propose_from_task(
        self,
        *,
        goal: str,
        files_touched: list[str],
        tools_used: list[str],
        evidence: list[str],
        courtroom_verdict: str,
    ) -> SkillProposal | None:
        """Propose a skill ONLY when a task succeeded with verifiable evidence and edits."""
        if courtroom_verdict != "ACCEPTED" or not files_touched:
            return None

        slug = _slugify(goal)
        steps = [
            f"Inspect relevant modules via Project DNA / read_file ({', '.join(files_touched[:4])}).",
            "Apply minimal atomic edits with edit_file and check AST diagnostics.",
            "Run targeted tests to verify zero regressions.",
        ]
        return SkillProposal(
            slug=slug,
            title=goal.strip()[:80],
            purpose=f"Reusable procedure derived from: {goal.strip()[:120]}",
            preconditions=["Workspace indexed and target files accessible."],
            steps=steps,
            required_tools=sorted(set(tools_used)) or ["read_file", "edit_file"],
            verification_steps=["Verify edit_file AST checks pass with 0 new errors.", "Run relevant test suite."],
            known_limitations=["Requires normal tool approval checks before execution."],
            evidence=evidence or [f"Verified edits to: {', '.join(files_touched)}"],
        )

    def save_proposal(self, proposal: SkillProposal, *, approved: bool) -> Path:
        """Persist ``proposal`` to ``.agent/skills/<slug>/SKILL.md`` ONLY when ``approved=True``."""
        if not approved:
            raise PermissionError("Explicit user approval is required before saving a reusable skill.")

        md = proposal.to_markdown()
        lower_md = md.lower()
        for forbidden in _FORBIDDEN_POLICY_KEYWORDS:
            if forbidden in lower_md:
                raise PermissionError(
                    f"Skill rejected: cannot reference or modify core policy target '{forbidden}'."
                )

        target_dir = (self.skills_dir / proposal.slug).resolve()
        target_dir.relative_to(self.skills_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        skill_path = target_dir / "SKILL.md"
        skill_path.write_text(md, encoding="utf-8")
        return skill_path
