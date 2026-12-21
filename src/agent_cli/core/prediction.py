"""Predictive Thinking Engine: static pre-execution analysis using observable repo evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StrategyCandidate:
    name: str
    description: str
    complexity: str


@dataclass(frozen=True)
class PredictionReport:
    goal: str
    estimated_files: list[str]
    risks: list[str]
    strategies: list[StrategyCandidate]
    selected_strategy: str
    evidence: str


class PredictiveThinkingEngine:
    """Produces deterministic pre-execution predictions without fabricating confidence scores."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()

    def analyze(self, goal: str, *, max_files: int = 8) -> PredictionReport:
        tokens = [
            t.lower()
            for t in goal.replace("/", " ").replace("_", " ").split()
            if len(t) >= 3
        ]
        matched: list[str] = []
        for p in sorted(self.workspace_root.rglob("*.py")):
            if any(skip in p.parts for skip in (".venv", "__pycache__", ".pytest_cache", ".git", "node_modules")):
                continue
            rel = str(p.relative_to(self.workspace_root)).replace("\\", "/")
            low = rel.lower()
            if any(t in low for t in tokens):
                matched.append(rel)
                if len(matched) >= max_files:
                    break

        risks: list[str] = []
        if len(matched) > 3:
            risks.append(f"Multi-file scope ({len(matched)} matching files); create checkpoint before edits.")
        if any("auth" in f or "cred" in f or "secret" in f for f in matched):
            risks.append("Security/credential-sensitive files matched; require explicit approval.")
        if any("router" in f or "loop" in f for f in matched):
            risks.append("Core execution path matched; run full regression tests after edits.")
        if not risks:
            risks.append("No high-risk core/security files matched by filename.")

        strategies = [
            StrategyCandidate("surgical", "Targeted minimal edit + immediate verification", "low"),
            StrategyCandidate("test_first", "Write/run reproducing test, then patch", "medium"),
            StrategyCandidate("isolated_ghost", "Prototype in isolated temp workspace before adopting", "medium"),
        ]
        selected = "isolated_ghost" if len(matched) >= 5 else ("test_first" if "fix" in goal.lower() or "bug" in goal.lower() else "surgical")
        evidence = f"Matched {len(matched)} Python file(s) by keyword overlap against workspace root."
        return PredictionReport(
            goal=goal,
            estimated_files=matched,
            risks=risks,
            strategies=strategies,
            selected_strategy=selected,
            evidence=evidence,
        )
