"""Dream Mode: optional, disabled-by-default, read-only idle repository analyzer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DreamProposal:
    category: str
    path: str
    summary: str


class DreamModeAnalyzer:
    """CPU-friendly static analyzer (no paid APIs, never modifies source files, off by default)."""

    _SKIP = frozenset({".venv", "__pycache__", ".pytest_cache", ".git", "node_modules"})

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.enabled: bool = False
        self.last_report: list[DreamProposal] = []

    def analyze(self, *, max_files: int = 120) -> list[DreamProposal]:
        if not self.enabled:
            return []
        proposals: list[DreamProposal] = []
        test_names = {
            p.stem.lower()
            for p in self.workspace_root.rglob("test_*.py")
            if not any(part in self._SKIP for part in p.parts)
        }
        scanned = 0
        for p in sorted(self.workspace_root.rglob("*.py")):
            if any(part in self._SKIP for part in p.parts):
                continue
            if "tests" in p.parts:
                continue
            scanned += 1
            if scanned > max_files:
                break
            rel = str(p.relative_to(self.workspace_root)).replace("\\", "/")
            text = p.read_text(encoding="utf-8", errors="replace")
            line_count = len(text.splitlines())
            if line_count > 600:
                proposals.append(DreamProposal("architecture", rel, f"Large module ({line_count} lines); consider splitting."))
            if p.stem != "__init__" and f"test_{p.stem.lower()}" not in test_names:
                proposals.append(DreamProposal("missing_tests", rel, "No matching test_<module>.py file found."))
            if not text.lstrip().startswith(('"""', "'''")):
                proposals.append(DreamProposal("documentation", rel, "Missing top-level module docstring."))
        self.last_report = proposals
        return proposals

    def format_report(self) -> str:
        if not self.enabled and not self.last_report:
            return "Dream Mode is OFF. Run '/dream on' to enable read-only idle analysis."
        if not self.last_report:
            return "Dream Mode report: no proposals recorded yet."
        lines = [f"Dream Mode Report ({len(self.last_report)} read-only proposal(s)):"]
        for item in self.last_report[:15]:
            lines.append(f"  [{item.category}] {item.path}: {item.summary}")
        return "\n".join(lines)
