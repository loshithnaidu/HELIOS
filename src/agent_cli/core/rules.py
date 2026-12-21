"""Workspace project rules discovery (AGENTS.md, .agent/rules.md, .cursorrules)."""

from __future__ import annotations

from pathlib import Path

_RULE_CANDIDATES = (
    "AGENTS.md",
    ".agent/rules.md",
    ".cursorrules",
)


def load_project_rules(workspace_root: str | Path, *, max_chars: int = 8000) -> str:
    """Discover and concatenate workspace instruction files, capped at ``max_chars``."""
    root = Path(workspace_root).resolve()
    sections: list[str] = []
    remaining = max_chars

    for rel in _RULE_CANDIDATES:
        candidate = root / rel
        if not candidate.is_file():
            continue
        text = candidate.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        header = f"### Project Rules ({rel})\n"
        chunk = header + text
        if len(chunk) > remaining:
            chunk = chunk[: max(0, remaining - 20)] + "\n... [rules truncated]"
        sections.append(chunk)
        remaining -= len(chunk)
        if remaining <= 0:
            break

    return "\n\n".join(sections)


def record_lesson(workspace_root: str | Path, lesson: str) -> Path:
    """Append a concise repo-local lesson to ``.agent/rules.md`` (deduplicated)."""
    cleaned = " ".join(lesson.strip().split())
    if not cleaned:
        raise ValueError("Lesson cannot be empty.")

    rules_path = Path(workspace_root).resolve() / ".agent" / "rules.md"
    rules_path.parent.mkdir(parents=True, exist_ok=True)
    existing = rules_path.read_text(encoding="utf-8", errors="replace") if rules_path.exists() else ""
    bullet = f"- {cleaned}"
    if bullet in existing:
        return rules_path

    if not existing.strip():
        content = f"# Lessons Learned\n\n{bullet}\n"
    else:
        sep = "" if existing.endswith("\n") else "\n"
        content = f"{existing}{sep}{bullet}\n"
    rules_path.write_text(content, encoding="utf-8")
    return rules_path
