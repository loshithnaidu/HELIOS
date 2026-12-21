"""Custom markdown slash commands from .agent/commands/*.md (Claude Code style)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SlashCommand:
    """A reusable markdown prompt template."""

    name: str
    template: str
    path: Path

    def render(self, arguments: str = "") -> str:
        if "$ARGUMENTS" in self.template:
            return self.template.replace("$ARGUMENTS", arguments).strip()
        if arguments.strip():
            return f"{self.template.strip()}\n\nArguments: {arguments.strip()}"
        return self.template.strip()


def load_slash_commands(workspace_root: str | Path) -> dict[str, SlashCommand]:
    """Load all ``.agent/commands/*.md`` files in ``workspace_root``."""
    cmd_dir = Path(workspace_root).resolve() / ".agent" / "commands"
    if not cmd_dir.is_dir():
        return {}
    commands: dict[str, SlashCommand] = {}
    for md_file in sorted(cmd_dir.glob("*.md")):
        name = md_file.stem.lower()
        template = md_file.read_text(encoding="utf-8", errors="replace").strip()
        if template:
            commands[name] = SlashCommand(name=name, template=template, path=md_file)
    return commands
