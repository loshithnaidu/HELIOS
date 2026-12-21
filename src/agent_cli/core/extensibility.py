"""Extensibility: Markdown skills, custom agents, plugins, global instructions, and config profiles."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SkillDefinition:
    name: str
    description: str
    path: Path
    content: str


@dataclass(frozen=True)
class PluginDefinition:
    name: str
    version: str
    description: str
    path: Path
    enabled: bool = True
    tools: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CustomAgentDefinition:
    name: str
    description: str
    system_prompt: str
    can_write: bool = False
    path: Path | None = None


@dataclass(frozen=True)
class ConfigProfile:
    name: str
    provider: str = "openai"
    model: str = "gpt-4o"
    fast_model: str = "gpt-4o-mini"
    zero_cost_mode: bool = False
    approval_policy: str = "prompt_writes"
    max_turns: int = 20
    max_tokens: int | None = None
    max_cost_usd: float | None = None


def helios_home() -> Path:
    return Path.home() / ".helios"


def load_global_instructions(home_dir: str | Path | None = None) -> str:
    """Load global user instructions from ``~/.helios/instructions.md`` if present."""
    base = Path(home_dir).resolve() if home_dir else helios_home()
    target = base / "instructions.md"
    if not target.is_file():
        return ""
    return target.read_text(encoding="utf-8", errors="replace").strip()


def load_skills(
    workspace_root: str | Path,
    *,
    home_dir: str | Path | None = None,
) -> list[SkillDefinition]:
    """Discover Markdown skills from ``.agent/skills/*/SKILL.md`` and ``~/.helios/skills/*/SKILL.md``."""
    ws = Path(workspace_root).resolve()
    home = Path(home_dir).resolve() if home_dir else helios_home()
    roots = [ws / ".agent" / "skills", home / "skills"]
    found: dict[str, SkillDefinition] = {}

    for root in roots:
        if not root.is_dir():
            continue
        for skill_dir in sorted(root.iterdir()):
            skill_md = skill_dir / "SKILL.md"
            if not skill_dir.is_dir() or not skill_md.is_file():
                continue
            text = skill_md.read_text(encoding="utf-8", errors="replace").strip()
            first_line = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), skill_dir.name)
            found[skill_dir.name] = SkillDefinition(
                name=skill_dir.name,
                description=first_line[:140],
                path=skill_md,
                content=text,
            )
    return list(found.values())


def load_plugins(
    workspace_root: str | Path,
    *,
    home_dir: str | Path | None = None,
) -> list[PluginDefinition]:
    """Discover plugins from ``.agent/plugins/*/plugin.json`` and ``~/.helios/plugins/*/plugin.json``."""
    ws = Path(workspace_root).resolve()
    home = Path(home_dir).resolve() if home_dir else helios_home()
    roots = [ws / ".agent" / "plugins", home / "plugins"]
    found: dict[str, PluginDefinition] = {}

    for root in roots:
        if not root.is_dir():
            continue
        for plug_dir in sorted(root.iterdir()):
            manifest = plug_dir / "plugin.json"
            if not plug_dir.is_dir() or not manifest.is_file():
                continue
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            name = str(data.get("name") or plug_dir.name)
            found[name] = PluginDefinition(
                name=name,
                version=str(data.get("version") or "0.1.0"),
                description=str(data.get("description") or ""),
                path=manifest,
                enabled=bool(data.get("enabled", True)),
                tools=[str(t) for t in data.get("tools") or []],
            )
    return list(found.values())


def load_custom_agents(workspace_root: str | Path) -> list[CustomAgentDefinition]:
    """Load custom agent definitions from ``.agent/agents/*.md``."""
    agents_dir = Path(workspace_root).resolve() / ".agent" / "agents"
    if not agents_dir.is_dir():
        return []
    agents: list[CustomAgentDefinition] = []
    for md_file in sorted(agents_dir.glob("*.md")):
        text = md_file.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        first = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), md_file.stem)
        agents.append(
            CustomAgentDefinition(
                name=md_file.stem,
                description=first[:140],
                system_prompt=text,
                can_write="can_write: true" in text.lower(),
                path=md_file,
            )
        )
    return agents


class ProfileManager:
    """Manages named configuration profiles in ``~/.helios/profiles.json``."""

    def __init__(self, profiles_path: str | Path | None = None) -> None:
        self.path = (
            Path(profiles_path).resolve()
            if profiles_path
            else helios_home() / "profiles.json"
        )

    def load_all(self) -> dict[str, ConfigProfile]:
        defaults = {
            "default": ConfigProfile(name="default"),
            "zero-cost": ConfigProfile(
                name="zero-cost",
                provider="ollama",
                model="qwen2.5-coder:14b",
                fast_model="qwen2.5-coder:7b",
                zero_cost_mode=True,
            ),
        }
        if not self.path.is_file():
            return defaults
        try:
            raw: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return defaults
        for name, spec in raw.items():
            defaults[name] = ConfigProfile(name=name, **spec)
        return defaults

    def save_profile(self, profile: ConfigProfile) -> None:
        all_profiles = self.load_all()
        all_profiles[profile.name] = profile
        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialized = {
            k: {
                "provider": v.provider,
                "model": v.model,
                "fast_model": v.fast_model,
                "zero_cost_mode": v.zero_cost_mode,
                "approval_policy": v.approval_policy,
                "max_turns": v.max_turns,
                "max_tokens": v.max_tokens,
                "max_cost_usd": v.max_cost_usd,
            }
            for k, v in all_profiles.items()
        }
        self.path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
