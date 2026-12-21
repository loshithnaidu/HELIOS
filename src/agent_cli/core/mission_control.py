"""HELIOS Mission Control & Living Project Map driven by real runtime events and Project DNA."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agent_cli.core.project_dna import ProjectDNA


class MissionState(str, Enum):
    IDLE = "Idle"
    UNDERSTANDING = "Understanding"
    PLANNING = "Planning"
    INVESTIGATING = "Investigating"
    BUILDING = "Building"
    REVIEWING = "Reviewing"
    TESTING = "Testing"
    WAITING_FOR_APPROVAL = "Waiting for approval"
    RECOVERING = "Recovering"
    COMPLETED = "Completed"
    BLOCKED = "Blocked"


@dataclass
class LivingProjectMap:
    """Live runtime view of active module, inspected/modified files, dependencies, and verifications."""

    active_module: str = ""
    files_inspected: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    agent_responsibility: str = "Coordinator"
    dependencies: list[str] = field(default_factory=list)
    current_stage: MissionState = MissionState.IDLE
    completed_verifications: list[str] = field(default_factory=list)
    blocked_operations: list[str] = field(default_factory=list)

    def record_inspected(self, path: str) -> None:
        norm = path.replace("\\", "/").lstrip("./")
        if norm and norm not in self.files_inspected:
            self.files_inspected.append(norm)
        self.active_module = norm

    def record_modified(self, path: str) -> None:
        norm = path.replace("\\", "/").lstrip("./")
        if norm and norm not in self.files_modified:
            self.files_modified.append(norm)
        self.active_module = norm


class MissionControl:
    """Connects AgentLoop events and ProjectDNA into a live operational state model."""

    def __init__(self, project_dna: ProjectDNA | None = None) -> None:
        self.project_dna = project_dna
        self.state = MissionState.IDLE
        self.living_map = LivingProjectMap()
        self.last_explanation = "Standing by."

    def _refresh_deps(self, rel_path: str) -> None:
        if self.project_dna is None or not rel_path:
            return
        for mod in self.project_dna.get_observed_modules():
            if mod.rel_path == rel_path or mod.rel_path.endswith(f"/{rel_path}"):
                self.living_map.dependencies = list(mod.imports[:8])
                break

    def on_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Update MissionControl state and LivingProjectMap from an actual runtime event."""
        if event_type == "turn_started":
            role = str(data.get("role", "planning"))
            self.living_map.agent_responsibility = role.capitalize()
            if role in ("planning", "architecture"):
                self.state = MissionState.PLANNING
                self.last_explanation = f"Planning task ({role})."
            else:
                self.state = MissionState.UNDERSTANDING
                self.last_explanation = f"Reasoning ({role})."

        elif event_type == "tool_call":
            name = str(data.get("name", ""))
            args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
            path = str(args.get("path", ""))

            if name in ("read_file", "search_text", "get_symbol", "find_references", "get_repo_map", "explore_subagent"):
                self.state = MissionState.INVESTIGATING
                if path:
                    self.living_map.record_inspected(path)
                    self._refresh_deps(path)
                self.last_explanation = f"Investigating via {name}" + (f" ({path})" if path else ".")
            elif name == "edit_file":
                self.state = MissionState.BUILDING
                if path:
                    self.living_map.record_modified(path)
                    self._refresh_deps(path)
                self.last_explanation = f"Building/patching {path or 'file'}."
            elif name == "run_shell":
                cmd = str(args.get("command", ""))
                self.state = MissionState.TESTING if "pytest" in cmd or "test" in cmd else MissionState.BUILDING
                self.last_explanation = f"Running {cmd[:60]}."

        elif event_type == "tool_result":
            name = str(data.get("name", ""))
            is_err = bool(data.get("is_error", False))
            if is_err:
                self.state = MissionState.RECOVERING
                self.last_explanation = f"Recovering from {name} error."
            elif name in ("edit_file", "run_shell"):
                note = f"{name}: ok"
                if note not in self.living_map.completed_verifications:
                    self.living_map.completed_verifications.append(note)

        elif event_type == "approval_requested":
            self.state = MissionState.WAITING_FOR_APPROVAL
            self.last_explanation = f"Waiting for user approval on {data.get('tool')}."

        elif event_type == "approval_resolved":
            if not data.get("approved", True):
                tool = str(data.get("tool", "tool"))
                self.living_map.blocked_operations.append(f"Denied: {tool}")

        elif event_type == "verifying":
            self.state = MissionState.TESTING
            self.last_explanation = "Verifying requirements against evidence."

        elif event_type == "reviewing":
            self.state = MissionState.REVIEWING
            self.last_explanation = "Courtroom reviewing implementation evidence."

        elif event_type == "revising":
            self.state = MissionState.RECOVERING
            self.last_explanation = f"Revising implementation (attempt {data.get('attempt', 1)})."

        elif event_type in ("blocked", "intent_conflict", "budget_exceeded"):
            self.state = MissionState.BLOCKED
            reason = str(data.get("reason", event_type))
            self.living_map.blocked_operations.append(reason)
            self.last_explanation = f"Blocked: {reason}"

        elif event_type == "completed":
            # Only transitions to Completed after Courtroom + Intent Debugger finish
            self.state = MissionState.COMPLETED
            self.last_explanation = f"Completed (verdict={data.get('verdict', 'ACCEPTED')})."

        elif event_type == "cancelled":
            self.state = MissionState.IDLE
            self.last_explanation = "Cancelled by user."

        self.living_map.current_stage = self.state

    def format_status(self) -> str:
        m = self.living_map
        lines = [
            f"Mission State: {self.state.value} — {self.last_explanation}",
            f"Active Module: {m.active_module or '(none)'} (Agent: {m.agent_responsibility})",
            f"Inspected: {', '.join(m.files_inspected) or 'none'}",
            f"Modified: {', '.join(m.files_modified) or 'none'}",
            f"Dependencies: {', '.join(m.dependencies) or 'none'}",
            f"Verifications: {', '.join(m.completed_verifications) or 'none'}",
        ]
        if m.blocked_operations:
            lines.append(f"Blocked: {', '.join(m.blocked_operations)}")
        return "\n".join(lines)
