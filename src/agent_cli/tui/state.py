"""Decoupled TUI state manager driven by typed AgentEvents and UI actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from agent_cli.core.loop import AgentEvent
from agent_cli.core.mission_control import MissionState
from agent_cli.tui.composer import InputComposer
from agent_cli.tui.popups import (
    ApprovalDialogState,
    CommandPaletteState,
    ConnectKeyState,
    ModelPickerState,
    NvidiaWelcomeState,
    ProviderManagerState,
    SessionPickerState,
)
from agent_cli.tui.theme import ThemeName


@dataclass
class ToolActivityRow:
    """A single compact, expandable tool execution row."""

    id: str
    name: str
    label: str
    status: Literal["running", "done", "error"] = "running"
    detail: str = ""
    expanded: bool = False


@dataclass
class ConversationTurn:
    """A single user or assistant turn in the conversation feed."""

    role: Literal["user", "assistant", "notice"]
    content: str
    tools: list[ToolActivityRow] = field(default_factory=list)
    provider_model_label: str = ""


COMPACT_MASCOT_FACES: dict[MissionState, tuple[str, ...]] = {
    MissionState.IDLE: ("[◉_◉]", "[─_─]"),
    MissionState.UNDERSTANDING: ("[◎_◎]", "[◉_◉]"),
    MissionState.PLANNING: ("[◔_◔]", "[◑_◑]"),
    MissionState.INVESTIGATING: ("[◉_◎]", "[◎_◉]"),
    MissionState.BUILDING: ("[◣_◢]", "[▶_◀]"),
    MissionState.TESTING: ("[◈_◈]", "[◇_◇]"),
    MissionState.REVIEWING: ("[◑_◐]", "[◉_◉]"),
    MissionState.WAITING_FOR_APPROVAL: ("[●_●?]", "[○_○?]"),
    MissionState.RECOVERING: ("[!_!]", "[•_•]"),
    MissionState.COMPLETED: ("[^_^]", "[★_★]"),
    MissionState.BLOCKED: ("[×_×]", "[!_!]"),
}


class TUIStateManager:
    """Holds all presentation state independently of terminal I/O and agent logic."""

    def __init__(
        self,
        *,
        session_id: str = "interactive",
        mode: str = "act",
        model_name: str = "Not selected",
        provider_name: str = "none",
        pricing_known: bool = False,
        theme_name: ThemeName = "helios-dark",
    ) -> None:
        self.session_id = session_id
        self.workspace_label = "~"
        self.mode = mode
        self.model_name = model_name
        self.provider_name = provider_name
        self.pricing_known = pricing_known
        self.theme_name: ThemeName = theme_name

        self.mission_state = MissionState.IDLE
        self.mascot_tick = 0
        self.reduced_motion = False
        self.show_mascot_expanded = False
        self.mascot_enabled = True
        self.mascot_caption: str = "Ready"
        self.cursor_look_x: Literal[-1, 0, 1] = 0
        self.cursor_look_y: Literal[-1, 0, 1] = 0
        self.active_nav: Literal["chat", "models", "providers", "usage", "settings", "about"] = "chat"
        self.sidebar_providers: list[tuple[str, str]] = []
        self.sidebar_usage: dict[str, Any] = {}

        self.turns: list[ConversationTurn] = []
        self.composer = InputComposer()
        self.scroll_offset = 0
        self.user_scrolled_manually = False
        self.has_new_messages_below = False
        self.focus_area: Literal["composer", "conversation"] = "composer"
        self.tools_expanded = False
        self.last_conv_line_count = 0
        self.last_max_scroll = 0

        self.total_tokens = 0
        self.known_cost_usd: float | None = 0.0 if pricing_known else None
        self.elapsed_seconds = 0.0
        self.files_modified: list[str] = []
        self.active_popup: Literal[
            "none",
            "palette",
            "model",
            "nvidia_welcome",
            "connect_key",
            "providers",
            "usage",
            "help",
            "settings",
            "about",
            "checkpoints",
            "lessons",
            "code_map",
            "mission",
            "approval",
            "diff",
            "sessions",
        ] = "none"
        self.checkpoints_summary: list[str] = []
        self.lessons_summary: list[str] = []
        self.code_map_text: str = ""
        self.mission_text: str = ""
        self.palette = CommandPaletteState()
        self.model_picker = ModelPickerState()
        self.nvidia_welcome = NvidiaWelcomeState()
        self.connect_key = ConnectKeyState()
        self.provider_manager = ProviderManagerState()
        self.session_picker = SessionPickerState()
        self.usage_dashboard_data: dict[str, Any] = {}
        self.routing_policy_label: str = "Free First"
        self.approval_dialog: ApprovalDialogState | None = None
        self.diff_text: str = ""
        self.conflict_alert: str = ""
        self.courtroom_verdict: str = ""

    def toggle_focus(self) -> None:
        self.focus_area = "conversation" if self.focus_area == "composer" else "composer"

    def jump_to_latest(self) -> None:
        self.scroll_offset = 0
        self.user_scrolled_manually = False
        self.has_new_messages_below = False

    def scroll_up(self, lines: int = 1) -> None:
        self.user_scrolled_manually = True
        nxt = self.scroll_offset + max(1, lines)
        if self.last_max_scroll > 0:
            nxt = min(self.last_max_scroll, nxt)
        self.scroll_offset = max(0, nxt)

    def scroll_down(self, lines: int = 1) -> None:
        self.scroll_offset = max(0, self.scroll_offset - max(1, lines))
        if self.scroll_offset == 0:
            self.user_scrolled_manually = False
            self.has_new_messages_below = False

    def toggle_tools_expanded(self) -> None:
        self.tools_expanded = not self.tools_expanded
        for turn in self.turns:
            for row in turn.tools:
                row.expanded = self.tools_expanded

    def add_user_message(self, text: str) -> None:
        self.turns.append(ConversationTurn(role="user", content=text))
        self.turns.append(ConversationTurn(role="assistant", content=""))
        self.user_scrolled_manually = False
        self.scroll_offset = 0

    def add_notice(self, text: str) -> None:
        self.turns.append(ConversationTurn(role="notice", content=text))

    def set_mascot_look(self, x: Literal[-1, 0, 1], y: Literal[-1, 0, 1]) -> None:
        """Direct the mascot eyes and lean toward cursor movement."""
        self.cursor_look_x = x
        self.cursor_look_y = y

    def update_mascot_cursor_look(self, cursor_pos: int, text_len: int) -> None:
        """Map composer cursor position horizontally to (-1 left, 0 center, +1 right)."""
        if text_len <= 2:
            self.cursor_look_x = 0
            return
        ratio = cursor_pos / max(1, text_len)
        if ratio < 0.35:
            self.cursor_look_x = -1
        elif ratio > 0.65:
            self.cursor_look_x = 1
        else:
            self.cursor_look_x = 0

    def compact_mascot_face(self) -> str:
        if not self.mascot_enabled:
            return ""
        if self.mission_state == MissionState.IDLE and not self.reduced_motion:
            if self.cursor_look_x < 0:
                return "[◄_◄]"
            if self.cursor_look_x > 0:
                return "[►_►]"
            if self.cursor_look_y < 0:
                return "[▲_▲]"
            if self.cursor_look_y > 0:
                return "[▼_▼]"
        frames = COMPACT_MASCOT_FACES.get(self.mission_state, ("[◉_◉]",))
        if self.reduced_motion:
            return frames[0]
        return frames[self.mascot_tick % len(frames)]

    def sync_mascot_for_popup(self) -> None:
        """Keep the mascot expression and caption synchronized with the active TUI popup."""
        mapping: dict[str, tuple[MissionState, str]] = {
            "providers": (MissionState.INVESTIGATING, "Checking providers & keys"),
            "nvidia_welcome": (MissionState.IDLE, "Welcome to HELIOS"),
            "connect_key": (MissionState.WAITING_FOR_APPROVAL, "Waiting for API key"),
            "usage": (MissionState.REVIEWING, "Reviewing usage & daily limits"),
            "help": (MissionState.UNDERSTANDING, "Showing shortcuts & commands"),
            "settings": (MissionState.UNDERSTANDING, "Adjusting settings"),
            "about": (MissionState.IDLE, "HELIOS local-first agent"),
            "model": (MissionState.PLANNING, "Selecting coding model"),
            "palette": (MissionState.PLANNING, "Browsing actions"),
            "sessions": (MissionState.INVESTIGATING, "Browsing saved sessions"),
            "diff": (MissionState.REVIEWING, "Inspecting changes"),
            "checkpoints": (MissionState.INVESTIGATING, "Browsing Time Machine"),
            "lessons": (MissionState.UNDERSTANDING, "Reviewing constraints & lessons"),
            "code_map": (MissionState.INVESTIGATING, "Exploring Code Map"),
            "mission": (MissionState.PLANNING, "Reviewing active mission"),
            "approval": (MissionState.WAITING_FOR_APPROVAL, "Waiting for approval"),
            "none": (MissionState.IDLE, "Ready"),
        }
        st, cap = mapping.get(self.active_popup, (MissionState.IDLE, "Ready"))
        self.mission_state = st
        self.mascot_caption = cap
        nav_map: dict[str, Literal["chat", "models", "providers", "usage", "settings", "about"]] = {
            "model": "models",
            "providers": "providers",
            "nvidia_welcome": "providers",
            "connect_key": "providers",
            "usage": "usage",
            "settings": "settings",
            "about": "about",
        }
        self.active_nav = nav_map.get(self.active_popup, "chat")

    def handle_event(self, event: AgentEvent) -> None:
        self.mascot_tick += 1
        etype = event.type
        data: dict[str, Any] = event.data

        if not self.turns or self.turns[-1].role != "assistant":
            if etype in ("token", "tool_call", "turn_started"):
                self.turns.append(ConversationTurn(role="assistant", content=""))

        current = self.turns[-1] if self.turns and self.turns[-1].role == "assistant" else None

        if etype == "turn_started":
            role = str(data.get("role", "coding"))
            prov = str(data.get("provider", ""))
            mod = str(data.get("model", ""))
            if current is not None and (prov or mod):
                current.provider_model_label = f"{prov}/{mod}" if (prov and mod) else (mod or prov)
            self.mission_state = (
                MissionState.PLANNING if role in ("planning", "architecture") else MissionState.UNDERSTANDING
            )
        elif etype == "token" and current is not None:
            current.content += str(data.get("text", ""))
            if self.user_scrolled_manually:
                self.has_new_messages_below = True
        elif etype == "tool_call" and current is not None:
            name = str(data.get("name", ""))
            args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
            target = str(args.get("path") or args.get("command") or args.get("pattern") or args.get("name") or "")
            label = f"{name}({target[:42]})" if target else name
            if name in ("read_file", "search_text", "get_symbol", "find_references", "get_repo_map"):
                self.mission_state = MissionState.INVESTIGATING
            elif name == "run_shell":
                self.mission_state = MissionState.TESTING
            else:
                self.mission_state = MissionState.BUILDING
            current.tools.append(
                ToolActivityRow(
                    id=str(data.get("id", len(current.tools))),
                    name=name,
                    label=label,
                    status="running",
                )
            )
        elif etype == "tool_result" and current is not None:
            tid = str(data.get("id", ""))
            is_err = bool(data.get("is_error", False))
            preview = str(data.get("output_preview", ""))
            for row in reversed(current.tools):
                if row.id == tid or row.name == data.get("name"):
                    row.status = "error" if is_err else "done"
                    row.detail = preview
                    break
            if is_err:
                self.mission_state = MissionState.RECOVERING
        elif etype == "checkpoint_created":
            for f in data.get("files") or []:
                norm = str(f)
                if norm not in self.files_modified:
                    self.files_modified.append(norm)
        elif etype == "approval_requested":
            self.mission_state = MissionState.WAITING_FOR_APPROVAL
        elif etype == "verifying":
            self.mission_state = MissionState.TESTING
        elif etype == "reviewing":
            self.mission_state = MissionState.REVIEWING
        elif etype == "revising":
            self.mission_state = MissionState.RECOVERING
        elif etype in ("blocked", "intent_conflict", "budget_exceeded"):
            self.mission_state = MissionState.BLOCKED
            if etype == "intent_conflict":
                self.conflict_alert = str(data.get("conflicts") or "Requirement conflict detected.")
        elif etype in ("completed", "done"):
            self.mission_state = MissionState.COMPLETED
            if etype == "completed" and data.get("verdict"):
                self.courtroom_verdict = str(data["verdict"])
        elif etype == "cancelled":
            self.mission_state = MissionState.IDLE
        elif etype == "error":
            self.mission_state = MissionState.BLOCKED
