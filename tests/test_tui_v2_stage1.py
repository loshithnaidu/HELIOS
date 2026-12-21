"""Tests for HELIOS TUI v2 Stage 1 (Design System, Composer, StateManager, Responsive Renderer)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from agent_cli.core.loop import AgentEvent
from agent_cli.core.mission_control import MissionState
from agent_cli.tui.composer import InputComposer
from agent_cli.tui.renderer import render_tui_v2
from agent_cli.tui.state import TUIStateManager
from agent_cli.tui.theme import get_theme


def test_theme_mode_accents_and_fallback() -> None:
    dark = get_theme("helios-dark")
    native = get_theme("terminal-native")
    assert dark.mode_accent("plan") == "blue"
    assert dark.mode_accent("act") == "cyan"
    assert native.text == "default"


def test_input_composer_multiline_history_and_mentions(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "auth.py").write_text("pass\n", encoding="utf-8")

    comp = InputComposer()
    for ch in "Line 1":
        comp.insert_char(ch, tmp_path)
    comp.insert_newline()
    for ch in "Line 2":
        comp.insert_char(ch, tmp_path)
    assert comp.text == "Line 1\nLine 2"

    comp.move_home()
    assert comp.cursor_col == 0
    comp.move_end()
    assert comp.cursor_col == 6

    submitted = comp.submit()
    assert submitted == "Line 1\nLine 2"
    assert comp.text == ""

    # Up arrow must never unexpectedly recall history
    comp.move_up()
    assert comp.text == ""

    # Explicit history recall (Alt+Up / Alt+Down)
    comp.history_prev()
    assert comp.text == "Line 1\nLine 2"
    comp.submit()

    # @mention autocomplete
    for ch in "Check @auth":
        comp.insert_char(ch, tmp_path)
    assert comp.suggestions == ["src/auth.py"]
    assert comp.accept_suggestion() is True
    assert "@src/auth.py " in comp.text

    # Esc dismisses suggestions
    for ch in "/pl":
        comp.insert_char(ch, tmp_path)
    comp.dismiss_suggestions()
    assert comp.suggestions == []


def test_tui_state_manager_events_and_unknown_pricing() -> None:
    state = TUIStateManager(
        model_name="Gemini Flash",
        provider_name="gemini",
        pricing_known=False,
    )
    state.add_user_message("Build a REST API")
    state.handle_event(AgentEvent(type="turn_started", turn=1, data={"role": "planning"}))
    assert state.mission_state == MissionState.PLANNING

    state.handle_event(
        AgentEvent(
            type="tool_call",
            turn=1,
            data={"id": "t1", "name": "read_file", "arguments": {"path": "src/app.py"}},
        )
    )
    assert state.mission_state == MissionState.INVESTIGATING
    state.handle_event(AgentEvent(type="tool_result", turn=1, data={"id": "t1", "name": "read_file", "is_error": False}))
    assert state.turns[-1].tools[0].status == "done"

    state.handle_event(AgentEvent(type="token", turn=1, data={"text": "Done inspecting."}))
    state.handle_event(AgentEvent(type="completed", turn=1, data={"verdict": "ACCEPTED"}))
    assert state.mission_state == MissionState.COMPLETED

    buf = StringIO()
    Console(file=buf, width=120, force_terminal=False).print(render_tui_v2(state, width=120, height=40))
    rendered = buf.getvalue()
    assert "Pricing: unknown" in rendered
    assert "$0.0000" not in rendered


@pytest.mark.parametrize(
    "size",
    [(80, 24), (100, 30), (120, 40), (160, 50), (200, 60)],
)
def test_tui_v2_responsive_sizes(size: tuple[int, int]) -> None:
    w, h = size
    state = TUIStateManager(model_name="Gemini Flash", pricing_known=True)
    state.add_user_message("Create a modern dashboard")
    state.handle_event(AgentEvent(type="token", turn=1, data={"text": "Inspecting architecture."}))
    state.handle_event(
        AgentEvent(type="tool_call", turn=1, data={"id": "t1", "name": "read_file", "arguments": {"path": "ui.py"}})
    )

    buf = StringIO()
    Console(file=buf, width=w, force_terminal=False).print(render_tui_v2(state, width=w, height=h))
    out = buf.getvalue()
    assert "✦ HELIOS" in out
    assert "Create a modern dashboard" in out
    assert "_____" not in out  # No giant ASCII banner
