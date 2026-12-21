"""Tests for HELIOS Rich UI components, animation frames, and HeliosLiveView."""

from __future__ import annotations

from io import StringIO

from rich.console import Console
from rich.panel import Panel

from agent_cli.core.loop import AgentEvent, TurnPhase
from agent_cli.ui import HeliosLiveView, get_mascot_state, render_dashboard


def test_mascot_states_cover_all_phases() -> None:
    for phase in TurnPhase:
        state = get_mascot_state(phase)
        assert state.frames
        assert state.frame(0)
        assert state.frame(1)
        assert state.expression
        assert 0 <= state.mood_pct <= 100


def test_render_helios_dashboard_contains_helios_branding() -> None:
    buf = StringIO()
    console = Console(file=buf, width=120, force_terminal=False)
    dash = render_dashboard(
        session_id="refactor-api",
        turn=2,
        max_turns=20,
        auto_approve=False,
        model_route="gpt-4o -> gpt-4o-mini",
        provider="openai_compat",
        phase=TurnPhase.THINKING,
        main_body=Panel("Editing core/router.py", title="TASK"),
        mcp_servers=["git-tools"],
        symbol_count=42,
        shell_name="powershell",
        mode="act",
        checkpoint_id="cp_1234",
        cost_usd=0.05,
        total_tokens=1200,
    )
    console.print(dash)
    out = buf.getvalue()
    assert "HELIOS // CLI AGENT" in out
    assert "HELIOS // MASCOT" in out
    assert "ENVIRONMENT & CONTEXT" in out
    assert "SESSION COST: $0.0500" in out


def test_helios_live_view_tracks_events_and_expressions() -> None:
    console = Console(file=StringIO(), width=120, force_terminal=False)
    view = HeliosLiveView(
        console=console,
        session_id="live-test",
        max_turns=10,
        auto_approve=True,
        model_route="gpt-4o -> gpt-4o-mini",
        provider="openai_compat",
        shell_name="powershell",
    )
    view.handle_event(AgentEvent(type="turn_started", turn=1, data={"role": "planning"}))
    assert view.phase == TurnPhase.THINKING

    view.handle_event(AgentEvent(type="tool_call", turn=1, data={"name": "edit_file", "arguments": {}}))
    assert view.phase == TurnPhase.EXECUTING_TOOLS

    view.handle_event(AgentEvent(type="checkpoint_created", turn=1, data={"id": "cp_abc", "files": ["a.py"]}))
    assert view.checkpoint_id == "cp_abc"

    view.handle_event(AgentEvent(type="done", turn=1, data={"content": "All set"}))
    assert view.phase == TurnPhase.DONE
