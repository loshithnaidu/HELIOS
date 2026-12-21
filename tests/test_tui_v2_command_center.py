"""Tests for the responsive 3-column HELIOS terminal command center (Phases 1–6)."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import httpx
from rich.console import Console

from agent_cli.core.loop import AgentEvent, AgentLoop
from agent_cli.core.providers import ProviderConfigStore
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.tui.app import HeliosTUIApp
from agent_cli.tui.panels import render_mascot_art
from agent_cli.tui.popups import ConnectKeyState
from agent_cli.tui.renderer import render_tui_v2
from agent_cli.tui.theme import get_theme


def _make_app(tmp_path: Path) -> HeliosTUIApp:
    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-coder", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    return HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=140),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )


def _render_str(app: HeliosTUIApp, width: int, height: int) -> str:
    buf = StringIO()
    Console(file=buf, width=width).print(render_tui_v2(app.state, width=width, height=height))
    return buf.getvalue()


def test_responsive_three_two_and_one_column_layouts(tmp_path: Path) -> None:
    app = _make_app(tmp_path)

    # Wide (140x36): 3 columns with NAVIGATION + STATUS + composer
    wide = _render_str(app, 140, 36)
    assert "NAVIGATION" in wide
    assert "USAGE TODAY" in wide
    assert "PROVIDERS" in wide
    assert "CURRENT MODEL" in wide
    assert "Ask HELIOS anything" in wide
    assert "Ctrl+P Actions" in wide

    # Medium (100x30): 2 columns (NAVIGATION collapsed, right sidebar kept)
    med = _render_str(app, 100, 30)
    assert "NAVIGATION" not in med
    assert "USAGE TODAY" in med
    assert "Ask HELIOS anything" in med

    # Narrow (70x24): 1 column (no sidebars, composer visible)
    narrow = _render_str(app, 70, 24)
    assert "NAVIGATION" not in narrow
    assert "USAGE TODAY" not in narrow
    assert "Ask HELIOS anything" in narrow


def test_navigation_items_settings_about_and_mascot_ascii(tmp_path: Path) -> None:
    app = _make_app(tmp_path)

    app.execute_palette_action("show_settings")
    assert app.state.active_nav == "settings"
    assert "HELIOS Settings" in _render_str(app, 140, 36)
    app.handle_key("T")
    assert app.state.theme_name == "terminal-native"
    app.handle_key("M")
    assert app.state.reduced_motion is True
    app.handle_key("ESC")
    assert app.state.active_nav == "chat"

    app.execute_palette_action("show_about")
    assert app.state.active_nav == "about"
    assert "About HELIOS" in _render_str(app, 140, 36)
    app.handle_key("ENTER")
    assert app.state.active_nav == "chat"

    # ASCII fallback renders cleanly without Unicode box characters
    art = render_mascot_art(app.state, get_theme("terminal-native"), ascii_only=True).plain
    assert "+-----+" in art
    assert "╭" not in art


def test_wide_long_reply_keeps_composer_pinned_and_secrets_masked(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    app.state.add_user_message("long task")
    app.state.handle_event(
        AgentEvent(type="token", turn=1, data={"text": "\n".join(f"Line {i}" for i in range(1, 70))})
    )
    out = _render_str(app, 140, 26)
    assert "Ask HELIOS anything" in out
    assert "Ctrl+P Actions" in out
    assert len(out.splitlines()) <= 28

    # Secret never appears in rendered 3-column output
    secret = "sk-never-render-123456"
    app.state.connect_key = ConnectKeyState(
        provider_id="groq",
        provider_name="Groq",
        model_id="llama-3.3-70b-versatile",
        api_key_env="GROQ_API_KEY",
        signup_url="https://console.groq.com/keys",
        key_input=secret,
    )
    app.state.active_popup = "connect_key"
    popup_out = _render_str(app, 140, 36)
    assert secret not in popup_out
    assert "*" * len(secret) in popup_out


def test_line_scrolling_preserves_position_during_streaming_and_groups_tools(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    # Build 40 lines of history so scrolling back reaches the very top
    app.state.add_user_message("history check")
    body = "\n\n".join(f"HistoryLine {i}" for i in range(1, 41))
    app.state.handle_event(AgentEvent(type="token", turn=1, data={"text": body}))

    # Initial render at bottom shows line 40
    bottom = _render_str(app, 120, 24)
    assert "HistoryLine 40" in bottom

    # Scroll up to older lines
    app.handle_key("PGUP")
    scrolled = _render_str(app, 120, 24)
    assert "HistoryLine 40" not in scrolled
    assert app.state.user_scrolled_manually is True
    assert "↑ Scrolled" in scrolled

    # Stream new lines while scrolled up -> viewport must NOT jump back to bottom
    prev_offset = app.state.scroll_offset
    app.state.handle_event(AgentEvent(type="token", turn=1, data={"text": "\n\nStreamNew 1\n\nStreamNew 2\n\nStreamNew 3"}))
    during_stream = _render_str(app, 120, 24)
    assert "StreamNew 3" not in during_stream
    assert app.state.scroll_offset >= prev_offset

    # Reset to bottom via PGDN pages
    for _ in range(5):
        app.handle_key("PGDN")
    assert app.state.scroll_offset == 0
    assert app.state.user_scrolled_manually is False
    assert "StreamNew 3" in _render_str(app, 120, 24)

    # Tool call grouping: 8 done + 1 failed -> summary + visible error; Ctrl+E expands all
    app.state.turns.clear()
    app.state.add_user_message("run tools")
    for i in range(8):
        app.state.handle_event(AgentEvent(type="tool_call", turn=2, data={"id": f"ok_{i}", "name": "read_file", "arguments": {"path": f"f{i}.py"}}))
        app.state.handle_event(AgentEvent(type="tool_result", turn=2, data={"id": f"ok_{i}", "name": "read_file", "is_error": False, "output_preview": f"content {i}"}))
    app.state.handle_event(AgentEvent(type="tool_call", turn=2, data={"id": "err_1", "name": "run_shell", "arguments": {"command": "bad"}}))
    app.state.handle_event(AgentEvent(type="tool_result", turn=2, data={"id": "err_1", "name": "run_shell", "is_error": True, "output_preview": "boom"}))

    collapsed = _render_str(app, 120, 30)
    assert "8 tool calls completed" in collapsed
    assert "run_shell(bad)" in collapsed
    assert "read_file(f0.py)" not in collapsed

    app.handle_key("CTRL_E")
    expanded = _render_str(app, 120, 40)
    assert "read_file(f0.py)" in expanded
    assert "8 tool calls completed" not in expanded


def test_mouse_wheel_sgr_decoding() -> None:
    class _FakeMsvcrt:
        def __init__(self, seq: str) -> None:
            self._chars = list(seq)

        def kbhit(self) -> bool:
            return bool(self._chars)

        def getwch(self) -> str:
            return self._chars.pop(0)

    assert HeliosTUIApp._decode_msvcrt_key("\x1b", _FakeMsvcrt("[<64;10;10M")) == "WHEEL_UP"
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", _FakeMsvcrt("[<65;10;10M")) == "WHEEL_DOWN"
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", _FakeMsvcrt("[<0;10;10m")) is None
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", _FakeMsvcrt("[1;3A")) == "ALT_UP"
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", _FakeMsvcrt("[1;3B")) == "ALT_DOWN"
    assert HeliosTUIApp._decode_msvcrt_key("\x00", _FakeMsvcrt("\x98")) == "ALT_UP"
    assert HeliosTUIApp._decode_msvcrt_key("\x00", _FakeMsvcrt("\xa0")) == "ALT_DOWN"


def test_scroll_never_recalls_history_and_preserves_draft(tmp_path: Path) -> None:
    app = _make_app(tmp_path)
    app.state.composer.history.append("previous submitted prompt")
    app.state.add_user_message("previous submitted prompt")
    app.state.handle_event(
        AgentEvent(type="token", turn=1, data={"text": "\n\n".join(f"Msg {i}" for i in range(1, 35))})
    )
    _render_str(app, 120, 24)

    # Type an unfinished draft in composer
    for ch in "my unfinished draft":
        app.handle_key(ch)
    assert app.state.composer.text == "my unfinished draft"
    assert app.state.composer.history_idx == -1

    # Mouse wheel & PgUp/PgDn must NEVER touch the draft or history index
    app.handle_key("WHEEL_UP")
    app.handle_key("PGUP")
    app.handle_key("PGDN")
    assert app.state.composer.text == "my unfinished draft"
    assert app.state.composer.history_idx == -1

    # Pressing UP while composer has nonempty draft must NOT overwrite it with history
    app.handle_key("UP")
    assert app.state.composer.text == "my unfinished draft"

    # Toggle focus to conversation via Tab; UP/DOWN scroll without modifying draft
    app.handle_key("TAB")
    assert app.state.focus_area == "conversation"
    app.handle_key("UP")
    assert app.state.composer.text == "my unfinished draft"
    assert app.state.user_scrolled_manually is True

    # Streaming while scrolled up triggers "New messages below" indicator
    app.state.handle_event(AgentEvent(type="token", turn=1, data={"text": "\n\nFresh streamed line"}))
    out = _render_str(app, 120, 24)
    assert "New messages below" in out
    assert "Focus:Chat" in out

    # End jumps straight back to latest message and clears indicator
    app.handle_key("END")
    assert app.state.scroll_offset == 0
    assert app.state.has_new_messages_below is False
    assert "Fresh streamed line" in _render_str(app, 120, 24)
    assert app.state.composer.text == "my unfinished draft"
