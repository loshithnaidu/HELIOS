"""Tests for HELIOS TUI v2 Stages 2-4 (Palette, Model Picker, Diff Viewer, Approval, Sessions, Scrolling, App)."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from agent_cli.core.guardrails import BudgetGuard
from agent_cli.core.loop import AgentEvent, AgentLoop
from agent_cli.core.memory import WorkingMemory
from agent_cli.core.models_dev import CatalogModel
from agent_cli.core.providers import DiscoveredModel, ProviderRegistry
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.storage.sessions import SessionStore
from agent_cli.tui.app import HeliosTUIApp
from agent_cli.tui.diff_viewer import render_diff_viewer
from agent_cli.tui.popups import ApprovalDialogState, CommandPaletteState, ModelPickerState
from agent_cli.tui.renderer import render_tui_v2
from agent_cli.tui.theme import HELIOS_DARK


def test_command_palette_fuzzy_search_and_navigation() -> None:
    pal = CommandPaletteState()
    pal.query = "mode"
    matches = pal.filtered_actions()
    assert any(a.id == "toggle_mode" for a in matches)

    pal.query = ""
    pal.move_down()
    assert pal.selected_idx == 1
    pal.move_up()
    assert pal.selected_idx == 0


def test_model_picker_distinguishes_connected_local_catalog_and_unknown_pricing(tmp_path: Path) -> None:
    reg = ProviderRegistry(cache_path=tmp_path / "p.json")
    reg.register_manual_model(DiscoveredModel(id="qwen2.5-coder:14b", provider_id="ollama", is_local=True, source="manual"))

    cat_models = [
        CatalogModel(
            id="vendor-only-1",
            name="Vendor Only",
            catalog_provider_id="unmapped",
            helios_provider_id=None,
            adapter_supported=False,
            is_local=False,
            context_window=64000,
            max_output_tokens=4096,
            tool_calling=True,
            reasoning=False,
            multimodal=False,
            pricing_known=False,
            input_cost_per_1m=None,
            output_cost_per_1m=None,
        )
    ]
    picker = ModelPickerState.from_registry_and_catalog(reg, cat_models)
    by_id = {e.model_id: e for e in picker.entries}
    assert by_id["qwen2.5-coder:14b"].status_tag == "Local"
    assert by_id["vendor-only-1"].status_tag == "Catalog only"
    assert by_id["vendor-only-1"].pricing_label == "UNKNOWN"
    assert [e.model_id for e in picker.filtered()] == ["qwen2.5-coder:14b"]
    picker.toggle_free_only()
    assert {e.model_id for e in picker.filtered()} == {"qwen2.5-coder:14b", "vendor-only-1"}
    # OpenCode Zen and Kilo Gateway are registered providers
    assert reg.get("opencode").api_key_env == "OPENCODE_API_KEY"
    assert reg.get("kilo").api_key_env == "KILO_API_KEY"


def test_diff_viewer_unified_and_side_by_side() -> None:
    diff = "--- a/router.py\n+++ b/router.py\n@@ -1,2 +1,2 @@\n-return a\n+return b\n"
    buf_narrow = StringIO()
    Console(file=buf_narrow, width=80).print(render_diff_viewer(diff, HELIOS_DARK, width=80))
    assert "- return a" in buf_narrow.getvalue()
    assert "+ return b" in buf_narrow.getvalue()

    buf_wide = StringIO()
    Console(file=buf_wide, width=140).print(render_diff_viewer(diff, HELIOS_DARK, width=140))
    assert "- return a" in buf_wide.getvalue()
    assert "+ return b" in buf_wide.getvalue()


@pytest.mark.asyncio
async def test_helios_tui_app_palette_approval_scrolling_and_cancellation(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    SessionStore(tmp_path).save(WorkingMemory(goal="Earlier task"), BudgetGuard(), session_id="sess_prev")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "mock-model",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps({"path": "app.py", "old_text": "x = 1", "new_text": "x = 2"}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))
    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="prompt_writes")
    app = HeliosTUIApp(loop=loop, console=Console(file=StringIO(), width=120))

    # Preserves typed text when opening Ctrl+P palette
    app.handle_key("h")
    app.handle_key("i")
    app.handle_key("CTRL_P")
    assert app.state.active_popup == "palette"
    assert app.state.composer.text == "hi"
    app.handle_key("ESC")
    assert app.state.active_popup == "none"
    assert app.state.composer.text == "hi"

    # Toggle mode via palette action
    app.execute_palette_action("toggle_mode")
    assert app.loop.mode == "plan"
    assert app.state.mode == "plan"
    app.execute_palette_action("toggle_mode")
    assert app.loop.mode == "act"

    # Session picker
    app.execute_palette_action("resume_session")
    assert app.state.active_popup == "sessions"
    app.handle_key("ENTER")
    assert app.state.session_id == "sess_prev"

    # Approval card defaults to Reject (safest), can approve via LEFT + ENTER
    approval_task = asyncio.create_task(
        app._on_approval_request(type("TC", (), {"name": "edit_file", "arguments": {"path": "app.py"}})())
    )
    await asyncio.sleep(0.01)
    assert app.state.active_popup == "approval"
    assert app.state.approval_dialog is not None
    assert app.state.approval_dialog.selected_option == "reject"
    app.handle_key("LEFT")
    assert app.state.approval_dialog.selected_option == "approve"
    app.handle_key("ENTER")
    assert await approval_task is True

    # Tool expansion & manual scroll
    app.state.handle_event(AgentEvent(type="tool_call", turn=1, data={"id": "t1", "name": "read_file", "arguments": {"path": "app.py"}}))
    app.state.handle_event(AgentEvent(type="tool_result", turn=1, data={"id": "t1", "name": "read_file", "is_error": False, "output_preview": "1: x = 1"}))
    app.handle_key("CTRL_E")
    assert app.state.turns[-1].tools[0].expanded is True

    app.handle_key("PGUP")
    assert app.state.user_scrolled_manually is True
    app.handle_key("PGDN")
    assert app.state.user_scrolled_manually is False

    # Render full TUI v2 with conflict alert
    app.state.conflict_alert = "REQ-001: zero-cost conflict"
    buf = StringIO()
    Console(file=buf, width=120).print(render_tui_v2(app.state, width=120, height=40))
    assert "Requirement conflict" in buf.getvalue()


def test_decode_msvcrt_key_prevents_hp_and_escape_sequence_leaks() -> None:
    class FakeMsvcrt:
        def __init__(self, chars: list[str], kbhit_seq: list[bool] | None = None) -> None:
            self.chars = list(chars)
            self.kbhit_seq = list(kbhit_seq) if kbhit_seq is not None else None

        def kbhit(self) -> bool:
            if self.kbhit_seq is not None and self.kbhit_seq:
                return self.kbhit_seq.pop(0)
            return len(self.chars) > 0

        def getwch(self) -> str:
            return self.chars.pop(0)

    # Even if kbhit() returns False right after '\xe0', Up/Down ('H'/'P') must not leak as letters
    fake_up = FakeMsvcrt(["H"], kbhit_seq=[False])
    assert HeliosTUIApp._decode_msvcrt_key("\xe0", fake_up) == "UP"
    assert fake_up.chars == []

    fake_down = FakeMsvcrt(["P"], kbhit_seq=[False])
    assert HeliosTUIApp._decode_msvcrt_key("\x00", fake_down) == "DOWN"
    assert fake_down.chars == []

    # Standalone ESC vs VT CSI / SS3 sequences (including focus/function keys)
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", FakeMsvcrt([])) == "ESC"
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", FakeMsvcrt(["[", "A"])) == "UP"
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", FakeMsvcrt(["[", "B"])) == "DOWN"
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", FakeMsvcrt(["[", "5", "~"])) == "PGUP"
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", FakeMsvcrt(["[", "I"])) is None
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", FakeMsvcrt(["O", "H"])) == "HOME"
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", FakeMsvcrt(["O", "P"])) is None
    assert HeliosTUIApp._decode_msvcrt_key("\x1b", FakeMsvcrt(["[", "1", ";", "2", "B"])) == "DOWN"


def test_ctrl_p_model_picker_keyboard_navigation_and_scroll(tmp_path: Path) -> None:
    import os
    import httpx
    from agent_cli.core.loop import AgentLoop
    from agent_cli.core.providers import ProviderConfigStore
    from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )

    # Preserve typed composer text while opening Ctrl+P -> Switch model
    for ch in "hello":
        app.handle_key(ch)
    app.handle_key("CTRL_P")
    assert app.state.active_popup == "palette"
    app.handle_key("ENTER")  # switch_model is first action
    assert app.state.active_popup == "model"

    # Populate 12 local free models to test scrolling past 8 visible rows
    reg = ProviderRegistry(cache_path=tmp_path / "p.json")
    families = [
        "deepseek-coder:6.7b",
        "qwen2.5-coder:7b",
        "codestral:22b",
        "glm-4:9b",
        "kimi-dev:7b",
        "nemotron-mini:4b",
        "gpt-oss:20b",
        "gemma2:9b",
        "llama3.1:8b",
        "mistral:7b",
        "cohere-command:7b",
        "phi4:14b",
    ]
    for fid in families:
        reg.register_manual_model(DiscoveredModel(id=fid, provider_id="ollama", is_local=True, source="manual"))
    app.state.model_picker = ModelPickerState.from_registry_and_catalog(reg, [], free_only=True)

    # Initial selection = 0
    assert app.state.model_picker.selected_idx == 0
    first_model = app.state.model_picker.selected()
    assert first_model is not None

    # Press DOWN 9 times (past 8-item page) and verify visible highlight + details update
    for _ in range(9):
        app.handle_key("DOWN")
    assert app.state.model_picker.selected_idx == 9
    sel9 = app.state.model_picker.selected()
    assert sel9 is not None and sel9.model_id != first_model.model_id

    buf = StringIO()
    Console(file=buf, width=100).print(render_tui_v2(app.state, width=100, height=30))
    rendered = buf.getvalue()
    assert f"> ollama · {sel9.model_id}" in rendered or f"> Ollama (Local) · {sel9.model_id}" in rendered

    # UP, HOME, END, PGDN, PGUP
    app.handle_key("UP")
    assert app.state.model_picker.selected_idx == 8
    app.handle_key("END")
    assert app.state.model_picker.selected_idx == 11
    app.handle_key("HOME")
    assert app.state.model_picker.selected_idx == 0
    app.handle_key("PGDN")
    assert app.state.model_picker.selected_idx == 8
    app.handle_key("PGUP")
    assert app.state.model_picker.selected_idx == 0

    # Typing search query filters & resets selection; Backspace restores; empty query handled
    for ch in "qwen":
        app.handle_key(ch)
    assert len(app.state.model_picker.filtered()) == 1
    assert app.state.model_picker.selected() is not None
    assert app.state.model_picker.selected().model_id == "qwen2.5-coder:7b"
    app.handle_key("ENTER")
    assert app.state.active_popup == "none"
    assert app.state.model_name == "qwen2.5-coder:7b"
    assert app.loop.router.routes[TaskRole.CODING].model == "qwen2.5-coder:7b"
    assert app.loop.router.routes[TaskRole.PLANNING].model == "qwen2.5-coder:7b"
    assert app.state.composer.text == "hello"

    # Re-open, test empty search + ESC preserves prompt + resize renders cleanly
    app.state.active_popup = "model"
    app.state.model_picker.set_query("nonexistent_xyz")
    assert app.state.model_picker.filtered() == []
    app.handle_key("ESC")
    assert app.state.active_popup == "none"
    assert app.state.composer.text == "hello"
    for w, h in ((80, 24), (160, 50)):
        out = StringIO()
        Console(file=out, width=w).print(render_tui_v2(app.state, width=w, height=h))
        assert "HELIOS" in out.getvalue()


@pytest.mark.asyncio
async def test_universal_free_model_ranking_and_keyless_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import httpx

    monkeypatch.delenv("POLLINATIONS_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if "11434/api/tags" in str(request.url):
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b"}]})
        if "kepler.ai.cloud.ovh.net" in str(request.url):
            return httpx.Response(200, json={"data": [{"id": "deepseek-r1-distill-llama-70b", "context_length": 131072}]})
        if "gen.pollinations.ai" in str(request.url):
            return httpx.Response(200, json=[{"name": "qwen-coder"}, {"name": "openai"}])
        return httpx.Response(404)

    reg = ProviderRegistry(cache_path=tmp_path / "p.json", transport=httpx.MockTransport(handler))
    discovered = await reg.discover_free_models(timeout_seconds=1.0)
    assert "ollama" in discovered
    assert "ovhcloud" in discovered
    assert "pollinations" not in discovered  # requires POLLINATIONS_API_KEY per gen.pollinations.ai docs

    cat_models = [
        CatalogModel(
            id="paid-model",
            name="Paid Model",
            catalog_provider_id="openai",
            helios_provider_id="openai",
            adapter_supported=True,
            is_local=False,
            context_window=128000,
            max_output_tokens=4096,
            tool_calling=True,
            reasoning=True,
            multimodal=False,
            pricing_known=True,
            input_cost_per_1m=2.5,
            output_cost_per_1m=10.0,
        ),
        CatalogModel(
            id="llama3.3:70b",
            name="Llama 3.3 70B",
            catalog_provider_id="ollama",
            helios_provider_id="ollama",
            adapter_supported=True,
            is_local=True,
            context_window=128000,
            max_output_tokens=4096,
            tool_calling=True,
            reasoning=False,
            multimodal=False,
            pricing_known=True,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
        ),
    ]
    picker = ModelPickerState.from_registry_and_catalog(reg, cat_models, free_only=True)
    by_id = {e.model_id: e for e in picker.entries}
    assert by_id["deepseek-r1-distill-llama-70b"].status_tag == "Free — No key"
    assert by_id["qwen2.5-coder:7b"].status_tag == "Local"
    assert by_id["llama3.3:70b"].status_tag == "Local — Not installed"
    # Paid model must never appear in Free filter
    free_ids = {e.model_id for e in picker.filtered()}
    assert "paid-model" not in free_ids
    assert "deepseek-r1-distill-llama-70b" in free_ids
    assert "qwen2.5-coder:7b" in free_ids
    # Verify all 5 access categories are accurately assigned
    assert by_id["deepseek-r1-distill-llama-70b"].access_category == "Free cloud — ready"
    assert by_id["qwen2.5-coder:7b"].access_category == "Local — installed"
    assert by_id["paid-model"].access_category == "Paid cloud"
    assert by_id["llama3.3:70b"].access_category == "Unverified or unavailable"


def test_in_tui_free_key_onboarding_masks_secret_and_connects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import httpx
    from agent_cli.core.loop import AgentLoop
    from agent_cli.core.providers import ProviderConfigStore
    from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )

    reg = ProviderRegistry(cache_path=tmp_path / "p.json")
    cat_models = [
        CatalogModel(
            id="llama-3.3-70b-versatile",
            name="Llama 3.3 70B",
            catalog_provider_id="groq",
            helios_provider_id="groq",
            adapter_supported=True,
            is_local=False,
            context_window=128000,
            max_output_tokens=4096,
            tool_calling=True,
            reasoning=False,
            multimodal=False,
            pricing_known=True,
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
        )
    ]
    app.state.model_picker = ModelPickerState.from_registry_and_catalog(reg, cat_models, free_only=True)
    assert app.state.model_picker.selected() is not None
    assert app.state.model_picker.selected().access_category == "Free cloud — setup required"

    # Pressing ENTER on unconfigured free-tier model opens connect_key onboarding popup
    app.state.active_popup = "model"
    app.handle_key("ENTER")
    assert app.state.active_popup == "connect_key"
    assert app.state.connect_key.api_key_env == "GROQ_API_KEY"
    assert "console.groq.com" in app.state.connect_key.signup_url

    # Type secret key and verify rendered output masks it
    secret_val = "gsk_test_secret_12345"
    for ch in secret_val:
        app.handle_key(ch)
    buf = StringIO()
    Console(file=buf, width=100).print(render_tui_v2(app.state, width=100, height=30))
    rendered = buf.getvalue()
    assert secret_val not in rendered
    assert "*" * len(secret_val) in rendered

    # Submit key -> sets env var, clears connect_key input, closes popup
    app.handle_key("ENTER")
    assert app.state.active_popup == "none"
    assert app.state.connect_key.key_input == ""
    assert os.environ.get("GROQ_API_KEY") == secret_val


def test_tui_new_popups_providers_policy_usage_save_clear_help(tmp_path: Path) -> None:
    import httpx
    from agent_cli.core.loop import AgentLoop
    from agent_cli.core.providers import ProviderConfigStore
    from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )

    # Providers manager popup
    app.execute_palette_action("manage_providers")
    assert app.state.active_popup == "providers"
    assert app.state.mascot_caption == "Checking providers & keys"
    app.state.show_mascot_expanded = True
    buf = StringIO()
    Console(file=buf, width=120).print(render_tui_v2(app.state, width=120, height=35))
    out_pm = buf.getvalue()
    assert "Providers & API Keys" in out_pm
    assert "Checking" in out_pm and "providers" in out_pm
    app.handle_key("DOWN")
    app.handle_key("ESC")
    assert app.state.active_popup == "none"

    # Routing policy cycle
    assert app.state.routing_policy_label == "Free First"
    app.execute_palette_action("cycle_routing_policy")
    assert app.state.routing_policy_label == "Best Perf"
    assert app.state.mascot_caption == "Policy: Best Perf"
    app.execute_palette_action("cycle_routing_policy")
    assert app.state.routing_policy_label == "Manual"
    app.execute_palette_action("cycle_routing_policy")
    assert app.state.routing_policy_label == "Local Only"

    # Usage dashboard popup
    app.execute_palette_action("usage_dashboard")
    assert app.state.active_popup == "usage"
    buf = StringIO()
    Console(file=buf, width=120).print(render_tui_v2(app.state, width=120, height=35))
    assert "Local Usage & Daily Limits" in buf.getvalue()
    app.handle_key("ESC")

    # Help popup
    app.execute_palette_action("show_help")
    assert app.state.active_popup == "help"
    buf = StringIO()
    Console(file=buf, width=120).print(render_tui_v2(app.state, width=120, height=35))
    assert "HELIOS Help" in buf.getvalue()
    app.handle_key("ENTER")
    assert app.state.active_popup == "none"

    # Save & clear session
    app.state.add_user_message("test message")
    app.execute_palette_action("save_session")
    assert app.session_store.list_sessions()
    app.execute_palette_action("clear_chat")
    assert any("fresh conversation" in t.content.lower() for t in app.state.turns)


def test_mascot_tracks_cursor_movement(tmp_path: Path) -> None:
    import httpx
    from agent_cli.core.loop import AgentLoop
    from agent_cli.core.providers import ProviderConfigStore
    from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )
    app.state.show_mascot_expanded = True

    app.handle_key("LEFT")
    assert app.state.compact_mascot_face() == "[◄_◄]"
    app.handle_key("RIGHT")
    assert app.state.compact_mascot_face() == "[►_►]"
    app.handle_key("UP")
    assert app.state.compact_mascot_face() == "[▲_▲]"
    app.handle_key("DOWN")
    assert app.state.compact_mascot_face() == "[▼_▼]"

    # Expanded mascot shifts horizontally based on cursor look
    app.handle_key("RIGHT")
    out_r = StringIO()
    Console(file=out_r, width=100).print(render_tui_v2(app.state, width=100, height=30))
    assert "►_►" in out_r.getvalue()

    # Checkpoints, lessons, reindex, and reduced motion toggle
    app.execute_palette_action("view_checkpoints")
    assert app.state.active_popup == "checkpoints"
    out_cp = StringIO()
    Console(file=out_cp, width=100).print(render_tui_v2(app.state, width=100, height=30))
    assert "Time Machine Checkpoints" in out_cp.getvalue()
    app.handle_key("ESC")

    app.execute_palette_action("view_lessons")
    assert app.state.active_popup == "lessons"
    out_ls = StringIO()
    Console(file=out_ls, width=100).print(render_tui_v2(app.state, width=100, height=30))
    assert "Requirements & Failure DNA" in out_ls.getvalue()
    app.handle_key("ESC")

    app.execute_palette_action("reindex_project")
    assert any("re-indexed" in t.content.lower() for t in app.state.turns)

    app.execute_palette_action("toggle_motion")
    assert app.state.reduced_motion is True
    app.execute_palette_action("toggle_motion")
    assert app.state.reduced_motion is False


def test_long_assistant_reply_keeps_composer_and_status_pinned(tmp_path: Path) -> None:
    import httpx
    from agent_cli.core.loop import AgentEvent, AgentLoop
    from agent_cli.core.providers import ProviderConfigStore
    from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=100),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )
    app.state.add_user_message("what can u do")
    long_reply = "\n".join(f"Line {i}: capability description" for i in range(1, 61))
    app.state.handle_event(AgentEvent(type="token", turn=1, data={"text": long_reply}))

    buf = StringIO()
    Console(file=buf, width=100).print(render_tui_v2(app.state, width=100, height=24))
    out = buf.getvalue()
    assert "HELIOS" in out
    assert "Line 60" in out
    assert "Ask HELIOS anything" in out
    assert "Ctrl+P Actions" in out
    assert len(out.splitlines()) <= 25
