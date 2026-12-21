"""Minimalist conversation-first renderer for HELIOS TUI v2."""

from __future__ import annotations

from rich.align import Align
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.segment import Segment
from rich.table import Table
from rich.text import Text


class _ViewportLines:
    """Clips rendered Rich lines to a fixed height while preserving full styling."""

    def __init__(self, lines: list[list[Segment]]) -> None:
        self._lines = lines

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        for line in self._lines:
            yield from line
            yield Segment.line()


def _measure_lines(renderable: RenderableType, width: int) -> list[list[Segment]]:
    measurer = Console(width=max(20, width), force_terminal=True, color_system="truecolor")
    return measurer.render_lines(renderable, measurer.options.update_width(max(20, width)), pad=False)

from agent_cli.core.mission_control import MissionState
from agent_cli.tui.diff_viewer import render_diff_viewer
from agent_cli.tui.panels import render_nav_sidebar, render_right_sidebar
from agent_cli.tui.state import TUIStateManager
from agent_cli.tui.theme import HeliosTheme, get_theme


def _status_dot(state: MissionState, theme: HeliosTheme) -> tuple[str, str]:
    if state == MissionState.IDLE:
        return "●", theme.success
    if state == MissionState.COMPLETED:
        return "◉", theme.success
    if state == MissionState.BLOCKED:
        return "⚠", theme.error
    if state == MissionState.WAITING_FOR_APPROVAL:
        return "◔", theme.warning
    return "◌", theme.primary


def render_header(state: TUIStateManager, theme: HeliosTheme, width: int) -> Table:
    grid = Table.grid(expand=True)
    grid.add_column(ratio=1)
    grid.add_column(justify="right")

    left = Text()
    left.append("  ✦ HELIOS", style=f"bold {theme.primary}")
    if width >= 100:
        left.append("   ● Online", style=theme.mint)
        left.append(f"   [{state.routing_policy_label}]", style=f"bold {theme.purple}")
    elif width >= 90 and state.session_id != "interactive":
        left.append(f"  {state.session_id}", style=theme.muted)

    dot, dot_style = _status_dot(state.mission_state, theme)
    right = Text()
    face = state.compact_mascot_face()
    if face and width >= 80:
        right.append(f"{face}  ", style=theme.primary)
    right.append(f"{dot} {state.mission_state.value}", style=dot_style)
    if width >= 100:
        right.append("   Ctrl+P Models  ", style=theme.muted)
    else:
        right.append("  ", style=dot_style)

    grid.add_row(left, right)
    return grid


def render_idle_hero(state: TUIStateManager, theme: HeliosTheme) -> RenderableType:
    """Centered sleek HELIOS robot mascot and welcome prompt."""
    face = state.compact_mascot_face() or "[◉_◉]"
    inner = face.strip("[]")
    parts = inner.split("_")
    left_eye = parts[0][0] if parts and parts[0] else "◉"
    right_eye = parts[1][0] if len(parts) > 1 and parts[1] else left_eye
    if len(left_eye) != 1 or len(right_eye) != 1:
        left_eye, right_eye = "◉", "◉"

    if state.cursor_look_x < 0 and not state.reduced_motion:
        eyes_row = f" {left_eye}   {right_eye}   "
    elif state.cursor_look_x > 0 and not state.reduced_motion:
        eyes_row = f"   {left_eye}   {right_eye} "
    else:
        eyes_row = f"  {left_eye}   {right_eye}  "

    antenna = "✧" if (state.mascot_tick % 2 == 1 and not state.reduced_motion) else "✦"
    robot = Text(justify="center")
    robot.append("\n")
    robot.append(f"        {antenna}        \n", style=f"bold {theme.mint}")
    robot.append("      ╭─┴─╮      \n", style=f"bold {theme.primary}")
    robot.append("   ╭──┴───┴──╮   \n", style=f"bold {theme.primary}")
    robot.append("  ▐│", style=theme.muted)
    robot.append(eyes_row, style=f"bold {theme.mint}")
    robot.append("│▌  \n", style=theme.muted)
    robot.append("  ▐│", style=theme.muted)
    robot.append("   ───   ", style=f"bold {theme.primary}")
    robot.append("│▌  \n", style=theme.muted)
    robot.append("   ╰───┬─┬───╯   \n", style=f"bold {theme.primary}")
    robot.append("   ╱ ╭┤ ", style=theme.primary)
    robot.append("H", style=f"bold {theme.purple}")
    robot.append(" ├╮ ╲   \n", style=theme.primary)
    robot.append("     ╰─╯ ╰─╯     \n\n", style=theme.muted)
    robot.append("What are we building?\n", style=f"bold {theme.text}")
    robot.append("Describe a task or explore your project.\n\n", style=theme.muted)
    return Align.center(robot)


def render_conversation(state: TUIStateManager, theme: HeliosTheme, max_height: int) -> list[RenderableType]:
    if not state.turns:
        return [render_idle_hero(state, theme)]

    blocks: list[RenderableType] = []
    for turn in state.turns:
        if turn.role == "user":
            hdr = Text()
            hdr.append("\n  You\n", style=f"bold {theme.muted}")
            for ln in turn.content.splitlines() or [""]:
                hdr.append(f"  {ln}\n", style=theme.text)
            blocks.append(hdr)
        elif turn.role == "notice":
            note = Text()
            note.append(f"\n  {turn.content}\n", style=theme.warning)
            blocks.append(note)
        else:
            hdr = Text()
            hdr.append("\n  ✦ Helios", style=f"bold {theme.primary}")
            if turn.provider_model_label:
                hdr.append(f"  ({turn.provider_model_label})", style=theme.muted)
            blocks.append(hdr)
            if turn.content.strip():
                blocks.append(Markdown(turn.content.strip()))
            if turn.tools:
                if state.tools_expanded:
                    for tool in turn.tools:
                        icon = "✓" if tool.status == "done" else ("✗" if tool.status == "error" else "◌")
                        style = (
                            theme.success
                            if tool.status == "done"
                            else (theme.error if tool.status == "error" else theme.primary)
                        )
                        row_txt = Text()
                        row_txt.append(f"    {icon} ", style=style)
                        row_txt.append(tool.label, style=theme.text if tool.status == "error" else theme.muted)
                        if tool.detail:
                            row_txt.append(f"\n      {tool.detail[:180]}", style=theme.muted)
                        blocks.append(row_txt)
                else:
                    # Group consecutive completed tool calls and collapse recovered errors
                    last_done_idx: dict[str, int] = {}
                    for i, t in enumerate(turn.tools):
                        if t.status == "done":
                            last_done_idx[t.name] = i

                    recovered_counts: dict[str, int] = {}
                    done_run = 0

                    def _flush_done() -> None:
                        nonlocal done_run
                        if done_run > 0:
                            noun = "call" if done_run == 1 else "calls"
                            summary = Text()
                            summary.append(
                                f"    ▸ ✓ {done_run} tool {noun} completed  (Ctrl+E to expand)",
                                style=theme.muted,
                            )
                            blocks.append(summary)
                            done_run = 0

                    for i, tool in enumerate(turn.tools):
                        if tool.status == "done":
                            done_run += 1
                        elif tool.status == "error" and last_done_idx.get(tool.name, -1) > i:
                            # Recovered later in the same turn by the same tool
                            recovered_counts[tool.name] = recovered_counts.get(tool.name, 0) + 1
                        else:
                            _flush_done()
                            icon = "✗" if tool.status == "error" else "◌"
                            style = theme.error if tool.status == "error" else theme.primary
                            row_txt = Text()
                            row_txt.append(f"    {icon} ", style=style)
                            row_txt.append(tool.label, style=theme.text if tool.status == "error" else theme.muted)
                            if tool.status == "error" and tool.detail:
                                row_txt.append(f"\n      {tool.detail[:180]}", style=theme.error)
                            blocks.append(row_txt)
                    _flush_done()
                    for tname, cnt in recovered_counts.items():
                        rword = "retry" if cnt == 1 else "retries"
                        blocks.append(
                            Text(
                                f"    ▸ ✓ {tname} completed after {cnt} {rword}  (Ctrl+E to expand)",
                                style=theme.success,
                            )
                        )

    if state.conflict_alert:
        blocks.append(
            Panel(
                Text(f"⚠ Requirement conflict: {state.conflict_alert}\nClarification required.", style=theme.warning),
                border_style=theme.warning,
                padding=(0, 1),
            )
        )
    if state.courtroom_verdict and (state.files_modified or "ACCEPTED" not in state.courtroom_verdict):
        blocks.append(
            Text(f"  Courtroom verdict: {state.courtroom_verdict}", style=theme.muted)
        )
    if state.files_modified:
        mod_lines = Text()
        for f in state.files_modified[-5:]:
            mod_lines.append(f"  ~ {f}\n", style=theme.success)
        blocks.append(
            Panel(
                mod_lines,
                title="Modified files",
                border_style=theme.border,
                padding=(0, 1),
            )
        )
    return blocks


def render_composer(state: TUIStateManager, theme: HeliosTheme) -> list[RenderableType]:
    items: list[RenderableType] = []

    if state.composer.suggestions:
        sug = Text()
        for idx, item in enumerate(state.composer.suggestions):
            prefix = "  > " if idx == state.composer.suggestion_idx else "    "
            st = f"bold {theme.primary}" if idx == state.composer.suggestion_idx else theme.muted
            sug.append(f"{prefix}{item}\n", style=st)
        items.append(Panel(sug, border_style=theme.border, padding=(0, 1)))

    c = state.composer
    visible_lines = c.lines[-c.max_visible_lines :]
    comp_txt = Text()
    if len(c.lines) == 1 and not c.lines[0]:
        comp_txt.append("Ask HELIOS anything...", style=theme.muted)
    else:
        for idx, ln in enumerate(visible_lines):
            if idx > 0:
                comp_txt.append("\n")
            comp_txt.append(ln, style=theme.text)
        comp_txt.append("█", style=theme.primary)

    accent = theme.mode_accent(state.mode)
    mode_label = "Plan" if state.mode.lower() == "plan" else "Build"
    meta_row = Table.grid(expand=True)
    meta_row.add_column(ratio=1)
    meta_row.add_column(justify="right")
    meta_row.add_row(
        Text(f"● {mode_label}", style=f"bold {accent}"),
        Text(f"{state.model_name} ▾", style=theme.muted),
    )

    items.append(
        Panel(
            Group(comp_txt, Text(""), meta_row),
            border_style=theme.border,
            padding=(0, 2),
        )
    )
    return items


def render_status_bar(state: TUIStateManager, theme: HeliosTheme, width: int) -> Table:
    bar = Table.grid(expand=True)
    bar.add_column(ratio=1)
    bar.add_column(justify="right")

    left = Text(f"  {state.workspace_label}", style=theme.muted)
    left.append(f"  │  {state.routing_policy_label}", style=theme.primary)
    if state.turns:
        tok_k = f"{state.total_tokens / 1000:.1f}k" if state.total_tokens >= 1000 else str(state.total_tokens)
        left.append(f"  │  {tok_k} tok  │  {len(state.files_modified)} files", style=theme.muted)
        if state.pricing_known and state.known_cost_usd is not None:
            left.append(f"  │  ${state.known_cost_usd:.4f}", style=theme.success)
        else:
            left.append("  │  Pricing: unknown", style=theme.muted)
    if state.has_new_messages_below:
        left.append("  │  ↓ New messages below (End)", style=f"bold {theme.mint}")
    elif state.scroll_offset > 0:
        left.append("  │  ↑ Scrolled (End)", style=theme.warning)
    focus_lbl = "Chat" if state.focus_area == "conversation" else "Input"
    left.append(f"  │  Focus:{focus_lbl}", style=theme.purple if state.focus_area == "conversation" else theme.muted)

    right = Text("Ctrl+P Actions  ", style=theme.muted)
    bar.add_row(left, right)
    return bar


def render_active_popup(state: TUIStateManager, theme: HeliosTheme, width: int) -> RenderableType | None:
    if state.active_popup == "palette":
        txt = Text()
        txt.append(f"Search: {state.palette.query or ''}\n\n", style=theme.text)
        actions, start, active_idx = state.palette.visible_window(10)
        for offset, act in enumerate(actions):
            idx = start + offset
            sel = idx == active_idx
            prefix = " > " if sel else "   "
            st = f"bold {theme.primary}" if sel else theme.text
            txt.append(f"{prefix}{act.label}", style=st)
            if act.hint and width >= 85:
                txt.append(f"  ({act.hint})", style=theme.muted)
            txt.append("\n")
        txt.append("\n↑↓ Navigate   Enter Select   Esc Close", style=theme.muted)
        return Panel(txt, title="HELIOS Actions", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "model":
        txt = Text()
        txt.append(f"Search: {state.model_picker.query or ''}", style=theme.text)
        if state.model_picker.loading:
            txt.append("  (fetching models...)", style=theme.muted)
        txt.append("\n")
        for tab_id, tab_label in (
            ("free", "Free"),
            ("connected", "Connected"),
            ("local", "Local"),
            ("verified", "Verified"),
            ("all", "All"),
        ):
            is_tab = state.model_picker.filter_tab == tab_id
            txt.append(
                f" [{tab_label}] " if is_tab else f"  {tab_label}  ",
                style=f"bold {theme.primary}" if is_tab else theme.muted,
            )
        txt.append("\n\n")
        all_items = state.model_picker.filtered()
        vis_items, start, active_idx = state.model_picker.visible_window(8)
        if not vis_items:
            if state.model_picker.filter_tab == "local":
                txt.append(
                    "  No running local Ollama/LM Studio models detected.\n"
                    "  Install Ollama (https://ollama.com) and run: ollama pull qwen2.5-coder:7b\n",
                    style=theme.muted,
                )
            else:
                txt.append("  No matching models. Press Tab to switch filter or Ctrl+F for All.\n", style=theme.muted)
        for offset, m in enumerate(vis_items):
            idx = start + offset
            sel = idx == active_idx
            prefix = " > " if sel else "   "
            st = f"bold {theme.primary}" if sel else theme.text
            txt.append(f"{prefix}{m.display_name}", style=st)
            txt.append(f"  [{m.status_tag} · {m.pricing_label}]\n", style=theme.muted if not sel else theme.primary)
        if len(all_items) > len(vis_items):
            txt.append(
                f"  ({start + 1}-{start + len(vis_items)} of {len(all_items)})\n",
                style=theme.muted,
            )
        chosen = state.model_picker.selected()
        if chosen:
            note = f" ({chosen.restriction_reason})" if chosen.restriction_reason else ""
            txt.append(
                f"\nGroup: {chosen.access_category}{note}\n"
                f"Context: {chosen.context_window:,} │ Tools: {'Yes' if chosen.tool_calling else 'No'} │ Pricing: {chosen.pricing_label}\n",
                style=theme.muted,
            )
        txt.append("↑↓ Navigate   Tab Filter   Enter Select   Esc Close", style=theme.muted)
        return Panel(txt, title="Select Model", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "nvidia_welcome":
        from agent_cli.core.nvidia_onboarding import (
            NVIDIA_API_KEY_URL,
            NVIDIA_DISCLAIMER,
            NVIDIA_EXPLORE_URL,
            NVIDIA_ONBOARDING_BENEFITS,
            NVIDIA_SETUP_STEPS,
        )
        from agent_cli.tui.popups import NVIDIA_WELCOME_ACTIONS

        nv_green = "#76B900" if theme.name != "terminal-native" else theme.success
        nw = state.nvidia_welcome
        txt = Text()
        txt.append("▲ NVIDIA NIM", style=f"bold {nv_green}")
        txt.append("  ·  Recommended Free Hosted API\n", style=theme.muted)

        if nw.show_guide:
            txt.append("Connect Your NVIDIA NIM API Key\n", style=f"bold {theme.text}")
            txt.append(
                "Use an NVIDIA Endpoints API key (not an NGC personal key).\n\n",
                style=theme.warning,
            )
            for step in NVIDIA_SETUP_STEPS:
                txt.append(f"  {step}\n", style=theme.text)
            if nw.discovered_models:
                txt.append("\nDiscovered endpoints:\n", style=f"bold {nv_green}")
                for mid, label in nw.discovered_models[:3]:
                    txt.append(f"  • {mid}  [{label}]\n", style=theme.muted)
        else:
            txt.append("Get Free AI API Access with NVIDIA NIM\n", style=f"bold {theme.text}")
            if width < 85:
                txt.append(
                    "Connect a free-endpoint NVIDIA NIM API key (not every model is free).\n",
                    style=theme.text,
                )
                for benefit in NVIDIA_ONBOARDING_BENEFITS[:3]:
                    txt.append("  ✓ ", style=f"bold {nv_green}")
                    txt.append(f"{benefit}\n", style=theme.text)
                txt.append(f"{NVIDIA_DISCLAIMER}\n", style=theme.muted)
            else:
                txt.append(
                    "Discover powerful AI models with NVIDIA NIM's free serverless API endpoints "
                    "for development. Connect your API key and start using supported models in HELIOS.\n",
                    style=theme.text,
                )
                txt.append(
                    'API Catalog marks eligible models as "Free Endpoint" — not every NVIDIA model is free.\n\n',
                    style=theme.muted,
                )
                for benefit in NVIDIA_ONBOARDING_BENEFITS:
                    txt.append("  ✓ ", style=f"bold {nv_green}")
                    txt.append(f"{benefit}\n", style=theme.text)
                txt.append(f"\n{NVIDIA_DISCLAIMER}\n", style=theme.muted)
                txt.append(
                    "Hosted free endpoints differ from downloadable models and self-hosted NIM deployments.\n",
                    style=theme.muted,
                )
                if width >= 100:
                    txt.append(f"Key: {NVIDIA_API_KEY_URL}  |  Catalog: {NVIDIA_EXPLORE_URL}\n", style=theme.muted)

        if nw.status_message:
            txt.append(f"\n{nw.status_message}\n", style=f"bold {nv_green}")

        if width >= 85:
            txt.append("\n")
        for idx, (aid, label) in enumerate(NVIDIA_WELCOME_ACTIONS):
            selected = idx == nw.selected_idx
            prefix = "▸ " if selected else "  "
            is_primary = aid == "get_key"
            if selected:
                style = f"bold {nv_green}" if is_primary else f"bold {theme.primary}"
            else:
                style = theme.text if is_primary else theme.muted
            txt.append(f"{prefix}[{label}]", style=style)
            txt.append("  " if idx in (0, 2, 3) and width >= 100 else "\n")
        if width >= 85:
            txt.append("\n")
        txt.append("↑↓ Select   Enter Confirm   G Guide   Esc Close", style=theme.muted)
        return Panel(
            txt,
            title="Welcome to HELIOS",
            border_style=nv_green,
            padding=(0, 1),
        )

    if state.active_popup == "connect_key":
        ck = state.connect_key
        txt = Text()
        txt.append(f"Provider: {ck.provider_name} ({ck.provider_id})\n", style=f"bold {theme.text}")
        txt.append(f"Model:    {ck.model_id}\n", style=theme.text)
        if ck.signup_url:
            txt.append(f"Free Key: {ck.signup_url}\n", style=theme.primary)
        txt.append(f"Env Var:  {ck.api_key_env}\n", style=theme.muted)
        if ck.provider_id == "nvidia":
            txt.append(
                "Note:     Use your NVIDIA Endpoints API key (not an NGC personal key).\n",
                style=theme.warning,
            )
        txt.append("\n")
        masked = "*" * len(ck.key_input)
        txt.append(f"API Key:  {masked}_\n", style=f"bold {theme.text}")
        rem_box = "[x]" if ck.remember_key else "[ ]"
        rem_desc = "Remember this key (Windows Credential Manager)" if ck.remember_key else "Session only (cleared on exit)"
        txt.append(f"Storage:  {rem_box} {rem_desc}\n", style=theme.primary if ck.remember_key else theme.warning)
        if ck.verification_status:
            vstyle = theme.success if ck.verification_status == "Connected" else theme.warning
            txt.append(f"\nStatus:   {ck.verification_status}", style=f"bold {vstyle}")
            if ck.verification_message:
                txt.append(f" — {ck.verification_message}", style=vstyle)
            txt.append("\n")
        if ck.error_message:
            txt.append(f"\n{ck.error_message}\n", style=theme.error)
        txt.append("\nTab Toggle Remember   Enter Save & Verify   Ctrl+O Signup URL   Esc Back", style=theme.muted)
        border = "#76B900" if (ck.provider_id == "nvidia" and theme.name != "terminal-native") else theme.primary
        return Panel(txt, title="Connect Free Provider", border_style=border, padding=(0, 1))

    if state.active_popup == "providers":
        txt = Text()
        vis_items, start, active_idx = state.provider_manager.visible_window(10)
        badge_map = {
            "keyless": ("● Keyless Free", theme.success),
            "connected": ("● Connected", theme.success),
            "local": ("● Local", theme.primary),
            "needs_key": ("○ Needs key", theme.warning),
        }
        for offset, p in enumerate(vis_items):
            idx = start + offset
            sel = idx == active_idx
            prefix = " > " if sel else "   "
            label_txt, label_style = badge_map.get(p.status, (p.status, theme.muted))
            txt.append(f"{prefix}{p.name:<24} ", style=f"bold {theme.primary}" if sel else theme.text)
            txt.append(f"{label_txt:<16}", style=label_style)
            if p.api_key_env and width >= 90:
                txt.append(f"  {p.api_key_env}", style=theme.muted)
            txt.append("\n")
        txt.append("\n↑↓ Navigate   Enter Connect Key   D Disconnect   Esc Close", style=theme.muted)
        return Panel(txt, title="Providers & API Keys", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "usage":
        dash = state.usage_dashboard_data or {}
        st = dash.get("stats") or {}
        lim = dash.get("limits") or {}
        txt = Text()
        date_val = st.get("date", "unknown")
        reset_val = dash.get("reset_schedule", "unknown")
        req_val = st.get("requests_today")
        req_lim = lim.get("daily_request_limit")
        tok_val = st.get("tokens_used")
        tok_lim = lim.get("daily_token_limit")
        cost_val = st.get("known_cost_usd")
        txt.append(f"Date: {date_val}   Resets: {reset_val}\n\n", style=theme.text)
        txt.append(
            f"Requests:  {req_val if req_val is not None else 'unknown'} / {req_lim if req_lim is not None else 'unknown'} "
            f"(ok={st.get('successful_requests', 'unknown')}, failed={st.get('failed_requests', 'unknown')}, rate_limited={st.get('rate_limited_requests', 'unknown')})\n",
            style=theme.text,
        )
        txt.append(
            f"Tokens:    {f'{tok_val:,}' if isinstance(tok_val, int) else 'unknown'} / {f'{tok_lim:,}' if isinstance(tok_lim, int) else 'unknown'}\n",
            style=theme.text,
        )
        txt.append(
            f"Latency:   {dash.get('avg_latency_ms', 'unknown')} ms   │   Known cost: {f'${cost_val:.4f}' if isinstance(cost_val, (int, float)) else 'unknown'}\n",
            style=theme.text,
        )
        txt.append(
            "\nNote: Local HELIOS tracking only (does not reflect external provider quotas).\n",
            style=theme.muted,
        )
        txt.append("Enter / Esc Close", style=theme.muted)
        return Panel(txt, title="Local Usage & Daily Limits", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "help":
        txt = Text()
        txt.append("Keyboard Shortcuts\n", style=f"bold {theme.primary}")
        txt.append("  Ctrl+P        Open Command Palette (actions, models, providers)\n", style=theme.text)
        txt.append("  Ctrl+E        Expand / collapse tool output rows\n", style=theme.text)
        txt.append("  Ctrl+J        Insert newline in composer\n", style=theme.text)
        txt.append("  Ctrl+C        Cancel active task (or quit when idle)\n", style=theme.text)
        txt.append("  PgUp / PgDn   Scroll conversation history\n\n", style=theme.text)
        txt.append("Slash Commands\n", style=f"bold {theme.primary}")
        txt.append("  /plan  /act  /providers  /policy  /usage  /cost  /diff  /checkpoints  /lessons  /index  /review  /motion  /save  /clear  /help  /exit\n", style=theme.muted)
        txt.append("\nEnter / Esc Close", style=theme.muted)
        return Panel(txt, title="HELIOS Help", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "checkpoints":
        txt = Text()
        if not state.checkpoints_summary:
            txt.append("  (no saved checkpoints yet)\n", style=theme.muted)
        else:
            for line in state.checkpoints_summary[:12]:
                txt.append(f"  {line}\n", style=theme.text)
        txt.append("\nEnter / Esc Close", style=theme.muted)
        return Panel(txt, title="Time Machine Checkpoints", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "about":
        txt = Text()
        txt.append("HELIOS — Local-First AI Coding Agent\n\n", style=f"bold {theme.primary}")
        txt.append("• Multi-provider free-first model gateway\n", style=theme.text)
        txt.append("• Windows Credential Manager secure auth\n", style=theme.text)
        txt.append("• Project DNA, Intent Guardian, Failure DNA\n", style=theme.text)
        txt.append("• Local usage tracking & daily safety limits\n\n", style=theme.text)
        txt.append("Enter / Esc Close", style=theme.muted)
        return Panel(txt, title="About HELIOS", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "settings":
        txt = Text()
        txt.append(f"  Mode:           {state.mode.upper()}\n", style=theme.text)
        txt.append(f"  Routing Policy: {state.routing_policy_label}   [P to cycle]\n", style=theme.text)
        txt.append(f"  Theme:          {state.theme_name}   [T to toggle]\n", style=theme.text)
        txt.append(f"  Reduced Motion: {'ON' if state.reduced_motion else 'OFF'}   [M to toggle]\n\n", style=theme.text)
        txt.append("P Policy   T Theme   M Motion   Enter / Esc Close", style=theme.muted)
        return Panel(txt, title="HELIOS Settings", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "lessons":
        txt = Text()
        for line in state.lessons_summary[:16]:
            txt.append(f"  {line}\n", style=theme.text)
        txt.append("\nEnter / Esc Close", style=theme.muted)
        return Panel(txt, title="Requirements & Failure DNA", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "code_map":
        txt = Text()
        for line in (state.code_map_text or "(empty repository)").splitlines()[:20]:
            txt.append(f"  {line}\n", style=theme.text)
        txt.append("\nEnter / Esc Close", style=theme.muted)
        return Panel(txt, title="Code Intelligence Map", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "mission":
        txt = Text()
        for line in (state.mission_text or "No active mission.").splitlines()[:16]:
            txt.append(f"  {line}\n", style=theme.text)
        txt.append("\nEnter / Esc Close", style=theme.muted)
        return Panel(txt, title="Active Mission", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "sessions":
        txt = Text()
        txt.append(f"Search: {state.session_picker.query or ''}\n\n", style=theme.text)
        vis_sessions, start, active_idx = state.session_picker.visible_window(8)
        if not vis_sessions:
            txt.append("  (no saved sessions)\n", style=theme.muted)
        for offset, s in enumerate(vis_sessions):
            idx = start + offset
            sel = idx == active_idx
            prefix = " > " if sel else "   "
            txt.append(f"{prefix}{s.session_id} · {s.goal[:45]} ({s.total_tokens} tok)\n", style=f"bold {theme.primary}" if sel else theme.text)
        txt.append("\n↑↓ Navigate   Enter Resume   Esc Close", style=theme.muted)
        return Panel(txt, title="Recent Sessions", border_style=theme.primary, padding=(0, 1))

    if state.active_popup == "approval" and state.approval_dialog is not None:
        dlg = state.approval_dialog
        txt = Text()
        txt.append("HELIOS wants to execute:\n", style=theme.muted)
        txt.append(f"  {dlg.operation_preview}\n\n", style=f"bold {theme.text}")
        txt.append(f"Directory: {dlg.cwd}\n", style=theme.muted)
        if dlg.relevant_files:
            txt.append(f"Files:     {', '.join(dlg.relevant_files)}\n", style=theme.muted)
        txt.append(f"Purpose:   {dlg.purpose}\n", style=theme.text)
        txt.append(f"Policy:    {dlg.policy_note}\n\n", style=theme.warning)
        if dlg.show_details:
            txt.append(f"Details:   {dlg.raw_arguments}\n\n", style=theme.muted)

        for opt, label in (("approve", "Approve once"), ("reject", "Reject"), ("details", "View details")):
            sel = dlg.selected_option == opt
            style = f"bold {theme.primary}" if sel else theme.muted
            txt.append(f"  [{label}]" if sel else f"   {label} ", style=style)
        return Panel(txt, title="Approval Required", border_style=theme.warning, padding=(0, 1))

    if state.active_popup == "diff":
        return render_diff_viewer(state.diff_text, theme, width=width)

    return None


def render_tui_v2(
    state: TUIStateManager,
    *,
    width: int = 100,
    height: int = 30,
) -> Group:
    """Render the responsive 3-column HELIOS command center with strictly pinned composer."""
    theme = get_theme(state.theme_name)
    header = render_header(state, theme, width)
    divider = Rule(style=theme.border)
    popup = render_active_popup(state, theme, width)
    composer_items = render_composer(state, theme)
    status = render_status_bar(state, theme, width)

    header_parts: list[RenderableType] = [header, divider]
    bottom_parts: list[RenderableType] = [*composer_items, status]

    header_lines = _measure_lines(Group(*header_parts), width)
    bottom_lines = _measure_lines(Group(*bottom_parts), width)
    avail_height = max(4, height - len(header_lines) - len(bottom_lines) - 1)

    use_three_col = width >= 120
    use_two_col = 80 <= width < 120
    nav_w = 20 if use_three_col else 0
    right_w = 26 if use_three_col else (22 if use_two_col else 0)
    center_w = max(36, width - nav_w - right_w)

    conv_items = render_conversation(state, theme, max_height=avail_height)
    center_parts: list[RenderableType] = []

    def _slice_conv(lines: list[list[Segment]], view_h: int) -> list[list[Segment]]:
        total = len(lines)
        max_scroll = max(0, total - view_h)
        # Preserve viewport position while new tokens stream if user scrolled up
        if state.user_scrolled_manually and state.last_conv_line_count > 0 and total > state.last_conv_line_count:
            state.scroll_offset += total - state.last_conv_line_count
        state.last_conv_line_count = total
        state.last_max_scroll = max_scroll
        if not state.user_scrolled_manually or state.scroll_offset <= 0:
            state.scroll_offset = 0
            return lines[-view_h:] if total > view_h else lines
        clamped = min(state.scroll_offset, max_scroll)
        state.scroll_offset = clamped
        end = total - clamped
        start = max(0, end - view_h)
        return lines[start:end]

    if popup is not None:
        popup_lines = _measure_lines(popup, center_w)
        body_h = max(0, avail_height - len(popup_lines))
        if body_h > 0:
            conv_lines = _measure_lines(Group(*conv_items), center_w)
            center_parts.append(_ViewportLines(_slice_conv(conv_lines, body_h)))
        center_parts.append(popup)
    else:
        conv_lines = _measure_lines(Group(*conv_items), center_w)
        center_parts.append(_ViewportLines(_slice_conv(conv_lines, avail_height)))

    center_renderable: RenderableType = Group(*center_parts)
    if use_three_col:
        grid = Table.grid(expand=True, padding=(0, 0))
        grid.add_column(width=nav_w, no_wrap=True)
        grid.add_column(ratio=1)
        grid.add_column(width=right_w, no_wrap=True)
        grid.add_row(
            render_nav_sidebar(state, theme, height=avail_height),
            center_renderable,
            render_right_sidebar(state, theme, compact=False, height=avail_height),
        )
        middle: RenderableType = grid
    elif use_two_col:
        grid = Table.grid(expand=True, padding=(0, 0))
        grid.add_column(ratio=1)
        grid.add_column(width=right_w, no_wrap=True)
        grid.add_row(
            center_renderable,
            render_right_sidebar(state, theme, compact=True, height=avail_height),
        )
        middle = grid
    else:
        middle = center_renderable

    # Strict final safety clip on middle row so sidebars never push composer off-screen
    mid_lines = _measure_lines(middle, width)
    if len(mid_lines) > avail_height:
        mid_lines = mid_lines[-avail_height:]

    return Group(*header_parts, _ViewportLines(mid_lines), *bottom_parts)
