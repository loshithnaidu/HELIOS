"""Modular sidebar panels and terminal mascot for the 3-column HELIOS command center."""

from __future__ import annotations

import textwrap

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.text import Text

from agent_cli.core.mission_control import MissionState
from agent_cli.tui.state import TUIStateManager
from agent_cli.tui.theme import HeliosTheme

NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("chat", "Chat"),
    ("models", "Models"),
    ("providers", "Providers"),
    ("usage", "Usage"),
    ("settings", "Settings"),
    ("about", "About"),
)


def _text_bar(used: int, limit: int, width: int = 12) -> str:
    if limit <= 0:
        return "─" * width
    ratio = max(0.0, min(1.0, used / limit))
    filled = int(round(ratio * width))
    return ("█" * filled) + ("░" * (width - filled))


def _mascot_visor_and_pose(state: TUIStateManager) -> tuple[str, str, str]:
    """Return (visor_5ch, body_row, antenna_glyph) tuned for MissionState and cursor look."""
    face = state.compact_mascot_face() or "[◉_◉]"
    inner = face.strip("[]")
    # Split eyes from mouth/suffix if formatted as L_R or L_R?
    parts = inner.split("_")
    left_eye = parts[0][0] if parts and parts[0] else "◉"
    right_eye = parts[1][0] if len(parts) > 1 and parts[1] else left_eye
    if len(left_eye) != 1 or len(right_eye) != 1:
        left_eye, right_eye = "◉", "◉"

    # Place eyes inside a 5-character visor so left/right cursor tracking is clearly visible
    if state.cursor_look_x < 0 and not state.reduced_motion:
        visor = f"{left_eye} {right_eye}  "
    elif state.cursor_look_x > 0 and not state.reduced_motion:
        visor = f"  {left_eye} {right_eye}"
    else:
        visor = f"{left_eye}   {right_eye}"

    tick_alt = (state.mascot_tick % 2 == 1) and not state.reduced_motion
    ms = state.mission_state
    if ms == MissionState.COMPLETED:
        return visor, "╲┤ H ├╱", "✧" if tick_alt else "✦"
    if ms == MissionState.WAITING_FOR_APPROVAL:
        return visor, "╭┤ H ├╱", "?"
    if ms == MissionState.BUILDING:
        return visor, "═┤ H ╞═", "◆" if tick_alt else "◇"
    if ms == MissionState.PLANNING:
        return visor, "╭┤ H ├┘", "·" if tick_alt else "✦"
    if ms == MissionState.INVESTIGATING:
        return visor, "╭┤ H ├╯", "◎" if tick_alt else "◉"
    if ms in (MissionState.TESTING, MissionState.REVIEWING):
        return visor, "├┤ H ├┤", "◈" if tick_alt else "◇"
    if ms in (MissionState.BLOCKED, MissionState.RECOVERING):
        return visor, "╱┤ H ├╲", "!"
    return visor, "╭┤ H ├╮", "✧" if tick_alt else "✦"


def render_mascot_art(state: TUIStateManager, theme: HeliosTheme, *, ascii_only: bool = False) -> Text:
    """Render sleek rounded HELIOS robot mascot reacting to MissionState and cursor movement."""
    face = state.compact_mascot_face() or "[◉_◉]"
    inner = face.strip("[]")
    if ascii_only:
        inner = (
            inner.replace("◉", "o")
            .replace("◎", "O")
            .replace("◔", ".")
            .replace("◑", "o")
            .replace("◄", "<")
            .replace("►", ">")
            .replace("▲", "^")
            .replace("▼", "v")
            .replace("×", "x")
            .replace("★", "*")
            .replace("◈", "o")
            .replace("◇", ".")
            .replace("◣", "/")
            .replace("◢", "\\")
            .replace("▶", ">")
            .replace("◀", "<")
            .replace("─", "-")
            .replace("•", ".")
        )

    pad = " " * (1 if state.reduced_motion or state.cursor_look_x == 0 else (0 if state.cursor_look_x < 0 else 2))
    color = theme.mint if state.mission_state in (MissionState.IDLE, MissionState.COMPLETED) else (
        theme.warning if state.mission_state == MissionState.WAITING_FOR_APPROVAL else (
            theme.error if state.mission_state == MissionState.BLOCKED else theme.primary
        )
    )
    visor_color = theme.mint if state.mission_state == MissionState.COMPLETED else (
        theme.warning if state.mission_state == MissionState.WAITING_FOR_APPROVAL else (
            theme.error if state.mission_state == MissionState.BLOCKED else theme.primary
        )
    )
    txt = Text()
    if ascii_only:
        txt.append(f"{pad}   *\n", style=f"bold {color}")
        txt.append(f"{pad}+-----+\n", style=color)
        txt.append(f"{pad}|{inner:^5}|\n", style=f"bold {color}")
        txt.append(f"{pad}+-[H]-+\n", style=color)
        txt.append(f"{pad}  d b\n", style=theme.muted)
    else:
        visor, body, antenna = _mascot_visor_and_pose(state)
        txt.append(f"{pad}     {antenna}\n", style=f"bold {visor_color}")
        txt.append(f"{pad}  ╭──┴──╮\n", style=color)
        txt.append(f"{pad} ▐│", style=theme.muted)
        txt.append(visor, style=f"bold {visor_color}")
        txt.append("│▌\n", style=theme.muted)
        txt.append(f"{pad}  ╰──┬──╯\n", style=color)
        txt.append(f"{pad}  {body[:3]}", style=color)
        txt.append("H", style=f"bold {theme.purple}")
        txt.append(f"{body[4:]}\n", style=color)
        txt.append(f"{pad}  ╰╯   ╰╯\n", style=theme.muted)
    if state.mascot_caption:
        for wline in textwrap.wrap(state.mascot_caption, width=16)[:2]:
            txt.append(f"{wline}\n", style=theme.muted)
    return txt


def render_nav_sidebar(state: TUIStateManager, theme: HeliosTheme, *, height: int | None = None) -> Panel:
    """Left navigation rail showing working sections, Alt+1..6 hints, and compact HELIOS mascot."""
    active = state.active_nav
    txt = Text()
    for idx, (item_id, label) in enumerate(NAV_ITEMS, start=1):
        is_active = active == item_id
        prefix = "▸ " if is_active else "  "
        style = f"bold {theme.mint}" if is_active else theme.text
        txt.append(f"{prefix}{label:<9} ", style=style)
        txt.append(f"{idx}\n", style=theme.muted)
    txt.append("\nAlt+1..6 jump\n", style=theme.muted)
    parts: list[RenderableType] = [txt]
    if state.mascot_enabled:
        parts.append(render_mascot_art(state, theme, ascii_only=(theme.name == "terminal-native")))
    return Panel(
        Group(*parts),
        title="NAVIGATION",
        border_style=theme.border,
        padding=(0, 1),
        height=height,
    )


def render_right_sidebar(
    state: TUIStateManager,
    theme: HeliosTheme,
    *,
    compact: bool = False,
    height: int | None = None,
) -> Panel:
    """Right dashboard panel backed strictly by real local UsageTracker & ProviderRegistry state."""
    dash = state.sidebar_usage or {}
    st = dash.get("stats") or {}
    lim = dash.get("limits") or {}

    req_used = st.get("requests_today")
    req_lim = lim.get("daily_request_limit")
    tok_used = st.get("tokens_used")
    tok_lim = lim.get("daily_token_limit")

    txt = Text()
    txt.append("USAGE TODAY\n", style=f"bold {theme.primary}")
    if isinstance(req_used, int) and isinstance(req_lim, int) and req_lim > 0:
        txt.append(f"Req  {req_used}/{req_lim}\n", style=theme.text)
        txt.append(f"{_text_bar(req_used, req_lim, 16)}\n", style=theme.mint)
    else:
        txt.append("Req  unknown\n", style=theme.muted)

    if isinstance(tok_used, int):
        tok_k = f"{tok_used / 1000:.1f}K" if tok_used >= 1000 else str(tok_used)
        if isinstance(tok_lim, int) and tok_lim > 0 and not compact:
            lim_k = f"{tok_lim / 1000:.0f}K"
            txt.append(f"Tok  {tok_k}/{lim_k}\n", style=theme.text)
            txt.append(f"{_text_bar(tok_used, tok_lim, 16)}\n", style=theme.purple)
        else:
            txt.append(f"Tok  {tok_k}\n", style=theme.text)
    else:
        txt.append("Tok  unknown\n", style=theme.muted)

    if not compact:
        ok_n = st.get("successful_requests")
        fail_n = st.get("failed_requests")
        rl_n = st.get("rate_limited_requests")
        if isinstance(ok_n, int):
            txt.append(f"OK {ok_n} │ Err {fail_n or 0} │ RL {rl_n or 0}\n", style=theme.muted)
        txt.append("Quota: Unknown\n", style=theme.muted)

    txt.append("\nPROVIDERS\n", style=f"bold {theme.primary}")
    provs = state.sidebar_providers or []
    limit_rows = 4 if compact else 7
    if not provs:
        txt.append("  Not checked\n", style=theme.muted)
    else:
        for pname, pstatus in provs[:limit_rows]:
            short_name = (
                pname.replace(" (Local)", "")
                .replace(" AI Endpoints", "")
                .replace("Workers AI", "CF")
                .replace("Google ", "")
            )
            short_st = "Key req" if pstatus == "Key required" else pstatus
            if pstatus in ("Connected", "Keyless"):
                dot, dstyle = "●", theme.mint
            elif pstatus == "Local":
                dot, dstyle = "●", theme.primary
            elif pstatus == "Rate limited":
                dot, dstyle = "!", theme.warning
            else:
                dot, dstyle = "○", theme.muted
            txt.append(f"{dot} ", style=dstyle)
            txt.append(f"{short_name[:10]:<10} ", style=theme.text)
            if not compact:
                txt.append(f"{short_st[:9]}\n", style=dstyle)
            else:
                txt.append("\n")

    txt.append("\nCURRENT MODEL\n", style=f"bold {theme.primary}")
    model_short = state.model_name if len(state.model_name) <= 22 else state.model_name[:20] + "…"
    txt.append(f"{model_short}\n", style=f"bold {theme.mint}")
    txt.append(f"{state.provider_name}\n", style=theme.muted)
    price_txt = (
        f"${state.known_cost_usd:.4f}"
        if (state.pricing_known and state.known_cost_usd is not None)
        else "Pricing: unknown"
    )
    txt.append(f"{price_txt}\n", style=theme.muted)

    return Panel(txt, title="STATUS", border_style=theme.border, padding=(0, 1), height=height)
