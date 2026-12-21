"""HELIOS Rich terminal UI: ASCII banner, live split-pane dashboard, and animated mascot."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import sys
import threading
import time
from typing import Iterator

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from agent_cli import __version__
from agent_cli.core.loop import AgentEvent, TurnPhase
from agent_cli.core.mission_control import LivingProjectMap

HELIOS_BANNER = r"""
 _   _ _____ _     ___ ___  ____
| | | | ____| |   |_ _/ _ \/ ___|
| |_| |  _| | |    | | | | \___ \
|  _  | |___| |___ | | |_| |___) |
|_| |_|_____|_____|___\___/|____/
""".strip("\n")


@dataclass(frozen=True)
class MascotState:
    """Real-time animated robot mascot expression for a given ``TurnPhase``."""

    frames: tuple[str, ...]
    expression: str
    mood_pct: int
    cognitive_load: str
    activity: str
    badge: str
    border_style: str

    @property
    def face(self) -> str:
        return self.frames[0]

    def frame(self, tick: int = 0) -> str:
        return self.frames[tick % len(self.frames)]


_MASCOT_STATES: dict[TurnPhase, MascotState] = {
    TurnPhase.IDLE: MascotState(
        frames=(
            (
                "           ▄█▄           \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║ ◠    ◠  ║  ███  \n"
                "  ███  ║  ───    ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ HELIOS │ ██   \n"
                "      ▀  └────────┘  ▀   "
            ),
            (
                "           ▄█▄           \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ─    ─ ║  ███  \n"
                "  ███  ║   ───   ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ HELIOS │ ██   \n"
                "      ▀  └────────┘  ▀   "
            ),
            (
                "           ▄█▄           \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║ ◡    ◡  ║  ███  \n"
                "  ███  ║   ───   ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ HELIOS │ ██   \n"
                "      ▀  └────────┘  ▀   "
            ),
        ),
        expression="TRACKING CURSOR / READY",
        mood_pct=90,
        cognitive_load="LIGHT (IDLE)",
        activity="FOLLOWING PROMPT",
        badge="ONLINE",
        border_style="cyan",
    ),
    TurnPhase.THINKING: MascotState(
        frames=(
            (
                "       ⚡   ▄█▄   ✦       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀  ░░░░░░░  ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ◉   ◉  ║  ███  \n"
                "  ███  ║  ▄▀▀▀▄  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "     ▄█▀ ▓▓▓▓▓▓▓ ▀█▄     \n"
                "    ██  ┌─────────┐ ██   \n"
                "    ▀▀  │▓▓▓▓▓░░░░│ ▀▀   "
            ),
            (
                "       ✦   ▄█▄   ⚡       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀  ▒▒▒▒▒▒▒  ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ◎   ◎  ║  ███  \n"
                "  ███  ║  ▀▀▀▀▀  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "     ▄█▀ ▓▓▓▓▓▓▓ ▀█▄     \n"
                "    ██  ┌─────────┐ ██   \n"
                "    ▀▀  │░░░░▓▓▓▓▓│ ▀▀   "
            ),
            (
                "       •   ▄█▄   •       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀  ▓▓▓▓▓▓▓  ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ◉   ◉  ║  ███  \n"
                "  ███  ║  ═════  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "     ▄█▀ ▓▓▓▓▓▓▓ ▀█▄     \n"
                "    ██  ┌─────────┐ ██   \n"
                "    ▀▀  │▓▓▓▓▓▓▓▓▓│ ▀▀   "
            ),
        ),
        expression="INTENSE FOCUS / DEEP CONCENTRATION",
        mood_pct=82,
        cognitive_load="HEAVY (THINKING)",
        activity="SYNTAX ANALYSIS & PLANNING",
        badge="CALCULATING",
        border_style="bright_cyan",
    ),
    TurnPhase.EXECUTING_TOOLS: MascotState(
        frames=(
            (
                "           ▄█▄   ⚡       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ◣   ◢  ║  ███  \n"
                "  ███  ║  ▄███▄  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "    ▄█▀ █████████ ▀█▄    \n"
                "   ██ ⌨ [███████] ⌨ ██   \n"
                "   ▀▀   ▀▀▀▀▀▀▀▀▀   ▀▀   "
            ),
            (
                "       ⚡   ▄█▄           \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ▶   ◀  ║  ███  \n"
                "  ███  ║  ▀▀▀▀▀  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "    ▄█▀ █████████ ▀█▄    \n"
                "   ██ ⌨ [>>>██<<<] ⌨ ██  \n"
                "   ▀▀   ▀▀▀▀▀▀▀▀▀   ▀▀   "
            ),
        ),
        expression="DETERMINED / EXECUTING",
        mood_pct=88,
        cognitive_load="ACTIVE (TOOLING)",
        activity="PATCHING & AST VERIFICATION",
        badge="BUILDING",
        border_style="green",
    ),
    TurnPhase.AWAITING_APPROVAL: MascotState(
        frames=(
            (
                "       ?   ▄█▄   ?       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ●   ●  ║  ███  \n"
                "  ███  ║    ?    ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ GATE? │  ██   \n"
                "      ▀  └───────┘   ▀   "
            ),
            (
                "           ▄█▄   ?       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ○   ○  ║  ███  \n"
                "  ███  ║   ───   ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ GATE? │  ██   \n"
                "      ▀  └───────┘   ▀   "
            ),
        ),
        expression="CAUTIOUS / AWAITING APPROVAL",
        mood_pct=75,
        cognitive_load="PAUSED (GATE)",
        activity="USER CONFIRMATION REQUIRED",
        badge="GATED",
        border_style="yellow",
    ),
    TurnPhase.COMPACTING: MascotState(
        frames=(
            (
                "           ▄█▄           \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ─   ─  ║  ███  \n"
                "  ███  ║  ≈≈≈≈≈  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ PRUNE │  ██   \n"
                "      ▀  └───────┘   ▀   "
            ),
            (
                "           ▄█▄           \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ═   ═  ║  ███  \n"
                "  ███  ║  ─────  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ CLEAN │  ██   \n"
                "      ▀  └───────┘   ▀   "
            ),
        ),
        expression="TIDYING WORKING MEMORY",
        mood_pct=85,
        cognitive_load="MODERATE (PRUNING)",
        activity="COMPACTING STALE OUTPUTS",
        badge="OPTIMIZING",
        border_style="magenta",
    ),
    TurnPhase.NEEDS_USER: MascotState(
        frames=(
            (
                "       !   ▄█▄   !       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ▲   ▲  ║  ███  \n"
                "  ███  ║  ▄───▄  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ PIVOT │  ██   \n"
                "      ▀  └───────┘   ▀   "
            ),
        ),
        expression="PIVOT / USER GUIDANCE NEEDED",
        mood_pct=60,
        cognitive_load="HALTED (LOOP GUARD)",
        activity="STOPPED REPEATED RETRIES",
        badge="GUARDRAIL",
        border_style="yellow",
    ),
    TurnPhase.DONE: MascotState(
        frames=(
            (
                "       ★   ▄█▄   ★       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ★   ★  ║  ███  \n"
                "  ███  ║  ▀▄▄▄▀  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "     \\█▀ ███████ ▀█/     \n"
                "      █  │ DONE! │ █     \n"
                "         └───────┘       "
            ),
        ),
        expression="CONFIDENT / MISSION COMPLETE",
        mood_pct=100,
        cognitive_load="LIGHT (VERIFIED)",
        activity="TASK COMPLETED",
        badge="VERIFIED",
        border_style="green",
    ),
    TurnPhase.BUDGET_EXCEEDED: MascotState(
        frames=(
            (
                "       $   ▄█▄   $       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  $   $  ║  ███  \n"
                "  ███  ║  ─────  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ CAP!  │  ██   \n"
                "      ▀  └───────┘   ▀   "
            ),
        ),
        expression="BUDGET LIMIT REACHED",
        mood_pct=50,
        cognitive_load="HALTED (BUDGET)",
        activity="COST/TOKEN CAP ENFORCED",
        badge="BUDGET CAP",
        border_style="red",
    ),
    TurnPhase.CANCELLED: MascotState(
        frames=(
            (
                "           ▄█▄           \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ─   ─  ║  ███  \n"
                "  ███  ║  ─────  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ STOP  │  ██   \n"
                "      ▀  └───────┘   ▀   "
            ),
        ),
        expression="TASK CANCELLED",
        mood_pct=65,
        cognitive_load="IDLE (CANCELLED)",
        activity="STOPPED BY USER",
        badge="CANCELLED",
        border_style="yellow",
    ),
    TurnPhase.ERROR: MascotState(
        frames=(
            (
                "       ✖   ▄█▄   ✖       \n"
                "      ▄▄█████████▄▄      \n"
                "    ▄█▀           ▀█▄    \n"
                "  ▄██  ╔═════════╗  ██▄  \n"
                "  ███  ║  ✖   ✖  ║  ███  \n"
                "  ███  ║  ▄▀▀▀▄  ║  ███  \n"
                "  ▀██  ╚═════════╝  ██▀  \n"
                "    ▀███████████████▀    \n"
                "      ▄█▀███████▀█▄      \n"
                "     ██  │ ERROR │  ██   \n"
                "      ▀  └───────┘   ▀   "
            ),
        ),
        expression="ERROR ENCOUNTERED",
        mood_pct=40,
        cognitive_load="ALERT",
        activity="DIAGNOSING FAILURE",
        badge="ERROR",
        border_style="red",
    ),
}


def get_mascot_state(phase: TurnPhase) -> MascotState:
    return _MASCOT_STATES.get(phase, _MASCOT_STATES[TurnPhase.IDLE])


def _mood_bar(pct: int, width: int = 12) -> str:
    filled = max(0, min(width, round((pct / 100) * width)))
    return f"[{'#' * filled}{'-' * (width - filled)}] {pct}%"


def render_helios_header(
    *,
    session_id: str,
    turn: int,
    max_turns: int,
    auto_approve: bool,
    model_route: str,
    provider: str,
) -> Panel:
    """Render the top HELIOS ASCII banner + metadata strip."""
    grid = Table.grid(expand=True)
    grid.add_column(ratio=1)
    grid.add_column(ratio=2)

    banner_txt = Text(HELIOS_BANNER, style="bold bright_cyan")
    meta = Text()
    meta.append("HELIOS // CLI AGENT\n", style="bold white")
    meta.append(
        f"[SESSION: {session_id}]  [TURN: {turn}/{max_turns}]  "
        f"[AUTO-APPROVE: {'ON' if auto_approve else 'OFF'}]\n",
        style="cyan",
    )
    meta.append(f"[MODEL ROUTER: {model_route}]  [PROVIDER: {provider.upper()}]\n", style="dim white")
    meta.append(f"v{__version__} // NEXT-GEN CODING AGENT", style="bold green")

    grid.add_row(banner_txt, meta)
    return Panel(grid, border_style="bright_black", padding=(0, 1))


def render_mascot_panel(phase: TurnPhase, *, tick: int = 0) -> Panel:
    """Render the compact right-side real-time robot expression panel."""
    state = get_mascot_state(phase)
    content = Text()
    content.append(state.frame(tick) + "\n", style=f"bold {state.border_style}")
    content.append(f"{state.expression}\n", style="bold white")
    content.append(f"MOOD: {_mood_bar(state.mood_pct)} | ", style="green")
    content.append(f"[{state.badge}]", style=f"bold {state.border_style}")
    return Panel(
        content,
        title="HELIOS // MASCOT",
        border_style=state.border_style,
        padding=(0, 1),
    )


def render_context_panel(
    *,
    mcp_servers: list[str],
    symbol_count: int,
    shell_name: str,
    mode: str,
) -> Panel:
    """Render the Environment & Context sidebar panel."""
    txt = Text()
    txt.append(f"MCP SERVERS: [{len(mcp_servers)} active]\n", style="bold white")
    if mcp_servers:
        for srv in mcp_servers[:5]:
            txt.append(f"  - {srv}\n", style="cyan")
    else:
        txt.append("  - (none configured)\n", style="dim")
    txt.append(f"REPO INDEX: SQLite ({symbol_count} files/symbols)\n", style="green")
    txt.append(f"SHELL: {shell_name} | MODE: {mode.upper()}", style="yellow")
    return Panel(txt, title="ENVIRONMENT & CONTEXT", border_style="bright_black", padding=(0, 1))


def render_living_map_panel(living_map: LivingProjectMap) -> Panel:
    """Render the lightweight Living Project Map sidebar without fake progress percentages."""
    txt = Text()
    txt.append(f"STAGE: {living_map.current_stage.value}\n", style="bold cyan")
    txt.append(f"ACTIVE: {living_map.active_module or '(none)'} ({living_map.agent_responsibility})\n", style="white")
    txt.append(f"INSPECTED: {len(living_map.files_inspected)} | MODIFIED: {len(living_map.files_modified)}\n", style="green")
    if living_map.dependencies:
        txt.append(f"DEPS: {', '.join(living_map.dependencies[:5])}\n", style="dim white")
    if living_map.completed_verifications:
        txt.append(f"VERIFIED: {', '.join(living_map.completed_verifications[-3:])}\n", style="green")
    if living_map.blocked_operations:
        txt.append(f"BLOCKED: {', '.join(living_map.blocked_operations[-2:])}", style="red")
    return Panel(txt, title="LIVING PROJECT MAP", border_style="bright_black", padding=(0, 1))


def render_diff_panel(diff_text: str, title: str = "DIFF") -> RenderableType:
    """Render a syntax-highlighted unified diff panel."""
    return Panel(
        Syntax(diff_text or "(no diff)", "diff", theme="monokai", line_numbers=False),
        title=title,
        border_style="bright_black",
        padding=(0, 1),
    )


def render_status_bar(
    *,
    mode: str,
    checkpoint_id: str | None,
    shell_name: str,
    cost_usd: float,
    total_tokens: int,
) -> Text:
    """Render the bottom HELIOS status bar."""
    bar = Text()
    bar.append("[ONLINE] ", style="bold green")
    bar.append(f"[HELIOS v{__version__}] ", style="bold cyan")
    bar.append(f"[MODE: {mode.upper()}] ", style="yellow")
    bar.append(f"[CHECKPOINT: {checkpoint_id or 'none'}] ", style="magenta")
    bar.append(f"[SHELL: {shell_name}] ", style="white")
    bar.append(f"[TOKENS: {total_tokens}] ", style="dim white")
    bar.append(f"[SESSION COST: ${cost_usd:.4f}]", style="bold green")
    return bar


def render_dashboard(
    *,
    session_id: str,
    turn: int,
    max_turns: int,
    auto_approve: bool,
    model_route: str,
    provider: str,
    phase: TurnPhase,
    main_body: RenderableType,
    mcp_servers: list[str],
    symbol_count: int,
    shell_name: str,
    mode: str,
    checkpoint_id: str | None,
    cost_usd: float,
    total_tokens: int,
    tick: int = 0,
    living_map: LivingProjectMap | None = None,
) -> Group:
    """Assemble the complete HELIOS split-pane terminal layout."""
    header = render_helios_header(
        session_id=session_id,
        turn=turn,
        max_turns=max_turns,
        auto_approve=auto_approve,
        model_route=model_route,
        provider=provider,
    )
    body = Table.grid(expand=True)
    body.add_column(ratio=3)
    body.add_column(ratio=2)
    sidebar_items: list[RenderableType] = [
        render_mascot_panel(phase, tick=tick),
        render_context_panel(
            mcp_servers=mcp_servers,
            symbol_count=symbol_count,
            shell_name=shell_name,
            mode=mode,
        ),
    ]
    if living_map is not None:
        sidebar_items.append(render_living_map_panel(living_map))
    sidebar = Group(*sidebar_items)
    body.add_row(main_body, sidebar)
    footer = render_status_bar(
        mode=mode,
        checkpoint_id=checkpoint_id,
        shell_name=shell_name,
        cost_usd=cost_usd,
        total_tokens=total_tokens,
    )
    return Group(header, body, footer)


class HeliosLiveView:
    """OpenCode-inspired 2-column live TUI (clean Markdown feed + right context sidebar + keybind bar)."""

    def __init__(
        self,
        *,
        console: Console,
        session_id: str,
        max_turns: int,
        auto_approve: bool,
        model_route: str,
        provider: str,
        shell_name: str,
        mcp_servers: list[str] | None = None,
        symbol_count: int = 0,
        mode: str = "act",
    ) -> None:
        self.console = console
        self.session_id = session_id
        self.max_turns = max_turns
        self.auto_approve = auto_approve
        self.model_route = model_route
        self.provider = provider
        self.shell_name = shell_name
        self.mcp_servers = mcp_servers or []
        self.symbol_count = symbol_count
        self.mode = mode

        self.phase = TurnPhase.IDLE
        self.turn = 0
        self.tick = 0
        self.task_title = ""
        self.stream_buffer = ""
        self.logs: list[str] = []
        self.files_touched: list[str] = []
        self.checkpoint_id: str | None = None
        self.cost_usd = 0.0
        self.total_tokens = 0
        self.context_window = 128_000
        self.input_buffer: str | None = None
        self.living_map: LivingProjectMap | None = None
        self._live: Live | None = None
        self._anim_stop = threading.Event()
        self._anim_thread: threading.Thread | None = None

    def _build_top_bar(self) -> Table:
        bar = Table.grid(expand=True)
        bar.add_column(ratio=1)
        bar.add_column(justify="right")
        left = Text()
        left.append("HELIOS", style="bold white")
        left.append(f"  {self.session_id}", style="dim")
        right = Text()
        mode_style = "bold cyan" if self.mode == "plan" else "bold green"
        right.append(f"[{self.mode.upper()}] ", style=mode_style)
        right.append(f"{self.model_route}", style="dim white")
        bar.add_row(left, right)
        return bar

    def _build_feed_panel(self) -> Panel:
        items: list[RenderableType] = []
        if not self.logs and not self.stream_buffer:
            items.append(Text(HELIOS_BANNER, style="bold bright_cyan"))
            items.append(Text(""))
            if self.task_title:
                user_line = Text()
                user_line.append("┃ ", style="bold bright_cyan")
                user_line.append(self.task_title, style="bold white")
                items.append(user_line)
                items.append(Text(""))
            tips = Text()
            tips.append("Quick Start\n", style="bold white")
            tips.append("  • Ask naturally: ", style="dim")
            tips.append('"Build a REST API with unit tests"\n', style="cyan")
            tips.append("  • Mention files: ", style="dim")
            tips.append("@src/app.py  @symbol:ModelRouter\n", style="cyan")
            tips.append("  • Switch modes:  ", style="dim")
            tips.append("/plan (read-only)  /act (build)\n", style="cyan")
            tips.append("  • Time Machine:  ", style="dim")
            tips.append('"Show what changed"  "Undo the last task"\n', style="cyan")
            tips.append("  • Energy & DNA:  ", style="dim")
            tips.append('"How much energy did this task consume?"', style="cyan")
            items.append(tips)
        else:
            if self.task_title:
                user_line = Text()
                user_line.append("┃ ", style="bold bright_cyan")
                user_line.append(self.task_title, style="bold white")
                items.append(user_line)
                items.append(Text(""))

            for entry in self.logs[-10:]:
                style = "red" if entry.startswith("✗") or entry.startswith("!") else (
                    "green" if entry.startswith("✓") else "dim cyan"
                )
                items.append(Text(entry, style=style))

            if self.stream_buffer:
                items.append(Text(""))
                items.append(Markdown(self.stream_buffer[-1800:]))

        panel_height = max(14, (self.console.size.height or 28) - 6)
        return Panel(
            Group(*items),
            border_style="bright_black",
            padding=(1, 2),
            height=panel_height,
        )

    def _build_sidebar_panel(self) -> Panel:
        txt = Text()
        txt.append(f"Provider: {self.provider} | Turn: {self.turn}/{self.max_turns}\n", style="dim white")
        txt.append(f"Model:    {self.model_route.split('->')[0].strip()}\n", style="cyan")

        pct = (self.total_tokens / self.context_window * 100.0) if self.context_window else 0.0
        txt.append(f"Tokens:   {self.total_tokens:,} ({pct:.1f}%) | ", style="white")
        txt.append(f"${self.cost_usd:.4f}\n", style="green")

        modified = self.living_map.files_modified if self.living_map else self.files_touched
        mod_str = ", ".join(modified[-3:]) if modified else "(none)"
        txt.append(f"Modified: {mod_str}\n", style="yellow" if modified else "dim")

        stage_label = self.living_map.current_stage.value if self.living_map else self.phase.value
        txt.append(f"Stage:    {stage_label}", style="bold cyan")
        if self.checkpoint_id:
            txt.append(f" | CP: {self.checkpoint_id}", style="magenta")

        return Panel(txt, title="Context", border_style="bright_black", padding=(0, 1))

    def _build_footer_bar(self) -> Text:
        footer = Text()
        footer.append("/plan", style="bold cyan")
        footer.append(" plan  ", style="dim")
        footer.append("/act", style="bold green")
        footer.append(" build  ", style="dim")
        footer.append("@file", style="bold yellow")
        footer.append(" mention  ", style="dim")
        footer.append("/diff", style="bold magenta")
        footer.append(" diff  ", style="dim")
        footer.append("/rewind", style="bold magenta")
        footer.append(" undo  ", style="dim")
        footer.append("/exit", style="bold red")
        footer.append(" quit", style="dim")
        return footer

    def render(self) -> Group:
        body = Table.grid(expand=True)
        body.add_column(ratio=3)
        body.add_column(ratio=1, min_width=32)
        sidebar = Group(
            render_mascot_panel(self.phase, tick=self.tick),
            self._build_sidebar_panel(),
        )
        body.add_row(self._build_feed_panel(), sidebar)
        items: list[RenderableType] = [self._build_top_bar(), body, self._build_footer_bar()]
        if self.input_buffer is not None:
            prompt_line = Text()
            prompt_line.append("helios > ", style="bold bright_cyan")
            prompt_line.append(self.input_buffer, style="white")
            prompt_line.append("█", style="bright_cyan")
            items.append(prompt_line)
        return Group(*items)

    def _start_animator(self) -> None:
        self._stop_animator()
        self._anim_stop.clear()

        def _beat() -> None:
            while not self._anim_stop.wait(0.35):
                if self._live is not None:
                    self.tick += 1
                    self._live.update(self.render())

        self._anim_thread = threading.Thread(target=_beat, daemon=True)
        self._anim_thread.start()

    def _stop_animator(self) -> None:
        self._anim_stop.set()
        if self._anim_thread is not None:
            self._anim_thread.join(timeout=0.5)
            self._anim_thread = None

    def read_prompt_interactive(self, prompt_fallback: callable) -> str:
        """Read a line inside the live TUI on Windows TTY so the mascot animates continuously."""
        if sys.platform != "win32" or not sys.stdin.isatty():
            return prompt_fallback()

        import msvcrt

        self.phase = TurnPhase.IDLE
        self.input_buffer = ""
        self._live = Live(self.render(), console=self.console, refresh_per_second=8, transient=False)
        self._live.start()
        self._start_animator()
        try:
            while True:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\r", "\n"):
                        result = self.input_buffer.strip()
                        self.input_buffer = None
                        return result
                    if ch == "\x03":  # Ctrl+C
                        raise KeyboardInterrupt
                    if ch == "\x08":  # Backspace
                        if self.input_buffer:
                            self.input_buffer = self.input_buffer[:-1]
                    elif ch in ("\x00", "\xe0"):  # Special key prefix (arrows, etc.)
                        if msvcrt.kbhit():
                            msvcrt.getwch()
                        self.tick += 1
                    elif ch.isprintable():
                        self.input_buffer += ch
                        self.tick += 1
                    self._live.update(self.render())
                else:
                    time.sleep(0.05)
        finally:
            self._stop_animator()
            self.input_buffer = None
            if self._live is not None:
                self._live.stop()
                self._live = None

    def start(self, task_title: str) -> None:
        self.task_title = task_title
        self.stream_buffer = ""
        self.logs.clear()
        self.phase = TurnPhase.THINKING
        self._live = Live(self.render(), console=self.console, refresh_per_second=8, transient=False)
        self._live.start()
        self._start_animator()

    def stop(self) -> None:
        self._stop_animator()
        if self._live is not None:
            self._live.update(self.render())
            self._live.stop()
            self._live = None

    @contextmanager
    def paused(self) -> Iterator[None]:
        self._stop_animator()
        if self._live is not None:
            self._live.stop()
        try:
            yield
        finally:
            if self._live is not None:
                self._live.start()
                self._live.update(self.render())
                self._start_animator()

    def handle_event(self, event: AgentEvent) -> None:
        self.turn = event.turn
        self.tick += 1
        etype = event.type

        if etype == "turn_started":
            self.phase = TurnPhase.THINKING
            self.logs.append(f"• Thinking ({event.data.get('role', 'coding')})")
        elif etype == "token":
            self.stream_buffer += event.data.get("text", "")
        elif etype == "approval_requested":
            self.phase = TurnPhase.AWAITING_APPROVAL
            self.logs.append(f"? Approval required: {event.data.get('tool')}")
        elif etype == "approval_resolved":
            self.phase = TurnPhase.EXECUTING_TOOLS
        elif etype == "checkpoint_created":
            self.checkpoint_id = event.data.get("id")
            self.logs.append(f"✓ Checkpoint {self.checkpoint_id}")
        elif etype == "tool_call":
            self.phase = TurnPhase.EXECUTING_TOOLS
            name = event.data.get("name", "")
            args = event.data.get("arguments") or {}
            arg_preview = args.get("path") or args.get("command") or args.get("pattern") or args.get("name") or ""
            self.logs.append(f"→ {name}({str(arg_preview)[:45]})")
        elif etype == "tool_result":
            name = event.data.get("name", "")
            if event.data.get("is_error"):
                self.logs.append(f"✗ {name} failed")
            else:
                self.logs.append(f"✓ {name}")
        elif etype == "loop_pivot":
            self.phase = TurnPhase.NEEDS_USER
            self.logs.append(f"! Loop pivot on {event.data.get('tool')}")
        elif etype == "compacted":
            self.phase = TurnPhase.COMPACTING
            self.logs.append(f"• Compacted {event.data.get('pruned_tools', 0)} tool outputs")
        elif etype == "verifying":
            self.phase = TurnPhase.EXECUTING_TOOLS
            self.logs.append("• Verifying requirements")
        elif etype == "reviewing":
            self.phase = TurnPhase.THINKING
            self.logs.append("• Courtroom review")
        elif etype == "revising":
            self.phase = TurnPhase.EXECUTING_TOOLS
            self.logs.append(f"! Revising (attempt {event.data.get('attempt')})")
        elif etype == "budget_warning":
            self.logs.append(f"! Budget warning: {event.data.get('reason')}")
        elif etype == "blocked":
            self.phase = TurnPhase.NEEDS_USER
            self.logs.append(f"✗ Blocked: {event.data.get('reason')}")
        elif etype in ("done", "completed"):
            self.phase = TurnPhase.DONE
        elif etype == "needs_user":
            self.phase = TurnPhase.NEEDS_USER
        elif etype == "budget_exceeded":
            self.phase = TurnPhase.BUDGET_EXCEEDED
        elif etype == "error":
            self.phase = TurnPhase.ERROR

        if self._live is not None:
            self._live.update(self.render())
