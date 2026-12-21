"""Typer CLI entry point for interactive chat and headless --json execution."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from agent_cli.core.commands import load_slash_commands
from agent_cli.core.extensibility import (
    ProfileManager,
    load_custom_agents,
    load_plugins,
    load_skills,
)
from agent_cli.core.guardrails import BudgetGuard
from agent_cli.core.loop import AgentEvent, AgentLoop, ApprovalPolicy
from agent_cli.core.memory import WorkingMemory
from agent_cli.core.models_dev import ModelsDevCatalog, ModelsDevError
from agent_cli.core.orchestrator import BUILTIN_AGENT_PROFILES
from agent_cli.core.providers import ProviderConfigStore, ProviderRegistry
from agent_cli.core.router import TaskRole, ToolCallRequest, default_router_from_env
from agent_cli.core.rules import load_project_rules, record_lesson
from agent_cli.mcp.registry import MCPRegistry
from agent_cli.storage.brain import ALL_BRAIN_CATEGORIES, BrainCategory, ProjectBrain
from agent_cli.storage.checkpoints import CheckpointManager, WorktreeManager
from agent_cli.storage.sessions import SessionStore
from agent_cli.storage.telemetry import summarize_trace
from agent_cli.tools.mascot_bridge import MascotBridge
from agent_cli.tools.shell import detect_available_shells, get_adapter
from agent_cli.tools.symbols import SymbolIndex
from agent_cli.ui import (
    HeliosLiveView,
    render_helios_header,
    render_mascot_panel,
    render_status_bar,
)

app = typer.Typer(
    name="helios",
    help="HELIOS — Local-first CLI coding agent with atomic edit-verify loops and cross-shell execution.",
)


@app.callback(invoke_without_command=True)
def main_callback(ctx: typer.Context) -> None:
    """Launch interactive HELIOS chat when invoked with no subcommand."""
    if ctx.invoked_subcommand is None:
        chat(
            workspace=Path("."),
            auto_approve=False,
            max_turns=20,
            max_tokens=None,
            max_cost=None,
            session=None,
            mode="act",
            legacy_ui=False,
        )
console = Console()


def _make_rich_approval_cb(live_view: HeliosLiveView | None = None) -> callable:
    def _approve(tc: ToolCallRequest) -> bool:
        preview = json.dumps(tc.arguments, indent=2)
        if len(preview) > 500:
            preview = preview[:500] + "\n..."

        def _prompt() -> bool:
            console.print(
                Panel(
                    f"[bold yellow]{tc.name}[/bold yellow]\n{preview}",
                    title="Approval Required",
                    border_style="yellow",
                )
            )
            return Confirm.ask("Allow this tool call?", default=True)

        if live_view is not None:
            with live_view.paused():
                return _prompt()
        return _prompt()

    return _approve


@app.command()
def run(
    prompt: str = typer.Argument(..., help="Task prompt for the agent."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
    json_output: bool = typer.Option(False, "--json", help="Emit NDJSON events for headless usage."),
    auto_approve: bool = typer.Option(False, "--auto-approve", "-y", help="Approve edits/shell automatically."),
    read_only: bool = typer.Option(False, "--read-only", help="Deny all mutating tools."),
    max_turns: int = typer.Option(20, "--max-turns", help="Maximum agent turns."),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Hard token budget."),
    max_cost: Optional[float] = typer.Option(None, "--max-cost", help="Hard USD cost budget."),
    session: Optional[str] = typer.Option(None, "--session", "-s", help="Session ID to load/save."),
    mode: str = typer.Option("act", "--mode", "-m", help="Execution mode: plan or act."),
) -> None:
    """Run a single task in headless (--json) or terminal mode."""
    policy: ApprovalPolicy = "read_only" if read_only else ("auto" if auto_approve else "prompt_writes")
    if json_output and policy == "prompt_writes":
        # Headless JSON mode cannot prompt stdin interactively; require explicit --auto-approve or default read_only.
        policy = "read_only"

    router = default_router_from_env()
    store = SessionStore(workspace)
    if session:
        try:
            memory, budget = store.load(session, max_tokens=max_tokens, max_cost_usd=max_cost)
        except KeyError:
            memory = WorkingMemory()
            budget = BudgetGuard(max_tokens=max_tokens, max_cost_usd=max_cost)
    else:
        memory = WorkingMemory()
        budget = BudgetGuard(max_tokens=max_tokens, max_cost_usd=max_cost)

    live_view: HeliosLiveView | None = None
    mascot_bridge = MascotBridge() if not json_output else None
    if not json_output:
        planning_spec = router.spec_for(TaskRole.PLANNING)
        explore_spec = router.spec_for(TaskRole.EXPLORATION)
        live_view = HeliosLiveView(
            console=console,
            session_id=session or "single-run",
            max_turns=max_turns,
            auto_approve=auto_approve,
            model_route=f"{planning_spec.model} -> {explore_spec.model}",
            provider=planning_spec.provider.value,
            shell_name=get_adapter().shell_type.value,
            mode="plan" if mode.lower() == "plan" else "act",
        )

    def _on_event(event: AgentEvent) -> None:
        if json_output:
            if event.type == "token":
                return
            sys.stdout.write(event.to_json() + "\n")
            sys.stdout.flush()
            return
        if mascot_bridge is not None:
            mascot_bridge.on_agent_event(event.type, event.data)
        if live_view is not None:
            live_view.cost_usd = budget.total_cost_usd
            live_view.total_tokens = budget.total_tokens
            live_view.handle_event(event)

    loop_mode: Literal["plan", "act"] = "plan" if mode.lower() == "plan" else "act"
    loop = AgentLoop(
        router=router,
        workspace_root=workspace,
        memory=memory,
        budget=budget,
        approval_policy=policy,
        approval_callback=None if json_output else _make_rich_approval_cb(live_view),
        event_callback=_on_event,
        mode=loop_mode,
        max_turns=max_turns,
    )

    if mascot_bridge is not None:
        mascot_bridge.start_live()
    if live_view is not None:
        live_view.start(prompt)
    try:
        result = asyncio.run(loop.run(prompt, stream_tokens=not json_output))
    finally:
        if mascot_bridge is not None:
            mascot_bridge.stop_live()
        if live_view is not None:
            live_view.cost_usd = result.cost_usd if "result" in locals() else budget.total_cost_usd
            live_view.total_tokens = (
                result.input_tokens + result.output_tokens if "result" in locals() else budget.total_tokens
            )
            live_view.stop()
    if session:
        store.save(memory, budget, session_id=session)
    if json_output:
        sys.stdout.write(json.dumps({"type": "final_result", "data": asdict(result)}) + "\n")
        sys.stdout.flush()
    else:
        console.print()
        console.print(
            Panel(
                result.final_response or "(empty)",
                title=f"Finished ({result.status}) | turns={result.turns_used} | tokens={result.input_tokens + result.output_tokens}",
                border_style="green" if result.status == "done" else "yellow",
            )
        )

    if result.status in ("error", "budget_exceeded"):
        raise typer.Exit(code=1)


@app.command()
def chat(
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
    auto_approve: bool = typer.Option(False, "--auto-approve", "-y", help="Approve edits/shell automatically."),
    max_turns: int = typer.Option(20, "--max-turns", help="Maximum turns per message."),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Hard token budget."),
    max_cost: Optional[float] = typer.Option(None, "--max-cost", help="Hard USD cost budget."),
    session: Optional[str] = typer.Option(None, "--session", "-s", help="Session ID to load/save."),
    mode: str = typer.Option("act", "--mode", "-m", help="Initial mode: plan or act."),
    legacy_ui: bool = typer.Option(False, "--legacy-ui", help="Use legacy v1 REPL UI instead of TUI v2."),
) -> None:
    """Start an interactive coding agent session."""
    policy: ApprovalPolicy = "auto" if auto_approve else "prompt_writes"
    router = default_router_from_env()
    store = SessionStore(workspace)
    if session:
        try:
            memory, budget = store.load(session, max_tokens=max_tokens, max_cost_usd=max_cost)
        except KeyError:
            memory = WorkingMemory()
            budget = BudgetGuard(max_tokens=max_tokens, max_cost_usd=max_cost)
    else:
        memory = WorkingMemory()
        budget = BudgetGuard(max_tokens=max_tokens, max_cost_usd=max_cost)
    shells = ", ".join(s.value for s in detect_available_shells())
    default_shell = get_adapter().shell_type.value
    planning_spec = router.spec_for(TaskRole.PLANNING)
    explore_spec = router.spec_for(TaskRole.EXPLORATION)

    if not legacy_ui and sys.stdin.isatty():
        from agent_cli.tui.app import HeliosTUIApp

        loop_mode_v2: Literal["plan", "act"] = "plan" if mode.lower() == "plan" else "act"
        v2_loop = AgentLoop(
            router=router,
            workspace_root=workspace,
            memory=memory,
            budget=budget,
            approval_policy=policy,
            mode=loop_mode_v2,
            max_turns=max_turns,
        )
        tui_app = HeliosTUIApp(
            loop=v2_loop,
            console=console,
            session_id=session or "interactive",
            session_store=store,
        )
        asyncio.run(tui_app.run())
        return

    live_view = HeliosLiveView(
        console=console,
        session_id=session or "interactive",
        max_turns=max_turns,
        auto_approve=auto_approve,
        model_route=f"{planning_spec.model} -> {explore_spec.model}",
        provider=planning_spec.provider.value,
        shell_name=default_shell,
        mode="plan" if mode.lower() == "plan" else "act",
    )

    mascot_bridge = MascotBridge()
    mascot_bridge.start_live()

    def _on_event(event: AgentEvent) -> None:
        live_view.mode = loop.mode
        live_view.cost_usd = budget.total_cost_usd
        live_view.total_tokens = budget.total_tokens
        live_view.living_map = loop.mission_control.living_map
        live_view.handle_event(event)
        mascot_bridge.on_agent_event(event.type, event.data)

    loop_mode: Literal["plan", "act"] = "plan" if mode.lower() == "plan" else "act"
    loop = AgentLoop(
        router=router,
        workspace_root=workspace,
        memory=memory,
        budget=budget,
        approval_policy=policy,
        approval_callback=_make_rich_approval_cb(live_view),
        event_callback=_on_event,
        mode=loop_mode,
        max_turns=max_turns,
    )
    live_view.living_map = loop.mission_control.living_map
    live_view.task_title = "Standing by — type a task, @file, or /exit"
    custom_commands = load_slash_commands(workspace)

    while True:
        try:
            mascot_bridge.set_state("idle")
            console.clear()
            user_input = live_view.read_prompt_interactive(
                lambda: (
                    console.print(live_view.render()),
                    console.input("[bold bright_cyan]helios >[/bold bright_cyan] ").strip(),
                )[1]
            )
        except (EOFError, KeyboardInterrupt):
            mascot_bridge.stop_live()
            console.print("\nBye.")
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            mascot_bridge.stop_live()
            break
        if user_input == "/state":
            console.print(Panel(memory.state.render_pinned_block(), title="Working State"))
            continue
        if user_input == "/budget":
            console.print(
                f"Tokens: {budget.total_tokens} (in={budget.input_tokens}, out={budget.output_tokens}) | "
                f"Cost: ${budget.total_cost_usd:.4f}"
            )
            continue
        if user_input == "/diff":
            try:
                console.print(loop.checkpoints.diff_checkpoint())
            except ValueError as exc:
                console.print(f"[yellow]{exc}[/yellow]")
            continue
        if user_input == "/rewind":
            try:
                restored = loop.checkpoints.rewind_checkpoint()
                console.print(f"[green]Rewound {len(restored)} file(s): {', '.join(restored)}[/green]")
            except ValueError as exc:
                console.print(f"[yellow]{exc}[/yellow]")
            continue
        if user_input == "/index":
            stats = loop.symbol_index.index_workspace()
            console.print(
                f"[green]Indexed {stats['indexed']} file(s), skipped {stats['skipped']}, removed {stats['removed']}.[/green]"
            )
            continue
        if user_input == "/save":
            sid = store.save(memory, budget, session_id=session)
            session = sid
            console.print(f"[green]Saved session: {sid}[/green]")
            continue
        if user_input == "/sessions":
            items = store.list_sessions()
            if not items:
                console.print("(no saved sessions)")
            for item in items:
                console.print(
                    f"- {item.session_id} | tokens={item.total_tokens} | goal={item.goal[:60]}"
                )
            continue
        if user_input == "/plan":
            loop.mode = "plan"
            console.print("[cyan]Switched to PLAN mode (read-only).[/cyan]")
            continue
        if user_input == "/act":
            loop.mode = "act"
            console.print("[green]Switched to ACT mode (edits & shell enabled).[/green]")
            continue
        if user_input == "/compact":
            stats = asyncio.run(memory.compact())
            console.print(
                f"[green]Compacted: pruned_tools={stats['pruned_tools']}, dropped_turns={stats['dropped_turns']}[/green]"
            )
            continue
        if user_input == "/cost":
            console.print(
                f"Total: {budget.total_tokens} tokens (in={budget.input_tokens}, out={budget.output_tokens}) | "
                f"${budget.total_cost_usd:.4f}"
            )
            for model_name, in_t, out_t, cost in budget.history:
                console.print(f"  - {model_name}: in={in_t} out={out_t} (${cost:.4f})")
            continue
        if user_input.startswith("/learn "):
            lesson = user_input[len("/learn ") :].strip()
            path = record_lesson(workspace, lesson)
            loop.static_rules = load_project_rules(workspace)
            console.print(f"[green]Recorded lesson in {path}[/green]")
            continue
        if user_input == "/providers":
            for p in ProviderRegistry().list_providers():
                status = "ready" if p.is_configured() else f"needs {p.api_key_env}"
                console.print(f"- {p.id}: {p.name} ({'local' if p.is_local else 'cloud'}) [{status}]")
            continue
        if user_input == "/agents":
            for r, prof in BUILTIN_AGENT_PROFILES.items():
                console.print(f"- {r.value}: write={prof.can_write} role={prof.task_role.value}")
            continue
        if user_input == "/skills":
            for s in load_skills(workspace):
                console.print(f"- {s.name}: {s.description}")
            continue
        if user_input == "/plugins":
            for pl in load_plugins(workspace):
                console.print(f"- {pl.name} v{pl.version} (enabled={pl.enabled}): {pl.description}")
            continue
        if user_input == "/memory":
            entries = ProjectBrain(workspace).list_entries(limit=10)
            if not entries:
                console.print("(project brain is empty)")
            for e in entries:
                console.print(f"- {e.id} [{e.category}] {e.title}: {e.content[:80]}")
            continue
        if user_input == "/zero-cost":
            router.zero_cost_mode = not router.zero_cost_mode
            console.print(f"[cyan]Zero-cost mode: {'ON' if router.zero_cost_mode else 'OFF'}[/cyan]")
            continue
        if user_input.startswith("/"):
            parts = user_input[1:].split(maxsplit=1)
            cmd_name = parts[0].lower()
            cmd_args = parts[1] if len(parts) > 1 else ""
            if cmd_name in custom_commands:
                user_input = custom_commands[cmd_name].render(cmd_args)
            else:
                console.print(f"[yellow]Unknown command: /{cmd_name}[/yellow]")
                continue

        live_view.mode = loop.mode
        live_view.start(user_input)
        try:
            result = asyncio.run(loop.run(user_input, stream_tokens=True))
        finally:
            live_view.cost_usd = budget.total_cost_usd
            live_view.total_tokens = budget.total_tokens
            live_view.stop()
        console.print()
        if result.final_response:
            console.print(Panel(result.final_response, title="HELIOS RESPONSE", border_style="green"))
        if result.status != "done":
            console.print(f"[yellow]Status: {result.status} — {result.final_response}[/yellow]")


@app.command()
def index(
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """Incrementally index workspace symbols and references into SQLite."""
    stats = SymbolIndex(workspace).index_workspace()
    console.print(
        f"Indexed {stats['indexed']} file(s), skipped {stats['skipped']}, removed {stats['removed']}."
    )


@app.command()
def diff(
    checkpoint_id: Optional[str] = typer.Argument(None, help="Checkpoint ID (defaults to latest)."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """Show unified diff from a shadow checkpoint to the current working tree."""
    try:
        output = CheckpointManager(workspace).diff_checkpoint(checkpoint_id)
        console.print(output)
    except (ValueError, KeyError) as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=1)


@app.command()
def rewind(
    checkpoint_id: Optional[str] = typer.Argument(None, help="Checkpoint ID (defaults to latest)."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """Restore workspace files to a shadow checkpoint."""
    try:
        restored = CheckpointManager(workspace).rewind_checkpoint(checkpoint_id)
        console.print(f"Rewound {len(restored)} file(s): {', '.join(restored)}")
    except (ValueError, KeyError) as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=1)


@app.command()
def sessions(
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """List saved sessions in the workspace."""
    items = SessionStore(workspace).list_sessions()
    if not items:
        console.print("No saved sessions.")
        return
    for item in items:
        console.print(f"{item.session_id}\ttokens={item.total_tokens}\t${item.cost_usd:.4f}\t{item.goal[:60]}")


@app.command()
def cmd(
    name: str = typer.Argument(..., help="Custom command name from .agent/commands/<name>.md"),
    arguments: str = typer.Argument("", help="Optional arguments passed as $ARGUMENTS."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
    auto_approve: bool = typer.Option(False, "--auto-approve", "-y", help="Approve edits/shell automatically."),
) -> None:
    """Run a custom slash command defined in .agent/commands/<name>.md."""
    commands = load_slash_commands(workspace)
    key = name.lower().lstrip("/")
    if key not in commands:
        console.print(f"[red]Command not found: {key}[/red]")
        raise typer.Exit(code=1)
    rendered = commands[key].render(arguments)
    run(prompt=rendered, workspace=workspace, auto_approve=auto_approve)


@app.command()
def doctor(
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """Diagnose environment, shells, linters, rules, and MCP config."""
    shells = [s.value for s in detect_available_shells()]
    ruff_path = shutil.which("ruff") or "not found"
    rules = "found" if load_project_rules(workspace) else "none"
    mcp_count = len(MCPRegistry.from_config_file(workspace))
    cmd_count = len(load_slash_commands(workspace))
    provider = os.environ.get("AGENT_PROVIDER", "openai_compat")
    console.print(
        Panel(
            f"Python: {sys.version.split()[0]}\n"
            f"Shells: {', '.join(shells) or 'none'}\n"
            f"Ruff: {ruff_path}\n"
            f"Provider: {provider}\n"
            f"Project rules: {rules}\n"
            f"MCP servers (.agent/mcp.json): {mcp_count}\n"
            f"Custom commands (.agent/commands/*.md): {cmd_count}",
            title="HELIOS // DOCTOR",
            border_style="green",
        )
    )


@app.command()
def worktree(
    action: str = typer.Argument(..., help="Action: create, list, or remove."),
    name: Optional[str] = typer.Argument(None, help="Worktree name (for create/remove)."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
    force: bool = typer.Option(False, "--force", help="Force removal."),
) -> None:
    """Manage speculative git worktrees under .agent/worktrees."""
    mgr = WorktreeManager(workspace)
    if action == "list":
        for item in mgr.list_worktrees():
            console.print(f"{item.get('worktree', '')} [{item.get('branch', 'detached')}]")
        return
    if action == "create":
        if not name:
            raise typer.BadParameter("Worktree name is required for create.")
        path = mgr.create(name)
        console.print(f"Created worktree at {path}")
        return
    if action == "remove":
        if not name:
            raise typer.BadParameter("Worktree name is required for remove.")
        mgr.remove(name, force=force)
        console.print(f"Removed worktree '{name}'")
        return
    raise typer.BadParameter("Action must be create, list, or remove.")


@app.command()
def replay(
    trace_file: Path = typer.Argument(..., help="Path to a .jsonl trace file under .agent/traces."),
) -> None:
    """Summarize and inspect a recorded JSONL trace for replay/evals."""
    summary = summarize_trace(trace_file)
    console.print(
        Panel(
            f"Session: {summary.session_id}\n"
            f"Status: {summary.final_status}\n"
            f"Turns: {summary.turns}\n"
            f"Events: {summary.total_events}\n"
            f"Tool calls: {summary.tool_calls} (errors: {summary.tool_errors})\n"
            f"Checkpoints: {summary.checkpoints}",
            title="HELIOS // REPLAY SUMMARY",
            border_style="cyan",
        )
    )


@app.command()
def providers(
    search: Optional[str] = typer.Option(None, "--search", "-q", help="Filter providers by name or ID."),
) -> None:
    """List all supported LLM providers, auth status, and capabilities."""
    reg = ProviderRegistry()
    cfg = ProviderConfigStore().load()
    active = cfg.get("active_provider", "openai")
    items = reg.list_providers()
    if search:
        needle = search.lower()
        items = [p for p in items if needle in p.id.lower() or needle in p.name.lower()]

    table = Table(title="HELIOS // UNIVERSAL PROVIDER CATALOG", border_style="cyan")
    table.add_column("#", style="dim")
    table.add_column("ID", style="bold cyan")
    table.add_column("Name")
    table.add_column("Type")
    table.add_column("Auth Status")
    table.add_column("Capabilities")

    for idx, p in enumerate(items, start=1):
        kind = "local" if p.is_local else "cloud"
        auth = "[green]configured[/green]" if p.is_configured() else f"[yellow]set {p.api_key_env}[/yellow]"
        caps = [
            name
            for flag, name in (
                (p.capabilities.tool_calling, "tools"),
                (p.capabilities.reasoning, "reasoning"),
                (p.capabilities.structured_outputs, "structured"),
                (p.capabilities.multimodal, "vision"),
            )
            if flag
        ]
        marker = " *" if p.id == active else ""
        table.add_row(str(idx), f"{p.id}{marker}", p.name, kind, auth, ", ".join(caps))
    console.print(table)


@app.command()
def connect(
    provider_id: Optional[str] = typer.Argument(None, help="Provider ID (e.g. ollama, openai, gemini)."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="Optional custom base URL."),
    search: Optional[str] = typer.Option(None, "--search", "-q", help="Search providers interactively."),
) -> None:
    """Connect, authenticate, and verify a provider interactively."""
    reg = ProviderRegistry()
    store = ProviderConfigStore()
    items = reg.list_providers()

    if not provider_id:
        if search:
            needle = search.lower()
            items = [p for p in items if needle in p.id.lower() or needle in p.name.lower()]
        table = Table(title="Select a Provider", border_style="cyan")
        table.add_column("#")
        table.add_column("ID", style="bold cyan")
        table.add_column("Name")
        table.add_column("Auth")
        for idx, p in enumerate(items, start=1):
            auth = "ready" if p.is_configured() else f"needs {p.api_key_env}"
            table.add_row(str(idx), p.id, p.name, auth)
        console.print(table)
        choice = Prompt.ask("Enter provider # or ID", default="ollama")
        if choice.isdigit() and 1 <= int(choice) <= len(items):
            provider_id = items[int(choice) - 1].id
        else:
            provider_id = choice.strip().lower()

    prov = reg.get(provider_id)
    if base_url:
        reg.set_base_url(prov.id, base_url)
    elif prov.id == "custom" and sys.stdin.isatty():
        entered_url = Prompt.ask("Custom OpenAI-compatible Base URL", default=prov.default_base_url)
        reg.set_base_url(prov.id, entered_url)
        base_url = entered_url

    if not prov.is_configured() and prov.api_key_env:
        console.print(
            Panel(
                f"Provider [bold]{prov.name}[/bold] requires [yellow]{prov.api_key_env}[/yellow].\n"
                f"PowerShell:  $env:{prov.api_key_env} = 'your-key'\n"
                f"bash/zsh:    export {prov.api_key_env}='your-key'",
                title="Authentication Instructions",
                border_style="yellow",
            )
        )

    store.set_provider(prov.id, base_url=base_url)
    health = asyncio.run(reg.health_check(prov.id))
    style = "green" if health.ok else "yellow"
    console.print(f"[{style}]{health.provider_id}: {health.message} ({health.latency_ms}ms)[/{style}]")
    console.print(f"[dim]Active provider saved as '{prov.id}' in {store.path}[/dim]")


@app.command()
def models(
    provider_id: str = typer.Argument("openai", help="Provider ID to discover or list cached models."),
    search: Optional[str] = typer.Option(None, "--search", "-q", help="Filter models by substring."),
    cached_only: bool = typer.Option(False, "--cached", help="Only read local model cache."),
    verify_model_id: Optional[str] = typer.Option(None, "--verify", help="Run live verification on a specific model ID."),
    allow_paid: bool = typer.Option(False, "--allow-paid", help="Explicitly authorize paid verification if model is billable."),
) -> None:
    """Discover, list, or verify available models for a provider."""
    reg = ProviderRegistry()
    if verify_model_id:
        from agent_cli.core.verification import verify_model_live

        rec = asyncio.run(
            verify_model_live(reg, provider_id, verify_model_id, allow_paid=allow_paid)
        )
        console.print(
            f"[cyan]{rec.provider_id}/{rec.model_id}[/cyan] -> status=[bold]{rec.status}[/bold]"
            + (f" ({rec.last_error})" if rec.last_error else f" (coding={rec.coding_score}, tools={rec.tool_calling_ok})")
        )
        return
    if cached_only:
        items = reg.get_cached_models(provider_id)
    else:
        try:
            items = asyncio.run(reg.discover_models(provider_id))
        except Exception as exc:
            console.print(f"[yellow]Discovery unavailable ({exc}); showing cached/manual models:[/yellow]")
            items = reg.get_cached_models(provider_id)

    if search:
        needle = search.lower()
        items = [m for m in items if needle in m.id.lower()]

    if not items:
        console.print(f"No models found for '{provider_id}'.")
        return

    table = Table(title=f"Models // {provider_id}", border_style="cyan")
    table.add_column("Model ID", style="bold white")
    table.add_column("Context")
    table.add_column("Source")
    for m in items[:40]:
        table.add_row(m.id, str(m.context_window), m.source)
    console.print(table)


@app.command()
def usage() -> None:
    """Show local HELIOS daily usage dashboard (separate from external provider quotas)."""
    from agent_cli.core.usage_limits import UsageTracker

    dash = UsageTracker().format_dashboard()
    st = dash["stats"]
    console.print(
        f"[bold cyan]HELIOS Local Usage ({st['date']})[/bold cyan] — resets {dash['reset_schedule']}\n"
        f"Requests: {st['requests_today']} (ok={st['successful_requests']}, failed={st['failed_requests']}, rate_limited={st['rate_limited_requests']})\n"
        f"Tokens:   {st['tokens_used']}  │  Avg latency: {dash['avg_latency_ms']} ms  │  Known cost: ${st['known_cost_usd']:.4f}\n"
        f"Note: {dash['scope']}"
    )


@app.command()
def limits(
    daily_requests: Optional[int] = typer.Option(None, "--daily-requests", help="Set max local requests per UTC day."),
    daily_tokens: Optional[int] = typer.Option(None, "--daily-tokens", help="Set max local tokens per UTC day."),
    per_provider: Optional[int] = typer.Option(None, "--per-provider", help="Set max local requests per provider/day."),
    per_model: Optional[int] = typer.Option(None, "--per-model", help="Set max local requests per model/day."),
) -> None:
    """View or configure local HELIOS daily safety limits."""
    from agent_cli.core.usage_limits import UsageTracker

    tracker = UsageTracker()
    lim = tracker.load_limits()
    if daily_requests is not None:
        lim.daily_request_limit = daily_requests
    if daily_tokens is not None:
        lim.daily_token_limit = daily_tokens
    if per_provider is not None:
        lim.per_provider_limit = per_provider
    if per_model is not None:
        lim.per_model_limit = per_model
    if any(x is not None for x in (daily_requests, daily_tokens, per_provider, per_model)):
        tracker.save_limits(lim)
    console.print(
        f"[cyan]HELIOS Local Daily Limits (resets 00:00 {lim.timezone_name}):[/cyan]\n"
        f"  daily_request_limit={lim.daily_request_limit}, daily_token_limit={lim.daily_token_limit}, "
        f"per_provider_limit={lim.per_provider_limit}, per_model_limit={lim.per_model_limit}, "
        f"max_requests_per_task={lim.max_requests_per_task}"
    )


@app.command()
def model(
    role: Optional[str] = typer.Argument(None, help="Optional TaskRole (planning, coding, exploration, etc.)."),
    model_id: Optional[str] = typer.Argument(None, help="Model ID to assign to this role."),
    provider_id: Optional[str] = typer.Option(None, "--provider", "-p", help="Provider ID for this role."),
) -> None:
    """Display or configure active model routing across task roles."""
    store = ProviderConfigStore()
    if role and model_id:
        tr = TaskRole(role.lower())
        pid = (provider_id or store.load().get("active_provider", "openai")).lower()
        store.set_role_model(tr.value, pid, model_id)
        console.print(f"[green]Assigned {tr.value} -> {pid}/{model_id}[/green]")
        return

    router = default_router_from_env()
    if role:
        spec = router.spec_for(TaskRole(role.lower()))
        console.print(f"{role}: {spec.provider.value}/{spec.model} (profile={spec.tool_profile})")
        return

    table = Table(title="HELIOS // TASK-AWARE MODEL ROUTING", border_style="cyan")
    table.add_column("Task Role", style="bold cyan")
    table.add_column("Provider")
    table.add_column("Model")
    table.add_column("Local")
    table.add_column("Profile")
    for r in TaskRole:
        spec = router.spec_for(r)
        table.add_row(r.value, spec.provider.value, spec.model, str(spec.is_local), spec.tool_profile)
    console.print(table)


@app.command()
def catalog(
    search: Optional[str] = typer.Option(None, "--search", "-q", help="Search models by ID, name, or provider."),
    provider_id: Optional[str] = typer.Option(None, "--provider", "-p", help="Filter by provider ID."),
    free_only: bool = typer.Option(False, "--free-only", help="Only show models with verified $0.00 pricing."),
    local_only: bool = typer.Option(False, "--local-only", help="Only show local models."),
    tools: bool = typer.Option(False, "--tools", help="Only show models supporting tool calling."),
    reasoning: bool = typer.Option(False, "--reasoning", help="Only show reasoning models."),
    supported_only: bool = typer.Option(False, "--supported-only", help="Only show models with a working HELIOS adapter."),
    refresh: bool = typer.Option(False, "--refresh", help="Force refresh from models.dev."),
    offline: bool = typer.Option(False, "--offline", help="Use local .agent/cache/models_dev.json only."),
    select: bool = typer.Option(False, "--select", help="Interactively pick a model to assign to a TaskRole."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """Browse, filter, and select models from the Models.dev open-source catalog."""
    cat = ModelsDevCatalog(workspace_root=workspace)
    try:
        providers_list, all_models = asyncio.run(
            cat.load_catalog(force_refresh=refresh, offline=offline)
        )
    except ModelsDevError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)

    filtered = cat.filter_models(
        all_models,
        query=search,
        provider_id=provider_id,
        free_only=free_only,
        local_only=local_only,
        tool_calling=tools,
        reasoning=reasoning,
        supported_only=supported_only,
    )
    if not filtered:
        console.print("No matching models found in Models.dev catalog.")
        return

    shown = filtered[:40]
    table = Table(
        title=f"MODELS.DEV CATALOG ({len(filtered)} matching across {len(providers_list)} providers)",
        border_style="cyan",
    )
    table.add_column("#", style="dim")
    table.add_column("Provider")
    table.add_column("Model ID", style="bold white")
    table.add_column("Adapter")
    table.add_column("Context")
    table.add_column("Pricing")
    table.add_column("Capabilities")

    for idx, m in enumerate(shown, start=1):
        adapter_txt = (
            f"[green]{m.helios_provider_id}[/green]"
            if m.adapter_supported and m.helios_provider_id
            else "[yellow]catalog-only[/yellow]"
        )
        caps = [
            name
            for flag, name in (
                (m.tool_calling, "tools"),
                (m.reasoning, "reasoning"),
                (m.multimodal, "vision"),
            )
            if flag
        ]
        table.add_row(
            str(idx),
            m.catalog_provider_id,
            m.id,
            adapter_txt,
            str(m.context_window),
            m.pricing_label(),
            ", ".join(caps) or "-",
        )
    console.print(table)

    if select:
        choice = Prompt.ask("Select model # to assign (or empty to cancel)", default="")
        if not choice.isdigit() or not (1 <= int(choice) <= len(shown)):
            return
        picked = shown[int(choice) - 1]
        if not picked.adapter_supported or not picked.helios_provider_id:
            console.print(
                f"[red]Cannot assign '{picked.id}': provider '{picked.catalog_provider_id}' is catalog-only and has no HELIOS adapter.[/red]"
            )
            raise typer.Exit(code=1)
        role_raw = Prompt.ask("Assign to TaskRole", default="coding")
        tr = TaskRole(role_raw.lower())
        ProviderConfigStore().set_role_model(tr.value, picked.helios_provider_id, picked.id)
        console.print(f"[green]Assigned {tr.value} -> {picked.helios_provider_id}/{picked.id}[/green]")


@app.command()
def agents(
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """List built-in specialized agents and custom workspace agents."""
    console.print("[bold]Built-in Agents:[/bold]")
    for r, prof in BUILTIN_AGENT_PROFILES.items():
        console.print(f"  {r.value:12} | write={str(prof.can_write):5} | task_role={prof.task_role.value}")
    custom = load_custom_agents(workspace)
    if custom:
        console.print("\n[bold]Custom Agents (.agent/agents/*.md):[/bold]")
        for a in custom:
            console.print(f"  {a.name:12} | write={str(a.can_write):5} | {a.description}")


@app.command()
def skills(
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """List installed Markdown skills."""
    items = load_skills(workspace)
    if not items:
        console.print("No skills found in .agent/skills/ or ~/.helios/skills/.")
        return
    for s in items:
        console.print(f"{s.name:20} | {s.description} ({s.path})")


@app.command()
def plugins(
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """List discovered plugins."""
    items = load_plugins(workspace)
    if not items:
        console.print("No plugins found in .agent/plugins/ or ~/.helios/plugins/.")
        return
    for p in items:
        console.print(f"{p.name:20} | v{p.version} | enabled={p.enabled} | {p.description}")


@app.command()
def memory(
    action: str = typer.Argument("list", help="Action: list, add, search, delete, or clear."),
    arg1: Optional[str] = typer.Argument(None, help="Category/ID/query depending on action."),
    arg2: Optional[str] = typer.Argument(None, help="Title (for add)."),
    arg3: Optional[str] = typer.Argument(None, help="Content (for add)."),
    workspace: Path = typer.Option(Path("."), "--workspace", "-w", help="Workspace root directory."),
) -> None:
    """Inspect, add, search, or delete entries in the persistent project brain."""
    brain = ProjectBrain(workspace)
    if action == "list":
        entries = brain.list_entries()
        if not entries:
            console.print("Project brain is empty.")
            return
        for e in entries:
            console.print(f"{e.id} | [{e.category}] {e.title}: {e.content}")
        return
    if action == "add":
        if not arg1 or arg1 not in ALL_BRAIN_CATEGORIES or not arg2 or not arg3:
            raise typer.BadParameter(f"Usage: helios memory add <{'|'.join(ALL_BRAIN_CATEGORIES)}> <title> <content>")
        entry = brain.add(arg1, arg2, arg3)  # type: ignore[arg-type]
        console.print(f"Added {entry.id} [{entry.category}] {entry.title}")
        return
    if action == "search":
        if not arg1:
            raise typer.BadParameter("Search query required.")
        for e in brain.search(arg1):
            console.print(f"{e.id} | [{e.category}] {e.title}: {e.content}")
        return
    if action == "delete":
        if not arg1:
            raise typer.BadParameter("Entry ID required.")
        ok = brain.delete(arg1)
        console.print("Deleted." if ok else f"Entry '{arg1}' not found.")
        return
    if action == "clear":
        cat: BrainCategory | None = arg1 if arg1 in ALL_BRAIN_CATEGORIES else None  # type: ignore[assignment]
        count = brain.clear(cat)
        console.print(f"Cleared {count} entry(ies).")
        return
    raise typer.BadParameter("Action must be list, add, search, delete, or clear.")


@app.command()
def mascot(
    action: str = typer.Argument("capabilities", help="Action: capabilities, preview, state, enable, disable, speed, size."),
    arg1: Optional[str] = typer.Argument(None, help="Optional argument (state name, speed, or size)."),
) -> None:
    """Control or inspect the standalone helios-mascot graphical robot."""
    bridge = MascotBridge()
    if action == "capabilities":
        cap = bridge.detect_capabilities()
        console.print(
            f"available={cap.available} | protocol={cap.protocol} | terminal={cap.terminal_name}\n{cap.reason}"
        )
        return
    if not bridge.is_installed():
        console.print("[yellow]helios-mascot is not built or Node.js is unavailable.[/yellow]")
        raise typer.Exit(code=1)
    args = [action] + ([arg1] if arg1 else [])
    proc = bridge.run_command(*args)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@app.command()
def budget(
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Show a named configuration profile."),
) -> None:
    """Show configured budget & zero-cost profiles."""
    pm = ProfileManager()
    profiles = pm.load_all()
    if profile:
        if profile not in profiles:
            console.print(f"[red]Profile not found: {profile}[/red]")
            raise typer.Exit(code=1)
        p = profiles[profile]
        console.print(
            f"{p.name}: provider={p.provider} model={p.model} zero_cost={p.zero_cost_mode} "
            f"max_tokens={p.max_tokens} max_cost_usd={p.max_cost_usd}"
        )
        return
    for p in profiles.values():
        console.print(
            f"{p.name:12} | provider={p.provider:8} | zero_cost={str(p.zero_cost_mode):5} | model={p.model}"
        )


if __name__ == "__main__":
    app()
