"""Explicit turn state machine, approval gate, tool dispatcher, and budget/loop guardrails."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from agent_cli.core.courtroom import AgentCourtroom, CourtroomEvidence, CourtroomResult
from agent_cli.core.energy import AgentEnergyManager, EnergyBudget
from agent_cli.core.extensibility import load_global_instructions
from agent_cli.core.failure_dna import FailureDNA
from agent_cli.core.guardrails import BudgetGuard, LoopDetector, classify_approval_tier
from agent_cli.core.hooks import HookManager
from agent_cli.core.intent_debugger import HumanIntentDebugger, IntentDebugReport
from agent_cli.core.intent_guardian import IntentGuardian
from agent_cli.core.memory import ChatMessage, WorkingMemory
from agent_cli.core.mentions import expand_mentions
from agent_cli.core.mission_control import MissionControl
from agent_cli.core.project_dna import ProjectDNA
from agent_cli.core.router import ModelRouter, TaskRole, ToolCallRequest, build_tool_schemas
from agent_cli.core.rules import load_project_rules
from agent_cli.core.skill_evolution import SkillEvolution, SkillProposal
from agent_cli.mcp.registry import MCPRegistry
from agent_cli.storage.brain import ProjectBrain
from agent_cli.storage.checkpoints import CheckpointConflictError, CheckpointManager
from agent_cli.storage.telemetry import TelemetryLogger
from agent_cli.tools.files import edit_file, read_file, search_text
from agent_cli.tools.shell import run_shell
from agent_cli.tools.subagent import run_explorer_subagent
from agent_cli.tools.symbols import SymbolIndex


class TurnPhase(str, Enum):
    IDLE = "idle"
    THINKING = "thinking"
    AWAITING_APPROVAL = "awaiting_approval"
    EXECUTING_TOOLS = "executing_tools"
    COMPACTING = "compacting"
    NEEDS_USER = "needs_user"
    DONE = "done"
    BUDGET_EXCEEDED = "budget_exceeded"
    CANCELLED = "cancelled"
    ERROR = "error"


class WorkflowStage(str, Enum):
    """Explicit 9-stage autonomous coding workflow."""

    UNDERSTAND = "understand"
    EXPLORE = "explore"
    PLAN = "plan"
    APPROVE = "approve"
    IMPLEMENT = "implement"
    TEST = "test"
    REVIEW = "review"
    REPAIR = "repair"
    REPORT = "report"


ApprovalPolicy = Literal["auto", "prompt_writes", "read_only"]
ApprovalCallback = Callable[[ToolCallRequest], Awaitable[bool] | bool]
EventCallback = Callable[["AgentEvent"], Awaitable[None] | None]


@dataclass(frozen=True)
class AgentEvent:
    """Structured event emitted by the agent loop for UI or --json streaming."""

    type: str
    turn: int
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


@dataclass(frozen=True)
class AgentRunResult:
    """Final outcome of an ``AgentLoop.run`` invocation."""

    status: Literal["done", "needs_user", "budget_exceeded", "max_turns", "cancelled", "error"]
    final_response: str
    turns_used: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    files_touched: list[str]
    open_errors: list[str]
    courtroom_verdict: str = ""
    intent_summary: str = ""


_DEFAULT_SYSTEM_PROMPT = """You are a senior local-first coding agent.
Rules:
- Read only the targeted line ranges you need; never dump huge files unnecessarily.
- After editing a file, inspect any newly introduced errors reported by edit_file and fix them immediately.
- Use run_shell with commands appropriate for the user's OS/shell (PowerShell on Windows, bash/zsh on POSIX).
- Never repeat the exact same failing tool call; pivot your strategy if an approach fails.
- Keep your final answer concise and grounded only in observed tool outputs."""


class AgentLoop:
    """Decoupled turn state machine driving the coding agent."""

    def __init__(
        self,
        *,
        router: ModelRouter,
        workspace_root: str | Path = ".",
        memory: WorkingMemory | None = None,
        budget: BudgetGuard | None = None,
        loop_detector: LoopDetector | None = None,
        approval_policy: ApprovalPolicy = "prompt_writes",
        approval_callback: ApprovalCallback | None = None,
        event_callback: EventCallback | None = None,
        mcp_registry: MCPRegistry | None = None,
        hooks: HookManager | None = None,
        telemetry: TelemetryLogger | None = None,
        energy: AgentEnergyManager | None = None,
        courtroom: AgentCourtroom | None = None,
        mode: Literal["plan", "act"] = "act",
        include_project_rules: bool = True,
        expand_user_mentions: bool = True,
        max_turns: int = 20,
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.router = router
        self.workspace_root = Path(workspace_root).resolve()
        self.memory = memory or WorkingMemory()
        self.budget = budget or BudgetGuard()
        self.loop_detector = loop_detector or LoopDetector()
        self.approval_policy = approval_policy
        self.approval_callback = approval_callback
        self.event_callback = event_callback
        self.mcp_registry = mcp_registry
        self.hooks = hooks or HookManager(self.workspace_root)
        self.mode: Literal["plan", "act"] = mode
        self.expand_user_mentions = expand_user_mentions
        self.max_turns = max_turns
        repo_rules = load_project_rules(self.workspace_root) if include_project_rules else ""
        global_rules = load_global_instructions() if include_project_rules else ""
        self.static_rules = "\n\n".join(p for p in (global_rules, repo_rules) if p.strip())
        self.system_prompt = system_prompt
        self.phase = TurnPhase.IDLE
        self.symbol_index = SymbolIndex(self.workspace_root)
        self.checkpoints = CheckpointManager(self.workspace_root)
        self.brain = ProjectBrain(self.workspace_root)
        self.intent_guardian = IntentGuardian(self.workspace_root)
        self.project_dna = ProjectDNA(
            self.workspace_root,
            symbol_index=self.symbol_index,
            brain=self.brain,
        )
        self.failure_dna = FailureDNA(self.workspace_root)
        self.intent_debugger = HumanIntentDebugger(
            self.workspace_root,
            intent_guardian=self.intent_guardian,
            project_dna=self.project_dna,
        )
        self.energy = energy or AgentEnergyManager(
            budget=EnergyBudget(
                max_tokens=self.budget.max_tokens,
                max_cost_usd=self.budget.max_cost_usd if self.budget.max_cost_usd is not None else 0.0,
            )
        )
        self.courtroom = courtroom or AgentCourtroom()
        self.last_courtroom_result: CourtroomResult | None = None
        self.last_intent_report: IntentDebugReport | None = None
        self.mission_control = MissionControl(project_dna=self.project_dna)
        self.skill_evolution = SkillEvolution(self.workspace_root)
        self.last_skill_proposal: SkillProposal | None = None
        self.telemetry = telemetry or TelemetryLogger(self.workspace_root)

    async def _emit(self, event_type: str, turn: int, **data: Any) -> None:
        self.mission_control.on_event(event_type, data)
        if event_type != "token":
            self.telemetry.log(event_type, turn, data)
        if self.event_callback is None:
            return
        res = self.event_callback(AgentEvent(type=event_type, turn=turn, data=data))
        if res is not None:
            await res

    async def _check_approval(self, tc: ToolCallRequest, turn: int) -> bool:
        tier = classify_approval_tier(tc.name, tc.arguments)
        if tier != "auto" and self.mode == "plan" and tc.name in ("edit_file", "run_shell"):
            return False
        if tier == "auto":
            return True
        if self.approval_policy == "read_only":
            return False
        if self.approval_policy == "auto" and tier != "hard_confirm":
            return True
        if self.approval_callback is None:
            return self.approval_policy == "auto"
        self.phase = TurnPhase.AWAITING_APPROVAL
        await self._emit("approval_requested", turn, tool=tc.name, arguments=tc.arguments, tier=tier)
        res = self.approval_callback(tc)
        approved = await res if hasattr(res, "__await__") else bool(res)
        await self._emit("approval_resolved", turn, tool=tc.name, approved=approved)
        return approved

    async def _execute_tool(self, tc: ToolCallRequest) -> tuple[str, bool]:
        """Execute a single tool call and return ``(output_text, is_error)``."""
        args = tc.arguments
        try:
            if tc.name == "read_file":
                res = read_file(
                    path=args["path"],
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args["end_line"]) if args.get("end_line") is not None else None,
                    max_lines=int(args.get("max_lines", 300)),
                    workspace_root=self.workspace_root,
                )
                return res.format_for_llm(), False

            if tc.name == "edit_file":
                res = edit_file(
                    path=args["path"],
                    old_text=args.get("old_text", ""),
                    new_text=args["new_text"],
                    symbol_name=args.get("symbol_name"),
                    create_if_missing=bool(args.get("create_if_missing", False)),
                    allow_multiple=bool(args.get("allow_multiple", False)),
                    workspace_root=self.workspace_root,
                )
                self.memory.state.record_file(str(args["path"]))
                if res.new_errors:
                    for err in res.new_errors:
                        self.memory.state.add_error(f"{args['path']}: {err.format()}")
                    return res.format_for_llm(), True
                self.memory.state.resolve_error(str(args["path"]))
                return res.format_for_llm(), False

            if tc.name == "search_text":
                matches = search_text(
                    pattern=args["pattern"],
                    root=args.get("root", "."),
                    file_glob=args.get("file_glob"),
                    case_sensitive=bool(args.get("case_sensitive", False)),
                    regex=bool(args.get("regex", False)),
                    max_matches=int(args.get("max_matches", 50)),
                    workspace_root=self.workspace_root,
                )
                if not matches:
                    return "No matches found.", False
                lines = [f"{m.path}:{m.line}: {m.text}" for m in matches]
                return "\n".join(lines), False

            if tc.name == "run_shell":
                res = await run_shell(
                    command=args["command"],
                    cwd=args.get("cwd") or self.workspace_root,
                    shell=args.get("shell"),
                    timeout_seconds=float(args.get("timeout_seconds", 60.0)),
                )
                if res.exit_code == 0 and not res.timed_out:
                    self.memory.state.add_fact(f"Command succeeded: {args['command'][:80]}")
                    return res.format_for_llm(), False
                return res.format_for_llm(), True

            if tc.name == "get_symbol":
                syms = self.symbol_index.get_symbol(
                    args["name"], limit=int(args.get("limit", 20))
                )
                if not syms:
                    return f"No symbols matching '{args['name']}'.", False
                return "\n".join(s.format_for_llm() for s in syms), False

            if tc.name == "find_references":
                refs = self.symbol_index.find_references(
                    args["symbol"], limit=int(args.get("limit", 50))
                )
                if not refs:
                    return f"No references found for '{args['symbol']}'.", False
                return "\n".join(r.format_for_llm() for r in refs), False

            if tc.name == "explore_subagent":
                report = await run_explorer_subagent(
                    args["query"],
                    router=self.router,
                    workspace_root=self.workspace_root,
                    symbol_index=self.symbol_index,
                )
                self.budget.record_usage(
                    model="explorer_subagent",
                    input_tokens=report.total_tokens,
                    output_tokens=0,
                    cost_usd=report.cost_usd,
                )
                return report.format_for_llm(), False

            if tc.name == "get_repo_map":
                return self.symbol_index.repo_map(max_chars=int(args.get("max_chars", 2400))), False

            if self.mcp_registry is not None and self.mcp_registry.has_tool(tc.name):
                out = await self.mcp_registry.call_tool(tc.name, args)
                return out, False

            return f"Unknown tool: {tc.name}", True
        except Exception as exc:
            return f"Tool '{tc.name}' error: {exc}", True

    def _select_role(self, turn: int) -> TaskRole:
        if self.mode == "plan":
            return TaskRole.PLANNING
        if turn == 1 and not self.memory.state.files_touched:
            return TaskRole.PLANNING
        return TaskRole.EDITING

    def _handle_natural_introspection(self, user_goal: str) -> str | None:
        q = user_goal.strip().lower()
        if any(p in q for p in ("how much energy", "energy did this task", "energy consumption")):
            return self.energy.format_energy_report()
        if any(p in q for p in ("why did you reject", "courtroom verdict", "why was it rejected")):
            if self.last_courtroom_result is not None:
                return self.last_courtroom_result.format_report()
            return "No Courtroom review has been recorded in this session yet."
        if any(p in q for p in ("which requirements are unfinished", "unfinished requirements")):
            if self.last_intent_report is not None:
                return self.last_intent_report.format_unfinished()
            return "No requirement verification report has been recorded in this session yet."
        if any(p in q for p in ("mission status", "what are you doing", "living map")):
            return self.mission_control.format_status()
        return None

    async def _handle_skill_save(self, user_goal: str) -> AgentRunResult | None:
        q = user_goal.strip().lower()
        if not any(p in q for p in ("save that skill", "save the skill", "save skill")):
            return None
        if self.last_skill_proposal is None:
            return self._build_result("done", "No skill proposal is pending from a verified task.", 0)
        if self.approval_callback is None:
            return self._build_result(
                "needs_user",
                f"Skill proposal '{self.last_skill_proposal.slug}' requires explicit user approval before saving.",
                0,
            )
        req = ToolCallRequest(
            id=f"skill_{self.last_skill_proposal.slug}",
            name="save_skill",
            arguments={"slug": self.last_skill_proposal.slug, "title": self.last_skill_proposal.title},
        )
        res = self.approval_callback(req)
        approved = await res if hasattr(res, "__await__") else bool(res)
        if not approved:
            return self._build_result("needs_user", "Skill save declined by user.", 0)
        path = self.skill_evolution.save_proposal(self.last_skill_proposal, approved=True)
        return self._build_result("done", f"Saved reusable skill to {path}", 0)

    async def _handle_time_machine(self, user_goal: str) -> AgentRunResult | None:
        q = user_goal.strip().lower()
        if any(p in q for p in ("show what changed", "what changed")):
            try:
                diff_out = self.checkpoints.diff_checkpoint()
            except ValueError as exc:
                diff_out = str(exc)
            return self._build_result("done", diff_out, 0)

        is_undo = any(
            p in q
            for p in (
                "undo the last task",
                "undo your last change",
                "undo last change",
                "restore the previous version",
            )
        )
        if not is_undo:
            return None

        cps = self.checkpoints.list_checkpoints()
        if not cps:
            return self._build_result("done", "No checkpoints available to restore.", 0)

        latest = cps[-1]
        only_paths: list[str] | None = None
        for snap in latest.files:
            if snap.rel_path.lower() in q or Path(snap.rel_path).name.lower() in q:
                only_paths = [snap.rel_path]
                break

        conflicts = self.checkpoints.detect_conflicts(latest.id, only_paths=only_paths)
        target_desc = ", ".join(only_paths or [f.rel_path for f in latest.files])
        conflict_note = (
            f"\nWARNING: Post-checkpoint user edits detected in: {', '.join(conflicts)}."
            if conflicts
            else ""
        )

        # Always require explicit confirmation before restoring files
        if self.approval_callback is None:
            return self._build_result(
                "needs_user",
                f"Proposed restoration from checkpoint {latest.id}: {target_desc}.{conflict_note}\n"
                "Confirmation required before restoring files.",
                0,
            )

        req = ToolCallRequest(
            id=f"rewind_{latest.id}",
            name="rewind_checkpoint",
            arguments={"checkpoint_id": latest.id, "files": only_paths or [f.rel_path for f in latest.files], "conflicts": conflicts},
        )
        res = self.approval_callback(req)
        approved = await res if hasattr(res, "__await__") else bool(res)
        if not approved:
            return self._build_result("needs_user", f"Restoration of {latest.id} cancelled by user.", 0)

        restored = self.checkpoints.rewind_checkpoint(
            latest.id, only_paths=only_paths, force=bool(conflicts)
        )
        return self._build_result(
            "done",
            f"Restored {len(restored)} file(s) from checkpoint {latest.id}: {', '.join(restored)}",
            0,
        )

    async def run(
        self,
        user_goal: str,
        *,
        stream_tokens: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> AgentRunResult:
        """Run the agent loop for ``user_goal`` until completion, cancellation, or guardrail halt."""
        introspection = self._handle_natural_introspection(user_goal)
        if introspection is not None:
            return self._build_result("done", introspection, 0)

        time_machine_res = await self._handle_time_machine(user_goal)
        if time_machine_res is not None:
            return time_machine_res

        skill_res = await self._handle_skill_save(user_goal)
        if skill_res is not None:
            return skill_res

        if not self.memory.state.goal:
            self.memory.state.goal = user_goal

        # Stage A: Capture explicit natural-language constraints and check for conflicts
        self.intent_guardian.capture_explicit_intent(user_goal)
        conflicts = self.intent_guardian.check_conflicts(user_goal)
        if conflicts:
            conflict_lines = [
                f"- [{c.requirement_id}] {c.requirement_statement}: {c.reason}"
                for c in conflicts
            ]
            explanation = (
                "Intent Guardian detected a conflict with confirmed project requirement(s):\n"
                + "\n".join(conflict_lines)
                + "\nPlease clarify whether to override the constraint or adjust the request."
            )
            self.phase = TurnPhase.NEEDS_USER
            await self._emit("intent_conflict", 0, conflicts=[c.requirement_id for c in conflicts])
            return self._build_result("needs_user", explanation, 0)

        effective_goal = (
            expand_mentions(user_goal, self.workspace_root)
            if self.expand_user_mentions
            else user_goal
        )

        # Stage A: Prepare deterministic Project DNA + relevant Failure DNA context
        dna_ctx = self.project_dna.relevant_context_for(user_goal)
        intent_ctx = self.intent_guardian.render_pinned_intent()
        past_failures = self.failure_dna.find_relevant_failures(query=user_goal, limit=3)
        failure_ctx = (
            "<failure_dna>\n" + "\n".join(f.format_for_llm() for f in past_failures) + "\n</failure_dna>"
            if past_failures
            else ""
        )

        turns_used = 0
        final_text = ""
        edit_verifications_ok = 0
        tests_ran = False
        tests_passed = True
        shell_failures = 0
        revisions_used = 0
        tools_used: list[str] = []
        first_turn = self.memory.next_turn()
        self.memory.append(ChatMessage(role="user", content=effective_goal, turn_index=first_turn))

        denied_sigs: set[str] = set()
        for step in range(self.max_turns):
            if cancel_event is not None and cancel_event.is_set():
                self.phase = TurnPhase.CANCELLED
                await self._emit("cancelled", turns_used, reason="Task cancelled by user.")
                return self._build_result("cancelled", "Task cancelled.", turns_used)

            turn = first_turn if step == 0 else self.memory.next_turn()
            turns_used += 1

            budget_err = self.budget.check_exceeded()
            energy_status = self.energy.check_limits()
            if budget_err or energy_status.exceeded:
                reason = budget_err or energy_status.reason
                self.phase = TurnPhase.BUDGET_EXCEEDED
                await self._emit("budget_exceeded", turn, reason=reason)
                await self._emit("blocked", turn, reason=reason)
                return self._build_result("budget_exceeded", reason, turns_used)
            if energy_status.warning:
                await self._emit("budget_warning", turn, reason=energy_status.reason)

            self.phase = TurnPhase.THINKING
            role = self._select_role(turns_used)
            active_spec = self.router.spec_for(role)
            await self._emit(
                "turn_started",
                turn,
                role=role.value,
                provider=active_spec.provider.value,
                model=active_spec.model,
            )

            async def _on_token(tok: str) -> None:
                await self._emit("token", turn, text=tok)

            active_system = self.system_prompt
            if __import__("sys").platform == "win32":
                active_system += (
                    "\n\n[ENVIRONMENT: WINDOWS POWERSHELL]\n"
                    "- Prefer structured tools (read_file, search_text, get_repo_map, get_symbol) over run_shell.\n"
                    "- When using run_shell, use native PowerShell cmdlets (Get-ChildItem, Get-Content, "
                    "Select-Object -First 30, Select-String, Get-Location, Test-Path). "
                    "Do NOT use Unix syntax (ls -la, head, tail, grep) or cmd.exe flags (dir /b /s).\n"
                    "- If a tool call fails or returns missing data, do NOT invent facts; retry once with corrected arguments or state honestly what failed."
                )
            for extra in (intent_ctx, dna_ctx, failure_ctx):
                if extra:
                    active_system += f"\n\n{extra}"
            if self.mode == "plan":
                active_system += (
                    "\n\n[MODE: PLAN] You are in read-only Plan Mode. "
                    "Explore the codebase and output a concise, step-by-step plan. "
                    "Do NOT attempt to edit files or run shell commands."
                )
            messages = self.memory.build_messages(active_system, static_rules=self.static_rules)
            tools_for_role = build_tool_schemas(self.router.spec_for(role).tool_profile)
            if self.mcp_registry is not None:
                tools_for_role = tools_for_role + self.mcp_registry.tool_schemas()
            try:
                response = await self.router.complete(
                    role=role,
                    messages=messages,
                    tools=tools_for_role,
                    on_token=_on_token if stream_tokens else None,
                )
                if getattr(self.router, "last_fallback_notice", ""):
                    await self._emit("fallback_used", turn, message=self.router.last_fallback_notice)
            except Exception as exc:
                self.phase = TurnPhase.ERROR
                err_msg = f"LLM call failed: {exc}"
                await self._emit("error", turn, message=err_msg)
                return self._build_result("error", err_msg, turns_used)

            self.budget.record_usage(
                model=response.model,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=response.usage.cost_usd,
            )
            spec = self.router.spec_for(role)
            pricing_known = spec.is_local or spec.input_cost_per_1m > 0 or spec.output_cost_per_1m > 0
            self.energy.record_model_call(
                model=response.model,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cost_usd=response.usage.cost_usd if pricing_known else None,
                pricing_known=pricing_known,
            )

            raw_tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in response.tool_calls
            ] or None

            self.memory.append(
                ChatMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=raw_tool_calls,
                    turn_index=turn,
                )
            )
            final_text = response.content

            if not response.tool_calls:
                # Stage B: Human Intent Debugger + Agent Courtroom verification before declaring done
                await self._emit("verifying", turn)
                intent_report = self.intent_debugger.verify(
                    files_touched=list(self.memory.state.files_touched),
                    open_errors=list(self.memory.state.open_errors),
                    tests_passed=tests_passed,
                    tests_ran=tests_ran,
                    energy=self.energy,
                )
                self.last_intent_report = intent_report

                await self._emit("reviewing", turn)
                ev = CourtroomEvidence(
                    files_touched=list(self.memory.state.files_touched),
                    open_errors=list(self.memory.state.open_errors),
                    edit_verifications_ok=edit_verifications_ok,
                    tests_ran=tests_ran,
                    tests_passed=tests_passed,
                    shell_failures=shell_failures,
                    intent_report=intent_report,
                )
                court_res = await self.courtroom.review(ev, is_plan_only=(self.mode == "plan"))
                self.last_courtroom_result = court_res

                if (
                    court_res.verdict == "NEEDS_REVISION"
                    and revisions_used < self.courtroom.max_revisions
                    and step < self.max_turns - 1
                ):
                    revisions_used += 1
                    await self._emit("revising", turn, reason=court_res.reason, attempt=revisions_used)
                    self.memory.append(
                        ChatMessage(
                            role="user",
                            content=(
                                f"Courtroom review verdict: NEEDS_REVISION ({court_res.reason}). "
                                f"Fix these unresolved issues:\n"
                                + "\n".join(f"- {u}" for u in court_res.unresolved_issues)
                            ),
                            turn_index=turn,
                        )
                    )
                    continue

                if court_res.verdict == "BLOCKED":
                    self.phase = TurnPhase.NEEDS_USER
                    await self._emit("blocked", turn, reason=court_res.reason)
                    return self._build_result("needs_user", court_res.format_report(), turns_used)

                self.phase = TurnPhase.DONE
                await self._emit("completed", turn, verdict=court_res.verdict)
                await self._emit("done", turn, content=final_text)

                proposal = self.skill_evolution.propose_from_task(
                    goal=user_goal,
                    files_touched=list(self.memory.state.files_touched),
                    tools_used=tools_used,
                    evidence=court_res.evidence_summary,
                    courtroom_verdict=court_res.verdict,
                )
                if proposal is not None:
                    self.last_skill_proposal = proposal
                    await self._emit("skill_proposed", turn, slug=proposal.slug, title=proposal.title)

                return self._build_result("done", final_text, turns_used)

            self.phase = TurnPhase.EXECUTING_TOOLS
            # Snapshot any files about to be edited in this turn for /diff and /rewind
            edit_targets = [
                str(tc.arguments["path"])
                for tc in response.tool_calls
                if tc.name == "edit_file" and "path" in tc.arguments
            ]
            turn_cp_id: str | None = None
            if edit_targets and self.approval_policy != "read_only" and self.mode != "plan":
                active_reqs = [
                    r.id for r in self.intent_guardian.list_requirements(status="active", confirmed_only=True)
                ]
                cp = self.checkpoints.create_checkpoint(
                    f"turn-{turn}",
                    edit_targets,
                    task_id=self.memory.state.goal[:60],
                    requirements=active_reqs,
                )
                turn_cp_id = cp.id
                await self._emit("checkpoint_created", turn, id=cp.id, files=edit_targets)

            read_only_tools = {"read_file", "search_text", "get_symbol", "find_references", "get_repo_map"}
            can_parallel = len(response.tool_calls) > 1 and all(
                tc.name in read_only_tools for tc in response.tool_calls
            )
            if can_parallel:
                import asyncio as _asyncio

                async def _run_checked(tc: ToolCallRequest) -> tuple[str, bool]:
                    await self._emit("tool_call", turn, id=tc.id, name=tc.name, arguments=tc.arguments)
                    hd = await self.hooks.run_pre_tool_use(tc.name, tc.arguments)
                    if not hd.allow:
                        return f"Tool '{tc.name}' blocked by PreToolUse hook: {hd.reason}", True
                    out, err = await self._execute_tool(tc)
                    await self.hooks.run_post_tool_use(tc.name, tc.arguments, out, err)
                    return out, err

                parallel_results = await _asyncio.gather(*[_run_checked(tc) for tc in response.tool_calls])
                for tc, (output, is_error) in zip(response.tool_calls, parallel_results):
                    self.memory.append(
                        ChatMessage(
                            role="tool",
                            name=tc.name,
                            tool_call_id=tc.id,
                            content=output,
                            turn_index=turn,
                        )
                    )
                    await self._emit(
                        "tool_result",
                        turn,
                        id=tc.id,
                        name=tc.name,
                        is_error=is_error,
                        output_preview=output[:300],
                    )
                self.phase = TurnPhase.COMPACTING
                compact_stats = await self.memory.compact()
                if compact_stats["pruned_tools"] or compact_stats["dropped_turns"]:
                    await self._emit("compacted", turn, **compact_stats)
                continue

            for tc in response.tool_calls:
                tools_used.append(tc.name)
                await self._emit("tool_call", turn, id=tc.id, name=tc.name, arguments=tc.arguments)
                sig_raw = str(tc.arguments.get("command") or tc.arguments.get("path") or tc.arguments)
                # Strip powershell -Command / pwsh -Command wrapper so re-wrapping a denied command matches
                import re as _re

                sig_norm = _re.sub(
                    r"^(?:powershell|pwsh)(?:\.exe)?\s+(?:-\w+\s+)*-Command\s+",
                    "",
                    sig_raw.strip(),
                    flags=_re.IGNORECASE,
                ).strip("\"' ").lower()
                tc_sig = f"{tc.name}:{sig_norm[:200]}"
                hook_decision = await self.hooks.run_pre_tool_use(tc.name, tc.arguments)
                if not hook_decision.allow:
                    output = f"Tool '{tc.name}' blocked by PreToolUse hook: {hook_decision.reason}"
                    is_error = True
                elif tc_sig in denied_sigs:
                    output = (
                        f"Tool '{tc.name}' was already DENIED by the user earlier in this task. "
                        "Do NOT retry or re-wrap the same command. Respond using already retrieved information or ask the user."
                    )
                    is_error = True
                else:
                    approved = await self._check_approval(tc, turn)
                    if not approved:
                        denied_sigs.add(tc_sig)
                        if self.mode == "plan" and tc.name in ("edit_file", "run_shell"):
                            output = f"Tool '{tc.name}' is disabled in PLAN mode. Produce a plan or ask the user to switch to /act."
                        else:
                            output = (
                                f"Tool '{tc.name}' was DENIED by the user ({self.approval_policy}). "
                                "Do NOT retry the same or wrapped command (e.g. via powershell -Command). "
                                "Answer using already retrieved information or ask the user how to proceed."
                            )
                        is_error = True
                    else:
                        output, is_error = await self._execute_tool(tc)
                        self.energy.record_tool_execution()
                        if tc.name == "edit_file" and not is_error:
                            edit_verifications_ok += 1
                        if tc.name == "run_shell":
                            tests_ran = True
                            if is_error:
                                tests_passed = False
                                shell_failures += 1
                            else:
                                tests_passed = True
                        await self.hooks.run_post_tool_use(tc.name, tc.arguments, output, is_error)
                        if is_error and tc.name in ("edit_file", "run_shell"):
                            target_files = [str(tc.arguments["path"])] if "path" in tc.arguments else []
                            known = self.failure_dna.find_relevant_failures(
                                query=output[:200],
                                files=target_files,
                                verified_only=True,
                                limit=2,
                            )
                            self.failure_dna.record_failure(
                                operation=tc.name,
                                error_message=output[:500],
                                files=target_files,
                                verified=False,
                            )
                            if known:
                                hints = "\n".join(f.format_for_llm() for f in known)
                                output = f"{output}\n\n<past_verified_resolutions>\n{hints}\n</past_verified_resolutions>"

                decision = self.loop_detector.record(
                    tc.name, tc.arguments, is_error=is_error, error_text=output
                )
                if decision.action == "pivot":
                    output = f"{output}\n\n{decision.message}"
                    await self._emit("loop_pivot", turn, tool=tc.name, count=decision.repeat_count)

                self.memory.append(
                    ChatMessage(
                        role="tool",
                        name=tc.name,
                        tool_call_id=tc.id,
                        content=output,
                        turn_index=turn,
                    )
                )
                await self._emit(
                    "tool_result",
                    turn,
                    id=tc.id,
                    name=tc.name,
                    is_error=is_error,
                    output_preview=output[:300],
                )

                if decision.action == "ask_user":
                    self.phase = TurnPhase.NEEDS_USER
                    await self._emit("needs_user", turn, reason=decision.message)
                    return self._build_result("needs_user", decision.message, turns_used)

            if turn_cp_id is not None:
                self.checkpoints.finalize_checkpoint(
                    turn_cp_id,
                    verification_results=list(self.memory.state.open_errors) or ["ok"],
                )

            self.phase = TurnPhase.COMPACTING
            compact_stats = await self.memory.compact()
            if compact_stats["pruned_tools"] or compact_stats["dropped_turns"]:
                await self._emit("compacted", turn, **compact_stats)

        return self._build_result("max_turns", final_text or "Reached maximum turns.", turns_used)

    def _build_result(
        self,
        status: Literal["done", "needs_user", "budget_exceeded", "max_turns", "cancelled", "error"],
        final_response: str,
        turns_used: int,
    ) -> AgentRunResult:
        return AgentRunResult(
            status=status,
            final_response=final_response,
            turns_used=turns_used,
            input_tokens=self.budget.input_tokens,
            output_tokens=self.budget.output_tokens,
            cost_usd=self.budget.total_cost_usd,
            files_touched=list(self.memory.state.files_touched),
            open_errors=list(self.memory.state.open_errors),
            courtroom_verdict=self.last_courtroom_result.verdict if self.last_courtroom_result else "",
            intent_summary=self.last_intent_report.format_summary() if self.last_intent_report else "",
        )
