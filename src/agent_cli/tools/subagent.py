"""Ephemeral read-only explorer sub-agent for noise isolation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_cli.core.guardrails import BudgetGuard, LoopDetector
from agent_cli.core.memory import ChatMessage, WorkingMemory
from agent_cli.core.router import ModelRouter, TaskRole, ToolCallRequest
from agent_cli.tools.files import read_file, search_text
from agent_cli.tools.symbols import SymbolIndex

_EXPLORER_SYSTEM_PROMPT = """You are an ephemeral read-only codebase explorer sub-agent.
Your job is to investigate the user's question using read_file, search_text, get_symbol, and find_references,
and return ONLY a concise, structured summary of:
1. Relevant file paths and line numbers
2. Key symbol signatures or root causes found
3. Direct answer to the query
Do NOT suggest or attempt file edits."""


def _explorer_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a line range from a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "default": 1},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_text",
                "description": "Search text across workspace files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "root": {"type": "string", "default": "."},
                        "file_glob": {"type": "string"},
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_symbol",
                "description": "Look up symbol definitions in the SQLite symbol index.",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "find_references",
                "description": "Find references/call sites for a symbol.",
                "parameters": {
                    "type": "object",
                    "properties": {"symbol": {"type": "string"}},
                    "required": ["symbol"],
                },
            },
        },
    ]


@dataclass(frozen=True)
class SubagentReport:
    """Concise structured output returned to the parent agent loop."""

    summary: str
    turns_used: int
    total_tokens: int
    cost_usd: float
    status: str

    def format_for_llm(self) -> str:
        return (
            f"[explorer_subagent status={self.status} turns={self.turns_used} "
            f"tokens={self.total_tokens}]\n{self.summary}"
        )


async def run_explorer_subagent(
    query: str,
    *,
    router: ModelRouter,
    workspace_root: str | Path,
    symbol_index: SymbolIndex | None = None,
    max_turns: int = 8,
    max_tokens: int = 16_000,
) -> SubagentReport:
    """Run a disposable read-only sub-agent using the ``EXPLORATION`` model route."""
    root = Path(workspace_root).resolve()
    idx = symbol_index or SymbolIndex(root)
    memory = WorkingMemory(goal=query, max_history_tokens=12_000, keep_recent_turns=2)
    budget = BudgetGuard(max_tokens=max_tokens)
    detector = LoopDetector(pivot_threshold=2, stop_threshold=3)
    tools = _explorer_tool_schemas()

    t0 = memory.next_turn()
    memory.append(ChatMessage(role="user", content=query, turn_index=t0))

    turns_used = 0
    final_summary = ""

    for step in range(max_turns):
        turn = t0 if step == 0 else memory.next_turn()
        turns_used += 1

        if budget.check_exceeded():
            return SubagentReport(
                summary=final_summary or "Explorer sub-agent hit token budget.",
                turns_used=turns_used,
                total_tokens=budget.total_tokens,
                cost_usd=budget.total_cost_usd,
                status="budget_exceeded",
            )

        resp = await router.complete(
            role=TaskRole.EXPLORATION,
            messages=memory.build_messages(_EXPLORER_SYSTEM_PROMPT),
            tools=tools,
        )
        budget.record_usage(
            model=resp.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            cost_usd=resp.usage.cost_usd,
        )
        final_summary = resp.content

        raw_tcs = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in resp.tool_calls
        ] or None
        memory.append(
            ChatMessage(role="assistant", content=resp.content, tool_calls=raw_tcs, turn_index=turn)
        )

        if not resp.tool_calls:
            return SubagentReport(
                summary=final_summary,
                turns_used=turns_used,
                total_tokens=budget.total_tokens,
                cost_usd=budget.total_cost_usd,
                status="done",
            )

        for tc in resp.tool_calls:
            output, is_error = _dispatch_readonly_tool(tc, root, idx)
            decision = detector.record(tc.name, tc.arguments, is_error=is_error, error_text=output)
            if decision.action == "pivot":
                output = f"{output}\n{decision.message}"
            memory.append(
                ChatMessage(
                    role="tool",
                    name=tc.name,
                    tool_call_id=tc.id,
                    content=output,
                    turn_index=turn,
                )
            )
            if decision.action == "ask_user":
                return SubagentReport(
                    summary=f"Explorer stopped due to repeated tool errors: {decision.message}",
                    turns_used=turns_used,
                    total_tokens=budget.total_tokens,
                    cost_usd=budget.total_cost_usd,
                    status="stopped",
                )

        await memory.compact()

    return SubagentReport(
        summary=final_summary or "Explorer reached max turns without final summary.",
        turns_used=turns_used,
        total_tokens=budget.total_tokens,
        cost_usd=budget.total_cost_usd,
        status="max_turns",
    )


def _dispatch_readonly_tool(
    tc: ToolCallRequest,
    root: Path,
    idx: SymbolIndex,
) -> tuple[str, bool]:
    args = tc.arguments
    try:
        if tc.name == "read_file":
            res = read_file(
                path=args["path"],
                start_line=int(args.get("start_line", 1)),
                end_line=int(args["end_line"]) if args.get("end_line") is not None else None,
                workspace_root=root,
            )
            return res.format_for_llm(), False
        if tc.name == "search_text":
            matches = search_text(
                pattern=args["pattern"],
                root=args.get("root", "."),
                file_glob=args.get("file_glob"),
                workspace_root=root,
            )
            if not matches:
                return "No matches found.", False
            return "\n".join(f"{m.path}:{m.line}: {m.text}" for m in matches), False
        if tc.name == "get_symbol":
            syms = idx.get_symbol(args["name"])
            if not syms:
                return f"No symbols matching '{args['name']}'.", False
            return "\n".join(s.format_for_llm() for s in syms), False
        if tc.name == "find_references":
            refs = idx.find_references(args["symbol"])
            if not refs:
                return f"No references found for '{args['symbol']}'.", False
            return "\n".join(r.format_for_llm() for r in refs), False
        return f"Read-only explorer cannot run tool: {tc.name}", True
    except Exception as exc:
        return f"Tool '{tc.name}' error: {exc}", True
