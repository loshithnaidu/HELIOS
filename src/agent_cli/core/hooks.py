"""PreToolUse and PostToolUse lifecycle hooks (Claude Code style)."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable


@dataclass(frozen=True)
class HookContext:
    """Payload passed to PreToolUse / PostToolUse hooks."""

    event: str
    tool_name: str
    arguments: dict[str, Any]
    workspace_root: Path
    output: str = ""
    is_error: bool = False


@dataclass(frozen=True)
class HookDecision:
    """Decision returned by a PreToolUse hook."""

    allow: bool = True
    reason: str = ""


PreHookFn = Callable[[HookContext], Awaitable[HookDecision] | HookDecision]
PostHookFn = Callable[[HookContext], Awaitable[None] | None]


@dataclass(frozen=True)
class _ShellHookRule:
    matcher: str
    command: str

    def matches(self, tool_name: str) -> bool:
        if not self.matcher or self.matcher == "*":
            return True
        return bool(re.search(self.matcher, tool_name))


class HookManager:
    """Manages programmatic and ``.agent/hooks.json`` lifecycle hooks."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._pre_fns: list[PreHookFn] = []
        self._post_fns: list[PostHookFn] = []
        self._pre_shell: list[_ShellHookRule] = []
        self._post_shell: list[_ShellHookRule] = []
        self._load_config()

    def _load_config(self) -> None:
        cfg = self.workspace_root / ".agent" / "hooks.json"
        if not cfg.is_file():
            return
        data = json.loads(cfg.read_text(encoding="utf-8"))
        for item in data.get("PreToolUse") or []:
            if "command" in item:
                self._pre_shell.append(
                    _ShellHookRule(matcher=item.get("matcher", "*"), command=item["command"])
                )
        for item in data.get("PostToolUse") or []:
            if "command" in item:
                self._post_shell.append(
                    _ShellHookRule(matcher=item.get("matcher", "*"), command=item["command"])
                )

    def add_pre_hook(self, fn: PreHookFn) -> None:
        self._pre_fns.append(fn)

    def add_post_hook(self, fn: PostHookFn) -> None:
        self._post_fns.append(fn)

    async def _run_shell_hook(self, command: str, ctx: HookContext) -> tuple[int, str]:
        env = os.environ.copy()
        env["AGENT_HOOK_EVENT"] = ctx.event
        env["AGENT_TOOL_NAME"] = ctx.tool_name
        env["AGENT_TOOL_ARGS"] = json.dumps(ctx.arguments)
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(self.workspace_root),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        payload = json.dumps(
            {
                "event": ctx.event,
                "tool_name": ctx.tool_name,
                "arguments": ctx.arguments,
                "is_error": ctx.is_error,
            }
        ).encode("utf-8")
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(payload), timeout=10.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return 1, "Hook timed out."
        return proc.returncode or 0, stdout.decode("utf-8", errors="replace").strip()

    async def run_pre_tool_use(self, tool_name: str, arguments: dict[str, Any]) -> HookDecision:
        ctx = HookContext(
            event="PreToolUse",
            tool_name=tool_name,
            arguments=arguments,
            workspace_root=self.workspace_root,
        )
        for fn in self._pre_fns:
            res = fn(ctx)
            decision = await res if hasattr(res, "__await__") else res
            if not decision.allow:
                return decision

        for rule in self._pre_shell:
            if not rule.matches(tool_name):
                continue
            code, out = await self._run_shell_hook(rule.command, ctx)
            if code != 0:
                return HookDecision(
                    allow=False,
                    reason=out or f"Blocked by PreToolUse hook ({rule.command})",
                )
        return HookDecision(allow=True)

    async def run_post_tool_use(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        output: str,
        is_error: bool,
    ) -> None:
        ctx = HookContext(
            event="PostToolUse",
            tool_name=tool_name,
            arguments=arguments,
            workspace_root=self.workspace_root,
            output=output,
            is_error=is_error,
        )
        for fn in self._post_fns:
            res = fn(ctx)
            if hasattr(res, "__await__"):
                await res

        for rule in self._post_shell:
            if rule.matches(tool_name):
                await self._run_shell_hook(rule.command, ctx)
