"""Tests for PreToolUse and PostToolUse lifecycle hooks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent_cli.core.hooks import HookDecision, HookManager


@pytest.mark.asyncio
async def test_programmatic_pre_and_post_hooks(tmp_path: Path) -> None:
    mgr = HookManager(tmp_path)
    seen_post: list[str] = []

    def block_rm(ctx):
        if ctx.tool_name == "run_shell" and "rm -rf" in ctx.arguments.get("command", ""):
            return HookDecision(allow=False, reason="Dangerous rm -rf blocked by policy.")
        return HookDecision(allow=True)

    mgr.add_pre_hook(block_rm)
    mgr.add_post_hook(lambda ctx: seen_post.append(ctx.tool_name))

    d_bad = await mgr.run_pre_tool_use("run_shell", {"command": "rm -rf /"})
    assert d_bad.allow is False
    assert "Dangerous rm -rf" in d_bad.reason

    d_ok = await mgr.run_pre_tool_use("read_file", {"path": "a.py"})
    assert d_ok.allow is True

    await mgr.run_post_tool_use("read_file", {"path": "a.py"}, "content", False)
    assert seen_post == ["read_file"]


@pytest.mark.asyncio
async def test_shell_hook_from_hooks_json(tmp_path: Path) -> None:
    (tmp_path / ".agent").mkdir()
    cmd = f'"{sys.executable}" -c "import sys; sys.exit(2)"'
    (tmp_path / ".agent" / "hooks.json").write_text(
        json.dumps({"PreToolUse": [{"matcher": "edit_file", "command": cmd}]}),
        encoding="utf-8",
    )

    mgr = HookManager(tmp_path)
    decision = await mgr.run_pre_tool_use("edit_file", {"path": "x.py"})
    assert decision.allow is False
