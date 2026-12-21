"""Tests for tiered working memory, loop detector, and budget guard."""

from __future__ import annotations

import pytest

from agent_cli.core.guardrails import BudgetGuard, LoopDetector
from agent_cli.core.memory import ChatMessage, WorkingMemory


@pytest.mark.asyncio
async def test_working_memory_pins_state_and_compacts_stale_tools() -> None:
    mem = WorkingMemory(
        goal="Fix parser bug",
        max_history_tokens=400,
        keep_recent_turns=1,
        stale_tool_char_limit=80,
    )
    mem.state.add_constraint("Do not break Windows PowerShell")
    mem.state.record_file("src/parser.py")
    mem.state.add_fact("pytest passes on baseline")

    t1 = mem.next_turn()
    mem.append(ChatMessage(role="user", content="Check parser.py", turn_index=t1))
    mem.append(
        ChatMessage(
            role="tool",
            name="read_file",
            tool_call_id="call_1",
            content="line 1: def parse():\n" + ("x = 1\n" * 120),
            turn_index=t1,
        )
    )

    t2 = mem.next_turn()
    mem.append(ChatMessage(role="user", content="Now run tests", turn_index=t2))
    mem.append(
        ChatMessage(
            role="tool",
            name="run_shell",
            tool_call_id="call_2",
            content="10 passed",
            turn_index=t2,
        )
    )

    stats = await mem.compact()
    assert stats["pruned_tools"] == 1

    msgs = mem.build_messages("You are an agent.", static_rules="Always verify.")
    assert msgs[0]["role"] == "system"
    assert "You are an agent." in msgs[0]["content"]
    assert "Always verify." in msgs[0]["content"]
    assert msgs[0]["cache_control"] == {"type": "ephemeral"}
    assert msgs[1]["role"] == "system"
    assert "Fix parser bug" in msgs[1]["content"]
    assert "src/parser.py" in msgs[1]["content"]
    assert "Do not break Windows PowerShell" in msgs[1]["content"]
    assert any("[compacted read_file output" in m["content"] for m in msgs if m["role"] == "tool")


def test_loop_detector_pivot_and_stop() -> None:
    detector = LoopDetector(pivot_threshold=2, stop_threshold=3)
    d1 = detector.record("edit_file", {"path": "a.py"}, is_error=True, error_text="old_text not found")
    assert d1.action == "continue"

    d2 = detector.record("edit_file", {"path": "a.py"}, is_error=True, error_text="old_text not found")
    assert d2.action == "pivot"
    assert "LOOP GUARDRAIL" in d2.message

    d3 = detector.record("edit_file", {"path": "a.py"}, is_error=True, error_text="old_text not found")
    assert d3.action == "ask_user"


def test_budget_guard_limits() -> None:
    guard = BudgetGuard(max_tokens=1000, max_cost_usd=0.05)
    guard.record_usage(model="gpt-4o-mini", input_tokens=400, output_tokens=200, cost_usd=0.01)
    assert guard.check_exceeded() is None

    guard.record_usage(model="gpt-4o", input_tokens=300, output_tokens=200, cost_usd=0.01)
    reason = guard.check_exceeded()
    assert reason is not None
    assert "Token budget exceeded" in reason


def test_confidence_approval_tiers() -> None:
    from agent_cli.core.guardrails import classify_approval_tier

    assert classify_approval_tier("read_file", {"path": "a.py"}) == "auto"
    assert classify_approval_tier("run_shell", {"command": "pytest tests/ -q"}) == "auto"
    assert classify_approval_tier("edit_file", {"path": "a.py"}) == "ask_once"
    assert classify_approval_tier("run_shell", {"command": "rm -rf /tmp/foo"}) == "hard_confirm"
