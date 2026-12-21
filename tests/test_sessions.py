"""Tests for persistent SQLite session store."""

from __future__ import annotations

from pathlib import Path

from agent_cli.core.guardrails import BudgetGuard
from agent_cli.core.memory import ChatMessage, WorkingMemory
from agent_cli.storage.sessions import SessionStore


def test_session_save_load_and_list(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    mem = WorkingMemory(goal="Refactor auth")
    mem.state.record_file("auth.py")
    t1 = mem.next_turn()
    mem.append(ChatMessage(role="user", content="Check auth.py", turn_index=t1))

    budget = BudgetGuard(max_tokens=5000)
    budget.record_usage(model="gpt-4o", input_tokens=120, output_tokens=30, cost_usd=0.002)

    sid = store.save(mem, budget, session_id="sess_test1")
    assert sid == "sess_test1"

    restored_mem, restored_budget = store.load("sess_test1", max_tokens=5000)
    assert restored_mem.state.goal == "Refactor auth"
    assert restored_mem.state.files_touched == ["auth.py"]
    assert len(restored_mem.history) == 1
    assert restored_budget.total_tokens == 150

    summaries = store.list_sessions()
    assert len(summaries) == 1
    assert summaries[0].session_id == "sess_test1"
