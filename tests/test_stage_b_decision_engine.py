"""Unit and E2E integration tests for Stage B (Courtroom, Human Intent Debugger, Agent Energy)."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from agent_cli.core.courtroom import AgentCourtroom, CourtroomEvidence
from agent_cli.core.energy import AgentEnergyManager, EnergyBudget
from agent_cli.core.intent_debugger import HumanIntentDebugger
from agent_cli.core.intent_guardian import IntentGuardian
from agent_cli.core.loop import AgentEvent, AgentLoop, TurnPhase
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.ui import HeliosLiveView


def test_energy_manager_limits_and_unknown_pricing() -> None:
    mgr = AgentEnergyManager(
        budget=EnergyBudget(
            max_model_calls=2,
            max_retries=1,
            max_duration_seconds=60.0,
            max_cost_usd=0.0,
        )
    )
    # Unknown token usage & unknown pricing must remain unknown (not zero)
    mgr.record_model_call(
        model="custom-model",
        input_tokens=None,
        output_tokens=None,
        cost_usd=None,
        pricing_known=False,
    )
    assert mgr.unknown_token_calls == 1
    assert mgr.unknown_pricing_calls == 1
    assert "UNKNOWN pricing" in mgr.format_energy_report()

    # Hitting model-call limit
    mgr.record_model_call(model="custom-model", input_tokens=10, output_tokens=5, cost_usd=0.0, pricing_known=True)
    status = mgr.check_limits()
    assert status.exceeded is True
    assert "Model-call limit" in status.reason

    # Retry limit
    mgr_retry = AgentEnergyManager(budget=EnergyBudget(max_retries=1))
    mgr_retry.record_retry(2)
    assert mgr_retry.check_limits().exceeded is True

    # Duration limit
    mgr_time = AgentEnergyManager(budget=EnergyBudget(max_duration_seconds=0.0))
    assert mgr_time.check_limits().exceeded is True

    # Zero-paid-budget enforcement
    mgr_cost = AgentEnergyManager(budget=EnergyBudget(max_cost_usd=0.0))
    mgr_cost.record_model_call(model="gpt-4o", input_tokens=100, output_tokens=50, cost_usd=0.01, pricing_known=True)
    assert mgr_cost.check_limits().exceeded is True


def test_intent_debugger_offline_violation_and_unknown_status(tmp_path: Path) -> None:
    ig = IntentGuardian(tmp_path)
    req_off = ig.add_requirement("Application must work offline", category="constraint", provenance="user_confirmed")
    req_feat = ig.add_requirement("Support exporting CSV", category="objective", provenance="user_confirmed")

    # Even if tests pass, a remote URL in touched file violates the offline requirement
    (tmp_path / "client.py").write_text('URL = "https://api.example.com/v1"\n', encoding="utf-8")
    dbg = HumanIntentDebugger(tmp_path, intent_guardian=ig)

    report = dbg.verify(
        files_touched=["client.py"],
        open_errors=[],
        tests_passed=True,
        tests_ran=True,
    )
    verdicts = {v.requirement_id: v for v in report.verdicts}
    assert verdicts[req_off.id].status == "NOT_SATISFIED"
    assert any("client.py:1" in ref for ref in verdicts[req_off.id].evidence_references)
    assert verdicts[req_feat.id].status == "SATISFIED"

    # Missing test evidence -> UNKNOWN for a fresh active requirement
    req_json = ig.add_requirement("Support importing JSON", category="objective", provenance="user_confirmed")
    report_no_tests = dbg.verify(
        files_touched=["other.py"],
        open_errors=[],
        tests_passed=False,
        tests_ran=False,
    )
    verdicts2 = {v.requirement_id: v for v in report_no_tests.verdicts}
    assert verdicts2[req_json.id].status == "UNKNOWN"


@pytest.mark.asyncio
async def test_courtroom_verdicts_and_timeout(tmp_path: Path) -> None:
    dbg = HumanIntentDebugger(tmp_path)
    empty_report = dbg.verify(files_touched=[], open_errors=[], tests_passed=False, tests_ran=False)

    court = AgentCourtroom(max_revisions=2, review_timeout_seconds=0.1)

    # 1. Accepted lightweight
    res_ok = await court.review(
        CourtroomEvidence(
            files_touched=["a.py"],
            open_errors=[],
            edit_verifications_ok=1,
            tests_ran=False,
            tests_passed=False,
            shell_failures=0,
            intent_report=empty_report,
        )
    )
    assert res_ok.verdict == "ACCEPTED"
    assert res_ok.review_mode == "lightweight"

    # 2. Rejected due to open errors
    res_err = await court.review(
        CourtroomEvidence(
            files_touched=["a.py"],
            open_errors=["SyntaxError line 3"],
            edit_verifications_ok=0,
            tests_ran=False,
            tests_passed=False,
            shell_failures=0,
            intent_report=empty_report,
        )
    )
    assert res_err.verdict == "NEEDS_REVISION"

    # 3. Missing evidence on multi-file edit
    res_insuff = await court.review(
        CourtroomEvidence(
            files_touched=["a.py", "b.py"],
            open_errors=[],
            edit_verifications_ok=2,
            tests_ran=False,
            tests_passed=False,
            shell_failures=0,
            intent_report=empty_report,
        )
    )
    assert res_insuff.verdict == "INSUFFICIENT_EVIDENCE"
    assert res_insuff.review_mode == "full"

    # 4. Timeout handling
    async def slow_critic(ev: CourtroomEvidence) -> list[str]:
        await asyncio.sleep(1.0)
        return []

    court_slow = AgentCourtroom(review_timeout_seconds=0.05, optional_critic=slow_critic)
    res_to = await court_slow.review(
        CourtroomEvidence(
            files_touched=["a.py", "b.py"],
            open_errors=[],
            edit_verifications_ok=2,
            tests_ran=True,
            tests_passed=True,
            shell_failures=0,
            intent_report=empty_report,
        )
    )
    assert res_to.verdict == "INSUFFICIENT_EVIDENCE"
    assert "timed out" in res_to.reason.lower()


@pytest.mark.asyncio
async def test_e2e_agent_loop_courtroom_revision_and_introspection(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")

    # Turn 1: Builder introduces a syntax error -> Courtroom rejects (NEEDS_REVISION)
    # Turn 2: Builder fixes the syntax error -> Courtroom accepts (ACCEPTED)
    responses = [
        {
            "model": "mock-model",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_bad",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({"path": "app.py", "old_text": "x = 1", "new_text": "x = ("}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 10},
        },
        {
            "model": "mock-model",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 5},
        },
        {
            "model": "mock-model",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_fix",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({"path": "app.py", "old_text": "x = (", "new_text": "x = 2"}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10},
        },
        {
            "model": "mock-model",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Fixed app.py."}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 5},
        },
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    events: list[AgentEvent] = []
    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))
    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="auto", event_callback=events.append)

    res = await loop.run("Update x in app.py", stream_tokens=False)
    assert res.status == "done"
    assert res.courtroom_verdict == "ACCEPTED"
    assert "x = 2" in target.read_text(encoding="utf-8")

    event_types = [e.type for e in events]
    assert "revising" in event_types
    assert event_types.index("verifying") < event_types.index("completed")
    assert event_types.index("reviewing") < event_types.index("completed")

    # Natural-language introspection (zero LLM calls)
    energy_ans = await loop.run("How much energy did this task consume?", stream_tokens=False)
    assert "Model calls:" in energy_ans.final_response
    verdict_ans = await loop.run("Why did you reject the implementation?", stream_tokens=False)
    assert "Courtroom verdict: ACCEPTED" in verdict_ans.final_response
    req_ans = await loop.run("Which requirements are unfinished?", stream_tokens=False)
    assert "requirements" in req_ans.final_response.lower()


def test_mascot_live_view_stage_b_events() -> None:
    view = HeliosLiveView(
        console=Console(file=StringIO(), width=120, force_terminal=False),
        session_id="s1",
        max_turns=10,
        auto_approve=True,
        model_route="m1 -> m2",
        provider="openai",
        shell_name="powershell",
    )
    view.handle_event(AgentEvent(type="verifying", turn=1))
    assert view.phase != TurnPhase.DONE
    view.handle_event(AgentEvent(type="reviewing", turn=1))
    assert view.phase != TurnPhase.DONE
    view.handle_event(AgentEvent(type="revising", turn=1, data={"attempt": 1, "reason": "fix"}))
    assert view.phase == TurnPhase.EXECUTING_TOOLS
    view.handle_event(AgentEvent(type="completed", turn=1))
    assert view.phase == TurnPhase.DONE
