"""Unit and end-to-end integration tests for Stage A (Intent Guardian, Project DNA, Failure DNA)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

from agent_cli.core.failure_dna import FailureDNA, redact_secrets
from agent_cli.core.intent_guardian import IntentGuardian
from agent_cli.core.loop import AgentLoop
from agent_cli.core.project_dna import ProjectDNA
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole


def test_intent_guardian_provenance_and_conflict_detection(tmp_path: Path) -> None:
    ig = IntentGuardian(tmp_path)
    # Inferred preference must NOT trigger a confirmed-requirement conflict
    ig.add_requirement("must remain completely free", category="budget", provenance="inferred")
    assert ig.check_conflicts("Add a paid cloud API") == []

    # Confirmed requirement MUST trigger conflict
    rec = ig.add_requirement("The project must remain completely free", category="budget", provenance="user_confirmed")
    assert rec.id == "REQ-002"
    conflicts = ig.check_conflicts("Add a paid cloud API")
    assert len(conflicts) == 1
    assert conflicts[0].requirement_id == "REQ-002"


def test_project_dna_incremental_updates(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text('"""CLI entrypoint."""\nimport os\n\ndef main():\n    pass\n', encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_main.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    dna = ProjectDNA(tmp_path)
    s1 = dna.refresh()
    assert s1["updated"] == 2
    assert s1["skipped"] == 0

    s2 = dna.refresh()
    assert s2["updated"] == 0
    assert s2["skipped"] == 2

    ctx = dna.relevant_context_for("Update main CLI entrypoint")
    assert "main.py" in ctx
    assert "tests/test_main.py" in ctx


def test_failure_dna_redacts_secrets_and_enforces_verification(tmp_path: Path) -> None:
    assert "***" in redact_secrets("Error calling https://api.test?key=AIzaSySecret123456 with sk-abcdef1234567890")
    assert "AIzaSySecret123456" not in redact_secrets("AIzaSySecret123456")

    fdna = FailureDNA(tmp_path)
    with pytest.raises(ValueError, match="verification_evidence"):
        fdna.record_failure(operation="pip install", error_message="boom", verified=True)

    f1 = fdna.record_failure(
        operation="run_shell",
        error_message="ModuleNotFoundError: foo with Bearer secret.jwt.token",
        files=["app.py"],
        verified=False,
    )
    assert "secret.jwt.token" not in f1.error_message
    assert f1.verified is False

    verified = fdna.verify_resolution(
        f1.id,
        root_cause="Missing foo module",
        resolution="Use Python 3.12 venv",
        verification_evidence="pytest passed 10/10",
    )
    assert verified.verified is True
    matches = fdna.find_relevant_failures(query="ModuleNotFoundError foo", verified_only=True)
    assert len(matches) == 1
    assert "Use Python 3.12 venv" in matches[0].resolution


@pytest.mark.asyncio
async def test_e2e_agent_loop_intent_conflict_and_dna_injection(tmp_path: Path) -> None:
    (tmp_path / "providers.py").write_text('"""Provider registry."""\nclass ProviderRegistry:\n    pass\n', encoding="utf-8")

    llm_called = False
    captured_systems: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_called
        llm_called = True
        body = json.loads(request.content.decode("utf-8"))
        captured_systems.append("\n".join(m["content"] for m in body["messages"] if m["role"] == "system"))
        return httpx.Response(
            200,
            json={
                "model": "mock-model",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Constraint recorded."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))
    loop = AgentLoop(router=router, workspace_root=tmp_path)

    # 1. User states natural-language constraint -> captured by IntentGuardian & ProjectDNA injected
    res1 = await loop.run("Remember that this project must remain completely free.", stream_tokens=False)
    assert res1.status == "done"
    assert llm_called is True
    assert "providers.py" in captured_systems[0] or "<confirmed_intent>" in captured_systems[0]

    # 2. User later asks for a paid cloud API -> IntentGuardian halts BEFORE calling LLM
    llm_called = False
    res2 = await loop.run("Add a paid cloud API.", stream_tokens=False)
    assert res2.status == "needs_user"
    assert "conflict" in res2.final_response.lower()
    assert llm_called is False


@pytest.mark.asyncio
async def test_e2e_failure_dna_surfaces_verified_resolution_on_tool_error(tmp_path: Path) -> None:
    fdna = FailureDNA(tmp_path)
    fdna.record_failure(
        operation="run_shell",
        error_message="exit_code=2 broken_flag",
        resolution="Remove --broken-flag and run pytest directly",
        verification_evidence="pytest exited 0",
        verified=True,
    )

    py = sys.executable
    captured_tool_outputs: list[str] = []

    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        body = json.loads(request.content.decode("utf-8"))
        for m in body["messages"]:
            if m["role"] == "tool":
                captured_tool_outputs.append(m["content"])
        if idx == 0:
            idx += 1
            return httpx.Response(
                200,
                json={
                    "model": "mock-model",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "run_shell",
                                            "arguments": json.dumps({"command": f'"{py}" -c "import sys; print(\'broken_flag\'); sys.exit(2)"'}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "mock-model",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Saw past resolution."}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5},
            },
        )

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))
    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="auto")
    res = await loop.run("Run command", stream_tokens=False)

    assert res.status == "done"
    assert any("past_verified_resolutions" in out for out in captured_tool_outputs)
    assert any("Remove --broken-flag" in out for out in captured_tool_outputs)
