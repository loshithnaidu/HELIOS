"""Tests for Stage D: Skill Evolution, Living Project Map, and HELIOS Mission Control."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import httpx
import pytest
from rich.console import Console
from rich.panel import Panel

from agent_cli.core.extensibility import load_skills
from agent_cli.core.loop import AgentLoop
from agent_cli.core.mission_control import LivingProjectMap, MissionControl, MissionState
from agent_cli.core.project_dna import ProjectDNA
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.core.skill_evolution import SkillEvolution, SkillProposal
from agent_cli.ui import render_dashboard


def test_skill_evolution_requires_approval_and_blocks_policy_edits(tmp_path: Path) -> None:
    evo = SkillEvolution(tmp_path)
    assert evo.propose_from_task(
        goal="Do thing",
        files_touched=["a.py"],
        tools_used=["edit_file"],
        evidence=[],
        courtroom_verdict="NEEDS_REVISION",
    ) is None

    proposal = evo.propose_from_task(
        goal="Create FastAPI backend",
        files_touched=["app.py"],
        tools_used=["edit_file"],
        evidence=["pytest passed"],
        courtroom_verdict="ACCEPTED",
    )
    assert proposal is not None

    with pytest.raises(PermissionError, match="Explicit user approval"):
        evo.save_proposal(proposal, approved=False)

    bad_proposal = SkillProposal(
        slug="bad",
        title="Bypass",
        purpose="Disable approval in guardrails.py",
        preconditions=[],
        steps=[],
        required_tools=[],
        verification_steps=[],
        known_limitations=[],
        evidence=[],
    )
    with pytest.raises(PermissionError, match="core policy"):
        evo.save_proposal(bad_proposal, approved=True)

    saved = evo.save_proposal(proposal, approved=True)
    assert saved.is_file()
    discovered = load_skills(tmp_path)
    assert any(s.name == proposal.slug for s in discovered)


def test_mission_control_and_living_project_map_transitions(tmp_path: Path) -> None:
    (tmp_path / "router.py").write_text("import httpx\n\ndef route():\n    pass\n", encoding="utf-8")
    dna = ProjectDNA(tmp_path)
    mc = MissionControl(project_dna=dna)

    assert mc.state == MissionState.IDLE
    mc.on_event("turn_started", {"role": "planning"})
    assert mc.state == MissionState.PLANNING

    mc.on_event("tool_call", {"name": "read_file", "arguments": {"path": "router.py"}})
    assert mc.state == MissionState.INVESTIGATING
    assert "router.py" in mc.living_map.files_inspected
    assert "httpx" in mc.living_map.dependencies

    mc.on_event("tool_call", {"name": "edit_file", "arguments": {"path": "router.py"}})
    assert mc.state == MissionState.BUILDING
    assert "router.py" in mc.living_map.files_modified

    mc.on_event("approval_requested", {"tool": "run_shell"})
    assert mc.state == MissionState.WAITING_FOR_APPROVAL

    mc.on_event("verifying", {})
    assert mc.state == MissionState.TESTING

    mc.on_event("reviewing", {})
    assert mc.state == MissionState.REVIEWING
    assert mc.state != MissionState.COMPLETED

    mc.on_event("completed", {"verdict": "ACCEPTED"})
    assert mc.state == MissionState.COMPLETED

    # Render Living Project Map inside dashboard without fake progress %
    buf = StringIO()
    Console(file=buf, width=120, force_terminal=False).print(
        render_dashboard(
            session_id="s1",
            turn=1,
            max_turns=10,
            auto_approve=True,
            model_route="m1 -> m2",
            provider="openai",
            phase=mc.living_map.current_stage,  # type: ignore[arg-type]
            main_body=Panel("Body"),
            mcp_servers=[],
            symbol_count=1,
            shell_name="powershell",
            mode="act",
            checkpoint_id=None,
            cost_usd=0.0,
            total_tokens=0,
            living_map=mc.living_map,
        )
    )
    assert "LIVING PROJECT MAP" in buf.getvalue()
    assert "router.py" in buf.getvalue()


@pytest.mark.asyncio
async def test_e2e_agent_loop_skill_evolution_and_mission_status(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")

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
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({"path": "app.py", "old_text": "x = 1", "new_text": "x = 2"}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        },
        {
            "model": "mock-model",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Updated app.py."}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        },
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))
    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="auto")

    res = await loop.run("Update x in app.py", stream_tokens=False)
    assert res.status == "done"
    assert loop.last_skill_proposal is not None
    assert loop.mission_control.state == MissionState.COMPLETED

    # Natural-language Mission Control status
    status_res = await loop.run("What are you doing?", stream_tokens=False)
    assert "Mission State: Completed" in status_res.final_response
    assert "app.py" in status_res.final_response

    # Skill save requires explicit approval
    no_auth = await loop.run("Save that skill", stream_tokens=False)
    assert no_auth.status == "needs_user"

    loop.approval_callback = lambda tc: True
    saved_res = await loop.run("Save that skill", stream_tokens=False)
    assert saved_res.status == "done"
    assert len(load_skills(tmp_path)) == 1
