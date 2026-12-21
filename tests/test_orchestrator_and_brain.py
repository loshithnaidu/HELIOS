"""Tests for multi-agent orchestrator, write locks, cancellation, ProjectBrain, and extensibility."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from agent_cli.core.extensibility import (
    ConfigProfile,
    ProfileManager,
    load_custom_agents,
    load_global_instructions,
    load_plugins,
    load_skills,
)
from agent_cli.core.loop import AgentLoop
from agent_cli.core.orchestrator import (
    AgentOrchestrator,
    AgentRoleName,
    AgentTask,
    WriteLockManager,
)
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.storage.brain import ProjectBrain
from agent_cli.tools.mascot_bridge import MascotBridge


@pytest.mark.asyncio
async def test_write_lock_manager_prevents_simultaneous_conflict() -> None:
    locks = WriteLockManager()
    assert await locks.acquire("task_a", ["src/app.py"]) is True
    assert await locks.acquire("task_b", ["src/app.py"]) is False
    assert await locks.acquire("task_b", ["src/other.py"]) is True
    await locks.release("task_a")
    assert await locks.acquire("task_b", ["src/app.py"]) is True


@pytest.mark.asyncio
async def test_orchestrator_dag_execution_and_cancellation(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "mock-model",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "completed"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={role: spec for role in TaskRole}, transport=httpx.MockTransport(handler))
    orch = AgentOrchestrator(router=router, workspace_root=tmp_path)

    tasks = [
        AgentTask(id="explore", role=AgentRoleName.EXPLORER, prompt="Scan repo"),
        AgentTask(id="arch", role=AgentRoleName.ARCHITECT, prompt="Design module"),
        AgentTask(
            id="code",
            role=AgentRoleName.CODER,
            prompt="Implement module",
            depends_on=["explore", "arch"],
            owned_paths=["mod.py"],
        ),
        AgentTask(id="review", role=AgentRoleName.REVIEWER, prompt="Review diff", depends_on=["code"]),
    ]
    res = await orch.run_dag(tasks)
    assert res.status == "done"
    assert set(res.outcomes.keys()) == {"explore", "arch", "code", "review"}

    # Cancellation
    cancel = asyncio.Event()
    cancel.set()
    res_cancel = await orch.run_dag(tasks, cancel_event=cancel)
    assert res_cancel.status == "cancelled"


@pytest.mark.asyncio
async def test_agent_loop_cancellation(tmp_path: Path) -> None:
    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={role: spec for role in TaskRole})
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    cancel = asyncio.Event()
    cancel.set()
    res = await loop.run("Do something", stream_tokens=False, cancel_event=cancel)
    assert res.status == "cancelled"


def test_project_brain_crud_and_context(tmp_path: Path) -> None:
    brain = ProjectBrain(tmp_path)
    e1 = brain.add("architecture", "Router", "Uses TaskRole mapping")
    brain.add("solution", "Windows Encoding", "Use -EncodedCommand for PowerShell")

    assert len(brain.list_entries()) == 2
    assert len(brain.search("PowerShell")) == 1
    assert "Router" in brain.render_context()
    assert brain.delete(e1.id) is True
    assert len(brain.list_entries()) == 1
    assert brain.clear() == 1


def test_extensibility_skills_plugins_agents_and_profiles(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "instructions.md").write_text("Global rule: be concise.", encoding="utf-8")

    skill_dir = tmp_path / ".agent" / "skills" / "testing"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("# Testing Skill\nRun pytest.", encoding="utf-8")

    plug_dir = tmp_path / ".agent" / "plugins" / "lint"
    plug_dir.mkdir(parents=True)
    (plug_dir / "plugin.json").write_text(
        json.dumps({"name": "lint", "version": "1.0.0", "description": "Ruff plugin"}),
        encoding="utf-8",
    )

    agents_dir = tmp_path / ".agent" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "security.md").write_text("# Security Auditor\ncan_write: false", encoding="utf-8")

    assert "be concise" in load_global_instructions(home)
    assert load_skills(tmp_path, home_dir=home)[0].name == "testing"
    assert load_plugins(tmp_path, home_dir=home)[0].name == "lint"
    assert load_custom_agents(tmp_path)[0].name == "security"

    pm = ProfileManager(home / "profiles.json")
    pm.save_profile(ConfigProfile(name="custom", zero_cost_mode=True))
    assert pm.load_all()["custom"].zero_cost_mode is True


def test_mascot_bridge_capabilities() -> None:
    bridge = MascotBridge()
    cap = bridge.detect_capabilities()
    assert isinstance(cap.protocol, str)
