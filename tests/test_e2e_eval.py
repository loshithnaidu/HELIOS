"""End-to-end evaluation suite covering 8 real-world coding scenarios on temporary repos."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

from agent_cli.core.loop import AgentLoop
from agent_cli.core.orchestrator import AgentOrchestrator, AgentRoleName, AgentTask
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.storage.sessions import SessionStore


def _scripted_router(scripted_responses: list[dict]) -> ModelRouter:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = scripted_responses[min(idx, len(scripted_responses) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    spec = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="eval-model",
        base_url="https://mock.local/v1",
        tool_profile="full",
    )
    return ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))


def _tc_msg(calls: list[tuple[str, dict]]) -> dict:
    return {
        "model": "eval-model",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for i, (name, args) in enumerate(calls)
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
    }


def _done_msg(text: str) -> dict:
    return {
        "model": "eval-model",
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 10},
    }


@pytest.mark.asyncio
async def test_e2e_1_create_small_app_and_run_tests(tmp_path: Path) -> None:
    py = sys.executable
    router = _scripted_router(
        [
            _tc_msg(
                [
                    (
                        "edit_file",
                        {
                            "path": "todo.py",
                            "old_text": "",
                            "new_text": "def add_task(items: list[str], title: str) -> list[str]:\n    return [*items, title]\n",
                            "create_if_missing": True,
                        },
                    ),
                    (
                        "edit_file",
                        {
                            "path": "test_todo.py",
                            "old_text": "",
                            "new_text": "from todo import add_task\n\ndef test_add():\n    assert add_task([], 'buy milk') == ['buy milk']\n",
                            "create_if_missing": True,
                        },
                    ),
                ]
            ),
            _tc_msg([("run_shell", {"command": f'"{py}" -m pytest test_todo.py -q'})]),
            _done_msg("Created todo app and verified tests pass."),
        ]
    )
    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="auto")
    res = await loop.run("Create a todo helper and unit test", stream_tokens=False)
    assert res.status == "done"
    assert (tmp_path / "todo.py").is_file()
    assert (tmp_path / "test_todo.py").is_file()


@pytest.mark.asyncio
async def test_e2e_2_fix_failing_unit_test(tmp_path: Path) -> None:
    (tmp_path / "math_lib.py").write_text("def sub(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_math.py").write_text("from math_lib import sub\n\ndef test_sub():\n    assert sub(5, 2) == 3\n", encoding="utf-8")

    py = sys.executable
    router = _scripted_router(
        [
            _tc_msg([("run_shell", {"command": f'"{py}" -m pytest test_math.py -q'})]),
            _tc_msg([("edit_file", {"path": "math_lib.py", "old_text": "return a + b", "new_text": "return a - b"})]),
            _tc_msg([("run_shell", {"command": f'"{py}" -m pytest test_math.py -q'})]),
            _done_msg("Fixed sub() and verified test_math.py passes."),
        ]
    )
    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="auto")
    res = await loop.run("Fix failing test_math.py", stream_tokens=False)
    assert res.status == "done"
    assert "return a - b" in (tmp_path / "math_lib.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_e2e_3_4_5_6_7_multifile_refactor_recover_resume_rewind(tmp_path: Path) -> None:
    (tmp_path / "models.py").write_text("class User:\n    def __init__(self, name: str):\n        self.name = name\n", encoding="utf-8")
    (tmp_path / "service.py").write_text("from models import User\n\ndef greet(u: User) -> str:\n    return u.name\n", encoding="utf-8")

    py = sys.executable
    router = _scripted_router(
        [
            # 3 & 4: multi-file edit + AST symbol refactor
            _tc_msg(
                [
                    ("get_symbol", {"name": "greet"}),
                    (
                        "edit_file",
                        {
                            "path": "service.py",
                            "old_text": "",
                            "new_text": "def greet(u: User) -> str:\n    return f'Hello, {u.name}'\n",
                            "symbol_name": "greet",
                        },
                    ),
                ]
            ),
            # 5: failed command followed by recovery
            _tc_msg([("run_shell", {"command": f'"{py}" -c "import sys; sys.exit(1)"'})]),
            _tc_msg([("run_shell", {"command": f'"{py}" -c "from service import greet; from models import User; assert greet(User(\'Ada\')) == \'Hello, Ada\'"'})]),
            _done_msg("Refactored greet and verified."),
        ]
    )

    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="auto")
    res = await loop.run("Refactor greet", stream_tokens=False)
    assert res.status == "done"
    assert "Hello, {u.name}" in (tmp_path / "service.py").read_text(encoding="utf-8")

    # 6: Save & resume session
    store = SessionStore(tmp_path)
    sid = store.save(loop.memory, loop.budget, session_id="e2e_sess")
    mem2, budget2 = store.load(sid)
    assert mem2.state.files_touched == ["service.py"]
    assert budget2.total_tokens > 0

    # 7: Diff & rewind checkpoint
    assert "-    return u.name" in loop.checkpoints.diff_checkpoint()
    rewound = loop.checkpoints.rewind_checkpoint()
    assert "service.py" in rewound
    assert "return u.name" in (tmp_path / "service.py").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_e2e_8_coordinate_multiple_agents_without_conflict(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("b = 1\n", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_done_msg("done"))

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="eval-model", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))
    orch = AgentOrchestrator(router=router, workspace_root=tmp_path)

    res = await orch.run_dag(
        [
            AgentTask(id="exp", role=AgentRoleName.EXPLORER, prompt="Explore"),
            AgentTask(id="c1", role=AgentRoleName.CODER, prompt="Edit a.py", depends_on=["exp"], owned_paths=["a.py"]),
            AgentTask(id="c2", role=AgentRoleName.CODER, prompt="Edit b.py", depends_on=["exp"], owned_paths=["b.py"]),
            AgentTask(id="rev", role=AgentRoleName.REVIEWER, prompt="Review", depends_on=["c1", "c2"]),
        ]
    )
    assert res.status == "done"
    assert len(res.outcomes) == 4
