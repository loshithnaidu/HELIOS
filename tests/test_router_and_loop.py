"""End-to-end tests for ModelRouter and AgentLoop using httpx.MockTransport."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agent_cli.core.guardrails import BudgetGuard, LoopDetector
from agent_cli.core.loop import AgentEvent, AgentLoop
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole


def _make_mock_router(responses: list[dict]) -> ModelRouter:
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    spec = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="mock-model",
        base_url="https://mock.local/v1",
        tool_profile="full",
    )
    return ModelRouter(
        routes={role: spec for role in TaskRole},
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.asyncio
async def test_agent_loop_edit_verify_and_complete(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    router = _make_mock_router(
        [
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
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "calc.py",
                                                "old_text": "return a - b",
                                                "new_text": "return a + b",
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            },
            {
                "model": "mock-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Fixed add() in calc.py and verified syntax.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            },
        ]
    )

    events: list[AgentEvent] = []
    loop = AgentLoop(
        router=router,
        workspace_root=tmp_path,
        approval_policy="auto",
        event_callback=events.append,
    )
    result = await loop.run("Fix add() in calc.py", stream_tokens=False)

    assert result.status == "done"
    assert result.turns_used == 2
    assert result.files_touched == ["calc.py"]
    assert result.open_errors == []
    assert "return a + b" in target.read_text(encoding="utf-8")
    assert any(e.type == "tool_result" and not e.data["is_error"] for e in events)


@pytest.mark.asyncio
async def test_agent_loop_halts_on_repeated_identical_failure(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")

    failing_call = {
        "model": "mock-model",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_fail",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "app.py",
                                        "old_text": "nonexistent",
                                        "new_text": "x = 2",
                                    }
                                ),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
    }

    router = _make_mock_router([failing_call, failing_call, failing_call])
    loop = AgentLoop(
        router=router,
        workspace_root=tmp_path,
        approval_policy="auto",
        loop_detector=LoopDetector(pivot_threshold=2, stop_threshold=3),
        budget=BudgetGuard(max_tokens=10_000),
    )
    result = await loop.run("Update app.py", stream_tokens=False)

    assert result.status == "needs_user"
    assert result.turns_used == 3


@pytest.mark.asyncio
async def test_agent_loop_injects_project_rules_and_creates_checkpoint(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("RULE_MARKER_XYZ: Keep functions pure.", encoding="utf-8")
    target = tmp_path / "mod.py"
    target.write_text("val = 1\n", encoding="utf-8")

    captured_system: list[str] = []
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
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps(
                                        {"path": "mod.py", "old_text": "val = 1", "new_text": "val = 2"}
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
        },
        {
            "model": "mock-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Updated mod.py."},
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 10},
        },
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        body = json.loads(request.content.decode("utf-8"))
        captured_system.append(body["messages"][0]["content"])
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    spec = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="mock-model",
        base_url="https://mock.local/v1",
    )
    router = ModelRouter(routes={role: spec for role in TaskRole}, transport=httpx.MockTransport(handler))
    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="auto")
    result = await loop.run("Update mod.py", stream_tokens=False)

    assert result.status == "done"
    assert "RULE_MARKER_XYZ" in captured_system[0]
    assert len(loop.checkpoints.list_checkpoints()) == 1
    assert "-val = 1" in loop.checkpoints.diff_checkpoint()


@pytest.mark.asyncio
async def test_agent_loop_plan_mode_blocks_edits(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text("val = 1\n", encoding="utf-8")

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
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps(
                                        {"path": "mod.py", "old_text": "val = 1", "new_text": "val = 2"}
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
        },
        {
            "model": "mock-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Plan: update val in mod.py."},
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 10},
        },
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    spec = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="mock-model",
        base_url="https://mock.local/v1",
    )
    router = ModelRouter(routes={role: spec for role in TaskRole}, transport=httpx.MockTransport(handler))
    loop = AgentLoop(router=router, workspace_root=tmp_path, approval_policy="auto", mode="plan")
    result = await loop.run("Plan changes to @mod.py", stream_tokens=False)

    assert result.status == "done"
    assert target.read_text(encoding="utf-8") == "val = 1\n"
    assert loop.checkpoints.list_checkpoints() == []


@pytest.mark.asyncio
async def test_agent_loop_parallel_read_only_tools(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("alpha = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("beta = 2\n", encoding="utf-8")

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
                                "id": "call_a",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})},
                            },
                            {
                                "id": "call_b",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": "b.py"})},
                            },
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 15},
        },
        {
            "model": "mock-model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Read both files in parallel."},
                }
            ],
            "usage": {"prompt_tokens": 70, "completion_tokens": 10},
        },
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    spec = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="mock-model",
        base_url="https://mock.local/v1",
    )
    router = ModelRouter(routes={role: spec for role in TaskRole}, transport=httpx.MockTransport(handler))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    result = await loop.run("Read a.py and b.py", stream_tokens=False)

    assert result.status == "done"
    assert result.turns_used == 2
    assert loop.telemetry.trace_path.is_file()
