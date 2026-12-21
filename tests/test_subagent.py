"""Tests for ephemeral read-only explorer sub-agent."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.tools.subagent import run_explorer_subagent


@pytest.mark.asyncio
async def test_explorer_subagent_uses_exploration_route_and_returns_summary(tmp_path: Path) -> None:
    (tmp_path / "service.py").write_text(
        "def authenticate(token: str) -> bool:\n    return token == 'secret'\n",
        encoding="utf-8",
    )

    seen_models: list[str] = []
    responses = [
        {
            "model": "fast-explorer",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_sym",
                                "type": "function",
                                "function": {
                                    "name": "get_symbol",
                                    "arguments": json.dumps({"name": "authenticate"}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 40, "completion_tokens": 10},
        },
        {
            "model": "fast-explorer",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "Found authenticate(token: str) -> bool in service.py:1-2.",
                    },
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 15},
        },
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return httpx.Response(200, json=payload)

    fast = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="fast-explorer",
        base_url="https://mock.local/v1",
    )
    flagship = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="flagship-editor",
        base_url="https://mock.local/v1",
    )
    router = ModelRouter(
        routes={
            TaskRole.EXPLORATION: fast,
            TaskRole.SUMMARIZATION: fast,
            TaskRole.TRIAGE: fast,
            TaskRole.PLANNING: flagship,
            TaskRole.EDITING: flagship,
        },
        transport=httpx.MockTransport(handler),
    )

    report = await run_explorer_subagent(
        "Where is authenticate defined?",
        router=router,
        workspace_root=tmp_path,
    )
    assert report.status == "done"
    assert "service.py" in report.summary
    assert all(m == "fast-explorer" for m in seen_models)
