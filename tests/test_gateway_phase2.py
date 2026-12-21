"""Tests for Universal Model Gateway Phase 1 (paid consent, tool check) and Phase 2 (profiles, routing, benchmark)."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from agent_cli.core.loop import AgentLoop
from agent_cli.core.profiles import ModelCapabilityProfile, ProviderHealthMonitor, run_coding_benchmark
from agent_cli.core.providers import ProviderConfigStore
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole, verify_tool_calling
from agent_cli.tui.app import HeliosTUIApp


@pytest.mark.asyncio
async def test_tui_paid_model_requires_explicit_approval(tmp_path: Path) -> None:
    spec = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="paid-pro",
        base_url="https://mock.local/v1",
        api_key_env="OPENAI_API_KEY",
        input_cost_per_1m=2.5,
        output_cost_per_1m=10.0,
    )
    router = ModelRouter(
        routes={r: spec for r in TaskRole},
        require_billable_consent=True,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
    )
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=100),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )

    consent_task = asyncio.create_task(app._on_billable_consent(spec))
    await asyncio.sleep(0.01)
    assert app.state.active_popup == "approval"
    assert app.state.approval_dialog is not None
    assert app.state.approval_dialog.selected_option == "reject"  # safest default
    app.handle_key("LEFT")  # move to Approve once
    app.handle_key("ENTER")
    assert await consent_task is True


@pytest.mark.asyncio
async def test_verify_tool_calling_and_routing_policies(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("tools") and len(body["tools"]) == 1 and body["tools"][0]["function"]["name"] == "ping_tool":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "t1", "type": "function", "function": {"name": "ping_tool", "arguments": '{"ok": true}'}}
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                },
            )
        return httpx.Response(500, json={"error": "primary down"})

    free_cloud = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="free-model", base_url="https://mock.local/v1")
    local_mod = ModelSpec(provider=ProviderKind.OLLAMA, model="qwen-local", base_url="http://localhost:11434/v1", is_local=True)
    paid_mod = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="paid-model",
        base_url="https://mock.local/v1",
        api_key_env="OPENAI_API_KEY",
        input_cost_per_1m=5.0,
        output_cost_per_1m=15.0,
    )

    hm = ProviderHealthMonitor()
    router = ModelRouter(
        routes={TaskRole.CODING: free_cloud},
        fallback_chains={TaskRole.CODING: [local_mod, paid_mod]},
        routing_policy="local_only",
        allow_fallback=True,
        health_monitor=hm,
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )
    assert [s.model for s in router.candidates_for(TaskRole.CODING)] == ["qwen-local"]

    router.routing_policy = "manual"
    assert [s.model for s in router.candidates_for(TaskRole.CODING)] == ["free-model"]

    router.routing_policy = "free_first"
    router.zero_cost_mode = True
    assert [s.model for s in router.candidates_for(TaskRole.CODING)] == ["free-model", "qwen-local"]

    ok, msg = await verify_tool_calling(router, TaskRole.CODING)
    assert ok is True
    assert "ping_tool" in msg
    assert hm.get("openai_compat:free-model").successes == 1


@pytest.mark.asyncio
async def test_phase2_benchmark_scores_and_blocks_paid_without_approval() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        if "add(a: int, b: int)" in prompt:
            txt = "def add(a: int, b: int) -> int:\n    return a + b"
            tcs = []
        elif "is_even" in prompt:
            txt = "def is_even(n): return n % 2 == 0"
            tcs = []
        elif "ONLY valid JSON" in prompt:
            txt = '{"status": "ok", "count": 3}'
            tcs = []
        elif "Call read_file" in prompt:
            txt = ""
            tcs = [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "README.md"}'}}]
        else:
            txt = "1. Check syntax\n2. Run pytest\nDONE"
            tcs = []
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": txt, "tool_calls": tcs}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        )

    free_spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="free-coder", base_url="https://mock.local/v1")
    router = ModelRouter(routes={TaskRole.CODING: free_spec}, transport=httpx.MockTransport(handler))
    res = await run_coding_benchmark(router, role=TaskRole.CODING)
    assert res.overall_score == 1.0
    assert res.profile.coding_accuracy == 1.0
    assert res.profile.tool_call_success_rate == 1.0
    assert res.profile.samples_run == 5

    # Paid benchmark blocked unless allow_paid=True
    paid_spec = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="paid-coder",
        base_url="https://mock.local/v1",
        api_key_env="OPENAI_API_KEY",
        input_cost_per_1m=2.0,
        output_cost_per_1m=8.0,
    )
    paid_router = ModelRouter(routes={TaskRole.CODING: paid_spec}, transport=httpx.MockTransport(handler))
    with pytest.raises(PermissionError):
        await run_coding_benchmark(paid_router, role=TaskRole.CODING)

    # Unmeasured profile reports "unknown" instead of fake numbers
    unmeasured = ModelCapabilityProfile(
        provider_id="ovhcloud",
        model_id="test-model",
        access_status="free_ready",
        context_window=128000,
    )
    assert unmeasured.summary_dict()["coding_accuracy"] == "unknown"
