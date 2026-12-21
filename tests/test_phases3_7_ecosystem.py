"""End-to-end and failure-scenario tests for Phases 3–7 (Discovery, Verification, Routing, Usage/Limits, Reliability)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agent_cli.core.discovery import (
    classify_model,
    detect_model_family,
    discover_ollama_local_models,
    is_coding_eligible,
)
from agent_cli.core.loop import AgentLoop
from agent_cli.core.profiles import ProviderHealthMonitor
from agent_cli.core.providers import ProviderConfigStore, ProviderRegistry
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.core.usage_limits import DailyLimits, UsageTracker
from agent_cli.core.verification import VerificationStore, verify_model_live
from agent_cli.storage.sessions import SessionStore


def test_phase3_classification_and_family_detection() -> None:
    assert detect_model_family("qwen2.5-coder:7b") == "Qwen"
    assert detect_model_family("deepseek-r1-distill-llama-70b") == "DeepSeek"
    assert classify_model("qwen2.5-coder:7b") == "coding"
    assert classify_model("olala-v1.0-translate") == "translation"
    assert classify_model("bge-m3-embed") == "embedding"
    assert classify_model("whisper-large-v3") == "speech"
    assert is_coding_eligible("qwen2.5-coder:7b") is True
    assert is_coding_eligible("olala-v1.0-translate") is False
    assert is_coding_eligible("bge-m3-embed") is False


@pytest.mark.asyncio
async def test_phase3_ollama_ram_check_cpu_friendly(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "qwen2.5-coder:7b", "size": 4_500_000_000},
                    {"name": "llama3.1:70b", "size": 42_000_000_000},
                ]
            },
        )

    reg = ProviderRegistry(cache_path=tmp_path / "p.json", transport=httpx.MockTransport(handler))
    ok, recs = await discover_ollama_local_models(reg, system_ram_gb=16.0)
    assert ok is True
    by_id = {r.model_id: r for r in recs}
    assert by_id["qwen2.5-coder:7b"].cpu_recommended is True
    assert by_id["llama3.1:70b"].cpu_recommended is False


@pytest.mark.asyncio
async def test_phase4_verification_statuses_and_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    store = VerificationStore(tmp_path / "verify.json")
    reg = ProviderRegistry(cache_path=tmp_path / "p.json")

    # Missing key -> auth_required
    rec_auth = await verify_model_live(reg, "groq", "llama-3.3-70b-versatile", store=store)
    assert rec_auth.status == "auth_required"

    # Paid provider -> blocked at ₹0 unless allow_paid=True
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    rec_paid = await verify_model_live(reg, "openai", "gpt-4o", store=store, allow_paid=False)
    assert rec_paid.status == "unsupported"

    # Rate limited (429 + Retry-After) -> rate_limited
    rl_transport = httpx.MockTransport(
        lambda r: httpx.Response(429, headers={"retry-after": "15"}, json={"error": "rate limit"})
    )
    rec_rl = await verify_model_live(
        reg, "ovhcloud", "Meta-Llama-3_3-70B-Instruct", store=store, transport=rl_transport
    )
    assert rec_rl.status == "rate_limited"
    assert rec_rl.retry_after_seconds == 15.0

    # 404 -> invalid_model
    not_found = httpx.MockTransport(lambda r: httpx.Response(404, json={"error": "not found"}))
    rec_404 = await verify_model_live(reg, "ovhcloud", "bad-model", store=store, transport=not_found)
    assert rec_404.status == "invalid_model"

    # Successful verification + tool calling -> tool_calling_verified & persisted
    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][-1]["content"]
        if body.get("tools") and body["tools"][0]["function"]["name"] == "ping_tool":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "1", "type": "function", "function": {"name": "ping_tool", "arguments": '{"ok": true}'}}
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                },
            )
        if "add(a: int, b: int)" in prompt:
            txt = "def add(a: int, b: int) -> int:\n    return a + b"
        elif "is_even" in prompt:
            txt = "def is_even(n): return n % 2 == 0"
        elif "ONLY valid JSON" in prompt:
            txt = '{"status": "ok", "count": 3}'
        elif "Call read_file" in prompt:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "README.md"}'}}
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                },
            )
        elif "1. and 2." in prompt:
            txt = "1. Inspect\n2. Test\nDONE"
        else:
            txt = "OK HELIOS"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": txt}}], "usage": {"prompt_tokens": 5, "completion_tokens": 5}},
        )

    rec_ok = await verify_model_live(
        reg,
        "ovhcloud",
        "Qwen2.5-Coder-32B-Instruct",
        store=store,
        transport=httpx.MockTransport(ok_handler),
    )
    assert rec_ok.status == "tool_calling_verified"
    assert rec_ok.coding_score == 1.0
    assert store.get("ovhcloud", "Qwen2.5-Coder-32B-Instruct") is not None


@pytest.mark.asyncio
async def test_phase5_cooldown_and_safe_fallback_notice(tmp_path: Path) -> None:
    hm = ProviderHealthMonitor()
    hm.record_failure("openai_compat:m1", "429", is_rate_limit=True, retry_after_seconds=60.0)
    assert hm.is_cooling_down("openai_compat:m1") is True

    m1 = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="m1", base_url="https://mock.local/v1")
    m2 = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="m2", base_url="https://mock.local/v1")
    router = ModelRouter(
        routes={TaskRole.CODING: m1},
        fallback_chains={TaskRole.CODING: [m2]},
        allow_fallback=True,
        health_monitor=hm,
    )
    # m1 is skipped while cooling down; m2 is selected
    assert [s.model for s in router.candidates_for(TaskRole.CODING)] == ["m2"]


def test_phase6_usage_tracker_and_daily_limits(tmp_path: Path) -> None:
    tracker = UsageTracker(
        stats_path=tmp_path / "usage.json",
        limits_path=tmp_path / "limits.json",
    )
    tracker.save_limits(DailyLimits(daily_request_limit=2, per_provider_limit=2, per_model_limit=2))
    tracker.record_request(provider_id="ovhcloud", model_id="m1", success=True, tokens=100, latency_ms=250.0)
    ok, _ = tracker.check_allowed("ovhcloud", "m1")
    assert ok is True
    tracker.record_request(provider_id="ovhcloud", model_id="m1", success=True, tokens=150, latency_ms=350.0)
    ok2, reason = tracker.check_allowed("ovhcloud", "m1")
    assert ok2 is False
    assert "limit reached" in reason.lower()
    dash = tracker.format_dashboard()
    assert dash["avg_latency_ms"] == 300.0


@pytest.mark.asyncio
async def test_phase7_e2e_tool_execution_session_resume_and_corrupt_config(tmp_path: Path) -> None:
    # Corrupted provider config recovers cleanly
    cfg_file = tmp_path / "corrupt_providers.json"
    cfg_file.write_text("{not valid json", encoding="utf-8")
    loaded = ProviderConfigStore(cfg_file).load()
    assert loaded["active_provider"] == "openai"

    (tmp_path / "hello.py").write_text("x = 42\n", encoding="utf-8")
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "hello.py"}'}}
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "hello.py defines x = 42."}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 8},
            },
        )

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="free-coder", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(handler))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    res = await loop.run("Inspect hello.py", stream_tokens=False)
    assert res.status == "done"
    assert "42" in res.final_response

    sstore = SessionStore(tmp_path)
    sstore.save(loop.memory, loop.budget, session_id="sess_e2e")
    mem2, bud2 = sstore.load("sess_e2e")
    assert mem2.state.goal == "Inspect hello.py"
    assert bud2.total_tokens == loop.budget.total_tokens
