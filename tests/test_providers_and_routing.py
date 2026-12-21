"""Tests for universal ProviderRegistry, dynamic discovery, retries, fallbacks, and zero-cost mode."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agent_cli.core.providers import DiscoveredModel, ProviderRegistry
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole


def test_registry_contains_all_target_providers(tmp_path: Path) -> None:
    reg = ProviderRegistry(cache_path=tmp_path / "cache.json")
    ids = {p.id for p in reg.list_providers()}
    expected = {
        "gemini",
        "openai",
        "anthropic",
        "deepseek",
        "mistral",
        "xai",
        "nvidia",
        "groq",
        "cohere",
        "openrouter",
        "together",
        "fireworks",
        "cerebras",
        "sambanova",
        "huggingface",
        "nebius",
        "github_models",
        "bedrock",
        "vertex",
        "cloudflare",
        "vercel_gateway",
        "ollama",
        "lmstudio",
        "llamacpp",
        "vllm",
        "localai",
        "custom",
    }
    assert expected.issubset(ids)


@pytest.mark.asyncio
async def test_dynamic_discovery_cache_and_manual_override(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/tags"):
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:14b"}]})
        return httpx.Response(200, json={"data": [{"id": "gpt-4o", "context_length": 128000}]})

    reg = ProviderRegistry(
        cache_path=tmp_path / "models_cache.json",
        transport=httpx.MockTransport(handler),
    )
    reg.register_manual_model(
        DiscoveredModel(id="custom-local", provider_id="ollama", is_local=True, source="manual")
    )
    models = await reg.discover_models("ollama")
    ids = [m.id for m in models]
    assert "custom-local" in ids
    assert "qwen2.5-coder:14b" in ids

    cached = reg.get_cached_models("ollama")
    assert any(m.id == "qwen2.5-coder:14b" for m in cached)


@pytest.mark.asyncio
async def test_router_retries_rate_limit_and_uses_fallback_chain() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body["model"])
        if body["model"] == "primary-model":
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(
            200,
            json={
                "model": "fallback-model",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    primary = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="primary-model", base_url="https://mock.local/v1")
    fallback = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="fallback-model", base_url="https://mock.local/v1")

    router = ModelRouter(
        routes={TaskRole.CODING: primary},
        fallback_chains={TaskRole.CODING: [fallback]},
        max_retries=1,
        base_backoff_seconds=0.01,
        transport=httpx.MockTransport(handler),
    )
    resp = await router.complete(role=TaskRole.CODING, messages=[{"role": "user", "content": "hi"}])
    assert resp.content == "ok"
    assert calls == ["primary-model", "primary-model", "fallback-model"]


@pytest.mark.asyncio
async def test_zero_cost_mode_and_billable_consent() -> None:
    paid = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="gpt-4o",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        input_cost_per_1m=2.5,
        is_local=False,
    )
    router_zero = ModelRouter(routes={TaskRole.CODING: paid}, zero_cost_mode=True)
    with pytest.raises(PermissionError, match="No eligible models"):
        await router_zero.complete(role=TaskRole.CODING, messages=[{"role": "user", "content": "hi"}])

    router_consent = ModelRouter(
        routes={TaskRole.CODING: paid},
        require_billable_consent=True,
        billable_consent_cb=lambda spec: False,
    )
    with pytest.raises(PermissionError, match="declined"):
        await router_consent.complete(role=TaskRole.CODING, messages=[{"role": "user", "content": "hi"}])
