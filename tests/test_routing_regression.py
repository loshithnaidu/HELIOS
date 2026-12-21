"""Regression tests for critical provider-to-endpoint routing, persistence, and keyless auth isolation."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from agent_cli.core.loop import AgentLoop
from agent_cli.core.providers import DiscoveredModel, ProviderConfigStore, ProviderRegistry
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole, default_router_from_env
from agent_cli.tui.app import HeliosTUIApp
from agent_cli.tui.popups import ModelPickerState
from agent_cli.tui.renderer import render_tui_v2


@pytest.mark.asyncio
async def test_ovhcloud_routes_to_ovh_endpoint_without_openai_key_even_when_openai_key_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selecting ovhcloud must hit kepler.ai.cloud.ovh.net without Authorization header or OpenAI fallback."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-should-never-leak-to-ovh")
    monkeypatch.delenv("OVHCLOUD_API_KEY", raising=False)

    seen_urls: list[str] = []
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_auth.append(request.headers.get("Authorization"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Hello from OVH!"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4},
            },
        )

    init_spec = ModelSpec(
        provider=ProviderKind.OPENAI_COMPAT,
        model="gpt-4o",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
    )
    router = ModelRouter(
        routes={r: init_spec for r in TaskRole},
        fallback_chains={TaskRole.PLANNING: [init_spec]},
        transport=httpx.MockTransport(handler),
    )
    cfg_path = tmp_path / "providers.json"
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(cfg_path),
    )

    reg = ProviderRegistry(cache_path=tmp_path / "p.json")
    reg.register_manual_model(
        DiscoveredModel(id="Meta-Llama-3_3-70B-Instruct", provider_id="ovhcloud", source="manual")
    )
    app.state.model_picker = ModelPickerState.from_registry_and_catalog(reg, [], free_only=True)
    ovh_entry = next(e for e in app.state.model_picker.entries if e.provider_id == "ovhcloud")
    app._apply_model_selection(ovh_entry)

    # All roles must point to ovhcloud and fallback_chains must be cleared
    for role in TaskRole:
        assert app.loop.router.routes[role].base_url == "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
        assert app.loop.router.routes[role].api_key_env is None
    assert app.loop.router.fallback_chains == {}

    # Run two messages and verify both hit OVHcloud with no OpenAI key
    res1 = await app.loop.run("hello", stream_tokens=False)
    res2 = await app.loop.run("second message", stream_tokens=False)
    assert res1.final_response == "Hello from OVH!"
    assert res2.final_response == "Hello from OVH!"
    assert len(seen_urls) == 2
    assert all("oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions" in u for u in seen_urls)
    assert all("api.openai.com" not in u for u in seen_urls)
    assert all(a is None for a in seen_auth)

    # Verify rendered conversation displays actual provider/model used
    buf = StringIO()
    Console(file=buf, width=120).print(render_tui_v2(app.state, width=120, height=30))
    assert "Meta-Llama-3_3-70B-Instruct" in buf.getvalue()

    # Verify persistence across simulated restart via default_router_from_env
    restarted_router = default_router_from_env(str(cfg_path))
    for role in TaskRole:
        assert restarted_router.routes[role].base_url == "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
        assert restarted_router.routes[role].model == "Meta-Llama-3_3-70B-Instruct"
        assert restarted_router.routes[role].api_key_env is None


@pytest.mark.asyncio
async def test_switching_between_two_providers_and_unavailable_error_no_openai_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching from ovhcloud to groq updates endpoints cleanly; errors never silently fall back to OpenAI."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "groq.com" in str(request.url):
            return httpx.Response(404, json={"error": "model not found"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "OVH ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    router = ModelRouter(
        routes={r: ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="gpt-4o", base_url="https://api.openai.com/v1") for r in TaskRole},
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )

    reg = ProviderRegistry(cache_path=tmp_path / "p.json")
    reg.register_manual_model(DiscoveredModel(id="Qwen2.5-Coder-32B-Instruct", provider_id="ovhcloud", source="manual"))
    reg.register_manual_model(DiscoveredModel(id="missing-groq-model", provider_id="groq", source="manual"))
    picker = ModelPickerState.from_registry_and_catalog(reg, [], free_only=False)

    ovh_e = next(e for e in picker.entries if e.provider_id == "ovhcloud")
    groq_e = next(e for e in picker.entries if e.provider_id == "groq")

    app._apply_model_selection(ovh_e)
    res_ovh = await app.loop.run("hi", stream_tokens=False)
    assert res_ovh.final_response == "OVH ok"

    app._apply_model_selection(groq_e)
    res_groq = await app.loop.run("hi groq", stream_tokens=False)
    assert "404" in res_groq.final_response
    assert all("api.openai.com" not in u for u in seen_urls)


def test_non_chat_utility_models_excluded_from_coding_recommendations(tmp_path: Path) -> None:
    """Translation and embedding models must be excluded from all coding picker tabs."""
    reg = ProviderRegistry(cache_path=tmp_path / "p.json")
    reg.register_manual_model(DiscoveredModel(id="olala-v1.0-translate", provider_id="ovhcloud", source="manual"))
    reg.register_manual_model(DiscoveredModel(id="bge-m3-embed", provider_id="ovhcloud", source="manual"))
    reg.register_manual_model(DiscoveredModel(id="Qwen2.5-Coder-32B-Instruct", provider_id="ovhcloud", source="manual"))

    picker = ModelPickerState.from_registry_and_catalog(reg, [], free_only=True)
    assert [e.model_id for e in picker.filtered()] == ["Qwen2.5-Coder-32B-Instruct"]

    picker.toggle_free_only()
    assert [e.model_id for e in picker.filtered()] == ["Qwen2.5-Coder-32B-Instruct"]


def test_ollama_selection_uses_v1_endpoint_and_no_api_key(tmp_path: Path) -> None:
    """Selecting a local Ollama model must normalize base_url to /v1 and require no API key."""
    router = ModelRouter(
        routes={r: ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="gpt-4o", base_url="https://api.openai.com/v1") for r in TaskRole}
    )
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )
    reg = ProviderRegistry(cache_path=tmp_path / "p.json")
    reg.register_manual_model(DiscoveredModel(id="qwen2.5-coder:7b", provider_id="ollama", is_local=True, source="manual"))
    picker = ModelPickerState.from_registry_and_catalog(reg, [], free_only=True)
    ollama_entry = next(e for e in picker.entries if e.provider_id == "ollama")
    app._apply_model_selection(ollama_entry)

    for role in TaskRole:
        spec = app.loop.router.routes[role]
        assert spec.provider == ProviderKind.OLLAMA
        assert spec.base_url == "http://localhost:11434/v1"
        assert spec.api_key_env is None
        assert spec.is_local is True
