"""Mocked tests for ModelsDevCatalog fetching, caching, filtering, pricing, and schema resilience."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest

from agent_cli.core.models_dev import ModelsDevCatalog, ModelsDevError
from agent_cli.core.providers import DiscoveredModel, ProviderRegistry

_SAMPLE_CATALOG = {
    "google": {
        "name": "Google",
        "models": {
            "gemini-2.5-flash": {
                "id": "gemini-2.5-flash",
                "name": "Gemini 2.5 Flash",
                "tool_call": True,
                "reasoning": True,
                "modalities": {"input": ["text", "image"]},
                "limit": {"context": 1000000, "output": 65536},
                "cost": {"input": 0.15, "output": 0.60},
            },
            "gemini-unknown-price": {
                "id": "gemini-unknown-price",
                "name": "Gemini Unknown Price",
                "tool_call": True,
                "reasoning": False,
                "limit": {"context": 128000},
                # Missing cost -> MUST NOT be classified as free
            },
        },
    },
    "openrouter": {
        "name": "OpenRouter",
        "models": {
            "meta-llama/llama-3.3-70b:free": {
                "id": "meta-llama/llama-3.3-70b:free",
                "name": "Llama 3.3 70B Free",
                "tool_call": True,
                "reasoning": False,
                "limit": {"context": 131072},
                "cost": {"input": 0.0, "output": 0.0},
            }
        },
    },
    "ollama": {
        "name": "Ollama",
        "models": {
            "qwen2.5-coder:14b": {
                "id": "qwen2.5-coder:14b",
                "name": "Qwen 2.5 Coder 14B",
                "tool_call": True,
                "reasoning": False,
                "limit": {"context": 32768},
                "cost": {"input": 0.0, "output": 0.0},
            }
        },
    },
    "unmapped-vendor": {
        "name": "Unmapped Vendor",
        "models": {
            "vendor-x-1": {
                "id": "vendor-x-1",
                "name": "Vendor X 1",
                "tool_call": False,
                "reasoning": True,
                "cost": {"input": 1.0, "output": 2.0},
            }
        },
    },
    "corrupt-provider-entry": "not-a-dict",
}


@pytest.mark.asyncio
async def test_fetch_cache_ttl_and_offline_mode(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if str(request.url).endswith("api.json"):
            return httpx.Response(503)  # force fallback to models.json
        return httpx.Response(200, json=_SAMPLE_CATALOG)

    cat = ModelsDevCatalog(
        workspace_root=tmp_path,
        ttl_seconds=3600,
        transport=httpx.MockTransport(handler),
    )
    providers, models = await cat.load_catalog()
    assert calls == 2  # api.json failed -> models.json succeeded
    assert len(providers) == 4
    assert len(models) == 5
    assert cat.cache_path.is_file()

    # Second load within TTL uses cache (no HTTP calls)
    _, models2 = await cat.load_catalog()
    assert calls == 2
    assert len(models2) == 5

    # Offline load uses cache cleanly
    _, models_off = await cat.load_catalog(offline=True)
    assert len(models_off) == 5


@pytest.mark.asyncio
async def test_missing_pricing_never_free_and_filters(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_SAMPLE_CATALOG)

    cat = ModelsDevCatalog(workspace_root=tmp_path, transport=httpx.MockTransport(handler))
    _, models = await cat.load_catalog()

    unknown_price = next(m for m in models if m.id == "gemini-unknown-price")
    assert unknown_price.pricing_known is False
    assert unknown_price.is_free is False
    assert unknown_price.pricing_label() == "UNKNOWN"
    assert unknown_price.free_tier_eligible == "unknown"

    free_models = cat.filter_models(models, free_only=True)
    free_ids = {m.id for m in free_models}
    assert "meta-llama/llama-3.3-70b:free" in free_ids
    assert "qwen2.5-coder:14b" in free_ids
    assert "gemini-unknown-price" not in free_ids
    assert "gemini-2.5-flash" not in free_ids

    local_models = cat.filter_models(models, local_only=True)
    assert [m.id for m in local_models] == ["qwen2.5-coder:14b"]

    reasoning_supported = cat.filter_models(models, reasoning=True, supported_only=True)
    assert [m.id for m in reasoning_supported] == ["gemini-2.5-flash"]

    unmapped = next(m for m in models if m.catalog_provider_id == "unmapped-vendor")
    assert unmapped.adapter_supported is False
    assert unmapped.helios_provider_id is None


@pytest.mark.asyncio
async def test_malformed_network_falls_back_to_stale_cache_or_raises(tmp_path: Path) -> None:
    # No cache + malformed JSON -> raises ModelsDevError
    cat_bad = ModelsDevCatalog(
        workspace_root=tmp_path,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, text="not-json")),
    )
    with pytest.raises(ModelsDevError):
        await cat_bad.load_catalog()

    # Write stale cache manually, then fail network -> returns stale cache gracefully
    cat_bad.cache_path.parent.mkdir(parents=True, exist_ok=True)
    cat_bad.cache_path.write_text(
        json.dumps({"fetched_at": time.time() - 999_999, "source_url": "x", "payload": _SAMPLE_CATALOG}),
        encoding="utf-8",
    )
    _, models = await cat_bad.load_catalog()
    assert len(models) == 5


@pytest.mark.asyncio
async def test_manual_model_overrides_preserved(tmp_path: Path) -> None:
    reg = ProviderRegistry(cache_path=tmp_path / "p.json")
    reg.register_manual_model(
        DiscoveredModel(id="my-custom-ollama", provider_id="ollama", is_local=True, source="manual")
    )
    cat = ModelsDevCatalog(
        workspace_root=tmp_path,
        registry=reg,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_SAMPLE_CATALOG)),
    )
    _, models = await cat.load_catalog()
    ollama_models = cat.filter_models(models, provider_id="ollama")
    merged = cat.merge_with_manual_overrides(ollama_models, "ollama")
    assert merged[0].id == "my-custom-ollama"
    assert any(m.id == "qwen2.5-coder:14b" for m in merged)
