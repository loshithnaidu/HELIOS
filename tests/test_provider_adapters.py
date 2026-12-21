"""Adapter-level mock tests for Anthropic SSE, Gemini SSE, Vertex, Bedrock, Cloudflare, and ProviderConfigStore."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agent_cli.core.providers import ProviderConfigStore, ProviderRegistry
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole


@pytest.mark.asyncio
async def test_anthropic_sse_streaming_and_tool_use() -> None:
    sse_body = "\n".join(
        [
            'data: {"type":"message_start","message":{"usage":{"input_tokens":12}}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello "}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Helios"}}',
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu_1","name":"read_file"}}',
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"path\\":\\"a.py\\"}"}}',
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}',
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})

    spec = ModelSpec(
        provider=ProviderKind.ANTHROPIC,
        model="claude-sonnet-4-20250514",
        base_url="https://api.anthropic.com",
    )
    router = ModelRouter(routes={TaskRole.CODING: spec}, transport=httpx.MockTransport(handler))
    tokens: list[str] = []
    resp = await router.complete(
        role=TaskRole.CODING,
        messages=[{"role": "user", "content": "hi"}],
        on_token=tokens.append,
    )
    assert "".join(tokens) == "Hello Helios"
    assert resp.content == "Hello Helios"
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "a.py"}
    assert resp.usage.input_tokens == 12
    assert resp.usage.output_tokens == 9


@pytest.mark.asyncio
async def test_gemini_sse_streaming_and_function_call() -> None:
    sse_body = "\n".join(
        [
            'data: {"candidates":[{"content":{"parts":[{"text":"Scanning "}]}}]}',
            'data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"get_symbol","args":{"name":"main"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":15,"candidatesTokenCount":8}}',
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})

    spec = ModelSpec(
        provider=ProviderKind.GEMINI,
        model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta",
    )
    router = ModelRouter(routes={TaskRole.CODING: spec}, transport=httpx.MockTransport(handler))
    tokens: list[str] = []
    resp = await router.complete(
        role=TaskRole.CODING,
        messages=[{"role": "user", "content": "hi"}],
        on_token=tokens.append,
    )
    assert tokens == ["Scanning "]
    assert resp.tool_calls[0].name == "get_symbol"
    assert resp.tool_calls[0].arguments == {"name": "main"}


@pytest.mark.asyncio
async def test_vertex_and_bedrock_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_VERTEX_API_KEY", "vtok")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "btok")

    def handler(request: httpx.Request) -> httpx.Response:
        if "aiplatform.googleapis.com" in str(request.url):
            assert request.headers["Authorization"] == "Bearer vtok"
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "vertex-ok"}]}}], "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}},
            )
        assert request.headers["Authorization"] == "Bearer btok"
        return httpx.Response(
            200,
            json={"output": {"message": {"content": [{"text": "bedrock-ok"}]}}, "usage": {"inputTokens": 4, "outputTokens": 3}},
        )

    v_spec = ModelSpec(provider=ProviderKind.VERTEX, model="gemini-2.5-pro", base_url="https://us-central1-aiplatform.googleapis.com/v1", api_key_env="GOOGLE_VERTEX_API_KEY")
    b_spec = ModelSpec(provider=ProviderKind.BEDROCK, model="anthropic.claude-3-5-sonnet", base_url="https://bedrock-runtime.us-east-1.amazonaws.com", api_key_env="AWS_BEARER_TOKEN_BEDROCK")

    router = ModelRouter(
        routes={TaskRole.ARCHITECTURE: v_spec, TaskRole.CODING: b_spec},
        transport=httpx.MockTransport(handler),
    )
    assert (await router.complete(role=TaskRole.ARCHITECTURE, messages=[{"role": "user", "content": "hi"}])).content == "vertex-ok"
    assert (await router.complete(role=TaskRole.CODING, messages=[{"role": "user", "content": "hi"}])).content == "bedrock-ok"


def test_cloudflare_account_id_and_provider_config_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = ProviderRegistry()
    with pytest.raises(ValueError, match="CLOUDFLARE_ACCOUNT_ID"):
        reg.resolve_base_url("cloudflare")

    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct_999")
    assert "acct_999" in reg.resolve_base_url("cloudflare")

    store = ProviderConfigStore(tmp_path / "providers.json")
    store.set_provider("deepseek")
    store.set_role_model("coding", "deepseek", "deepseek-chat")
    loaded = store.load()
    assert loaded["active_provider"] == "deepseek"
    assert loaded["roles"]["coding"]["model"] == "deepseek-chat"
