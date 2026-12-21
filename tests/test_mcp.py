"""Tests for stdio and HTTP/SSE MCP clients."""

from __future__ import annotations

import json
import sys

import httpx
import pytest

from agent_cli.mcp.client import HttpMCPClient, StdioMCPClient


@pytest.mark.asyncio
async def test_http_mcp_client_json_and_sse() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body["method"]
        req_id = body["id"]
        if method == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05"}})
        if method == "tools/list":
            sse = f"event: message\ndata: {json.dumps({'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': [{'name': 'ping', 'description': 'Ping tool', 'inputSchema': {'type': 'object'}}]}})}\n\n"
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        if method == "tools/call":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "pong"}]}},
            )
        return httpx.Response(404)

    client = HttpMCPClient("https://mcp.local/rpc", transport=httpx.MockTransport(handler))
    init = await client.connect()
    assert init["protocolVersion"] == "2024-11-05"

    tools = await client.list_tools()
    assert len(tools) == 1
    assert tools[0].name == "ping"

    out = await client.call_tool("ping", {})
    assert out == "pong"


@pytest.mark.asyncio
async def test_stdio_mcp_client_roundtrip() -> None:
    server_script = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg: continue\n"
        "    m = msg['method']\n"
        "    if m == 'initialize': res = {'protocolVersion': '2024-11-05'}\n"
        "    elif m == 'tools/list': res = {'tools': [{'name': 'echo', 'description': 'Echo', 'inputSchema': {'type': 'object'}}]}\n"
        "    elif m == 'tools/call': res = {'content': [{'type': 'text', 'text': msg['params']['arguments']['msg']}]}\n"
        "    else: res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    client = StdioMCPClient([sys.executable, "-u", "-c", server_script])
    try:
        await client.connect()
        tools = await client.list_tools()
        assert [t.name for t in tools] == ["echo"]
        res = await client.call_tool("echo", {"msg": "hello-mcp"})
        assert res == "hello-mcp"
    finally:
        await client.close()
