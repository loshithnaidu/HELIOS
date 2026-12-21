"""Tests for project rules discovery and MCPRegistry."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from agent_cli.core.rules import load_project_rules
from agent_cli.mcp.client import HttpMCPClient
from agent_cli.mcp.registry import MCPRegistry


def test_load_project_rules_discovers_agents_md(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("Always run pytest before finishing.", encoding="utf-8")
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "rules.md").write_text("Prefer PowerShell on Windows.", encoding="utf-8")

    rules = load_project_rules(tmp_path)
    assert "Always run pytest before finishing." in rules
    assert "Prefer PowerShell on Windows." in rules


def test_record_lesson_appends_deduplicated_rule(tmp_path: Path) -> None:
    from agent_cli.core.rules import record_lesson

    p1 = record_lesson(tmp_path, "Use UTF-8 encoding in all file reads.")
    p2 = record_lesson(tmp_path, "Use UTF-8 encoding in all file reads.")
    assert p1 == p2
    text = p1.read_text(encoding="utf-8")
    assert text.count("Use UTF-8 encoding in all file reads.") == 1


@pytest.mark.asyncio
async def test_mcp_registry_registers_and_calls_http_tools(tmp_path: Path) -> None:
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"demo": {"url": "https://mcp.local/rpc"}}}),
        encoding="utf-8",
    )
    entries = MCPRegistry.from_config_file(tmp_path)
    assert len(entries) == 1
    assert entries[0]["name"] == "demo"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        m, req_id = body["method"], body["id"]
        if m == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05"}})
        if m == "tools/list":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "status", "description": "Get status", "inputSchema": {"type": "object"}}]}},
            )
        if m == "tools/call":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": "healthy"}]}},
            )
        return httpx.Response(404)

    reg = MCPRegistry()
    client = HttpMCPClient("https://mcp.local/rpc", server_name="demo", transport=httpx.MockTransport(handler))
    await reg.register_client("demo", client)

    schemas = reg.tool_schemas()
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "mcp_demo_status"
    assert reg.has_tool("mcp_demo_status")
    assert await reg.call_tool("mcp_demo_status", {}) == "healthy"
