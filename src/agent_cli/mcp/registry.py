"""MCP server config loader (.agent/mcp.json) and tool registry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_cli.mcp.client import HttpMCPClient, MCPTool, StdioMCPClient


@dataclass
class _RegisteredTool:
    server_name: str
    tool: MCPTool
    client: StdioMCPClient | HttpMCPClient


class MCPRegistry:
    """Manages connected MCP servers and routes ``mcp.<server>.<tool>`` calls."""

    def __init__(self) -> None:
        self._clients: dict[str, StdioMCPClient | HttpMCPClient] = {}
        self._tools: dict[str, _RegisteredTool] = {}

    @classmethod
    def from_config_file(cls, workspace_root: str | Path) -> list[dict[str, Any]]:
        """Read ``.agent/mcp.json`` if present and return server config entries."""
        cfg_path = Path(workspace_root).resolve() / ".agent" / "mcp.json"
        if not cfg_path.is_file():
            return []
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        servers = data.get("mcpServers") or {}
        entries: list[dict[str, Any]] = []
        for name, spec in servers.items():
            if spec.get("disabled"):
                continue
            entries.append({"name": name, **spec})
        return entries

    async def connect_from_workspace(self, workspace_root: str | Path) -> int:
        """Connect to all enabled MCP servers in ``.agent/mcp.json``."""
        entries = self.from_config_file(workspace_root)
        connected = 0
        for entry in entries:
            name = entry["name"]
            if "command" in entry:
                argv = [entry["command"], *(entry.get("args") or [])]
                client: StdioMCPClient | HttpMCPClient = StdioMCPClient(
                    argv,
                    server_name=name,
                    cwd=workspace_root,
                    env=entry.get("env"),
                )
            elif "url" in entry:
                client = HttpMCPClient(
                    entry["url"],
                    server_name=name,
                    headers=entry.get("headers"),
                )
            else:
                continue
            await self.register_client(name, client)
            connected += 1
        return connected

    async def register_client(
        self,
        server_name: str,
        client: StdioMCPClient | HttpMCPClient,
    ) -> list[MCPTool]:
        """Connect a client, discover its tools, and register them under ``mcp_<server>_<tool>``."""
        await client.connect()
        self._clients[server_name] = client
        tools = await client.list_tools()
        for tool in tools:
            exposed_name = f"mcp_{server_name}_{tool.name}"
            self._tools[exposed_name] = _RegisteredTool(
                server_name=server_name,
                tool=tool,
                client=client,
            )
        return tools

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible tool schemas for all registered MCP tools."""
        schemas: list[dict[str, Any]] = []
        for exposed_name, reg in self._tools.items():
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": exposed_name,
                        "description": f"[MCP:{reg.server_name}] {reg.tool.description}",
                        "parameters": reg.tool.input_schema or {"type": "object", "properties": {}},
                    },
                }
            )
        return schemas

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    async def call_tool(self, exposed_name: str, arguments: dict[str, Any]) -> str:
        reg = self._tools.get(exposed_name)
        if reg is None:
            raise KeyError(f"Unknown MCP tool: {exposed_name}")
        return await reg.client.call_tool(reg.tool.name, arguments)

    async def close_all(self) -> None:
        for client in self._clients.values():
            if isinstance(client, StdioMCPClient):
                await client.close()
        self._clients.clear()
        self._tools.clear()
