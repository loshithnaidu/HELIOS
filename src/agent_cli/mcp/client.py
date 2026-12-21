"""Minimal MCP (Model Context Protocol) client supporting stdio and HTTP/SSE."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class MCPTool:
    """Tool definition discovered from an MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]
    server_name: str = ""

    def to_openai_tool(self, prefix: str = "") -> dict[str, Any]:
        full_name = f"{prefix}{self.name}" if prefix else self.name
        return {
            "type": "function",
            "function": {
                "name": full_name,
                "description": self.description,
                "parameters": self.input_schema or {"type": "object", "properties": {}},
            },
        }


class MCPError(RuntimeError):
    """Raised when an MCP server returns a JSON-RPC error or malformed response."""


def _extract_result_text(result: dict[str, Any]) -> str:
    content = result.get("content")
    if isinstance(content, list):
        parts = [
            item.get("text", json.dumps(item))
            for item in content
            if isinstance(item, dict)
        ]
        return "\n".join(parts)
    return json.dumps(result)


class StdioMCPClient:
    """JSON-RPC 2.0 MCP client over subprocess stdio."""

    def __init__(
        self,
        command: list[str],
        *,
        server_name: str = "stdio",
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = command
        self.server_name = server_name
        self.cwd = str(cwd) if cwd else None
        self.env = env
        self._proc: asyncio.subprocess.Process | None = None
        self._req_id = 0

    async def connect(self) -> dict[str, Any]:
        merged_env = os.environ.copy()
        if self.env:
            merged_env.update(self.env)
        self._proc = await asyncio.create_subprocess_exec(
            *self.command,
            cwd=self.cwd,
            env=merged_env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        init_res = await self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "helios-cli", "version": "0.1.0"},
            },
        )
        await self._notify("notifications/initialized", {})
        return init_res

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MCPError("MCP stdio process is not connected.")
        payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        self._proc.stdin.write(payload.encode("utf-8"))
        await self._proc.stdin.drain()

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise MCPError("MCP stdio process is not connected.")
        self._req_id += 1
        req_id = self._req_id
        payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n"
        self._proc.stdin.write(payload.encode("utf-8"))
        await self._proc.stdin.drain()

        while True:
            line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=30.0)
            if not line:
                raise MCPError("MCP server closed stdout unexpectedly.")
            raw = line.decode("utf-8", errors="replace").strip()
            if not raw:
                continue
            msg = json.loads(raw)
            if msg.get("id") != req_id:
                continue
            if "error" in msg:
                raise MCPError(str(msg["error"]))
            return msg.get("result") or {}

    async def list_tools(self) -> list[MCPTool]:
        res = await self._request("tools/list", {})
        return [
            MCPTool(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema") or {"type": "object"},
                server_name=self.server_name,
            )
            for t in res.get("tools", [])
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        res = await self._request("tools/call", {"name": name, "arguments": arguments})
        return _extract_result_text(res)

    async def close(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            self._proc.kill()
            await self._proc.wait()
        self._proc = None


class HttpMCPClient:
    """JSON-RPC 2.0 MCP client over HTTP POST (supporting JSON and SSE responses)."""

    def __init__(
        self,
        url: str,
        *,
        server_name: str = "http",
        headers: dict[str, str] | None = None,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.url = url
        self.server_name = server_name
        self.headers = headers or {}
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self._req_id = 0

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._req_id += 1
        req_id = self._req_id
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            transport=self._transport,
        ) as client:
            resp = await client.post(self.url, headers=headers, json=payload)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "")
            if "text/event-stream" in ctype:
                for line in resp.text.splitlines():
                    if line.startswith("data:"):
                        data = json.loads(line[5:].strip())
                        if data.get("id") == req_id:
                            if "error" in data:
                                raise MCPError(str(data["error"]))
                            return data.get("result") or {}
                raise MCPError("No matching JSON-RPC response in SSE stream.")
            data = resp.json()
            if "error" in data:
                raise MCPError(str(data["error"]))
            return data.get("result") or {}

    async def connect(self) -> dict[str, Any]:
        return await self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "helios-cli", "version": "0.1.0"},
            },
        )

    async def list_tools(self) -> list[MCPTool]:
        res = await self._request("tools/list", {})
        return [
            MCPTool(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema") or {"type": "object"},
                server_name=self.server_name,
            )
            for t in res.get("tools", [])
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        res = await self._request("tools/call", {"name": name, "arguments": arguments})
        return _extract_result_text(res)
