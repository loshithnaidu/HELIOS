"""Warm local workspace daemon keeping the SQLite+tree-sitter index hot over localhost JSON-RPC."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent_cli.tools.symbols import SymbolIndex


class WorkspaceDaemon:
    """Lightweight asyncio TCP-localhost JSON-RPC daemon for warm symbol/repo-map queries."""

    def __init__(self, workspace_root: str | Path, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.host = host
        self.port = port
        self.symbol_index = SymbolIndex(self.workspace_root)
        self._server: asyncio.AbstractServer | None = None

    async def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}
        try:
            if method == "health":
                return {"id": req_id, "result": {"status": "ok", "workspace": str(self.workspace_root)}}
            if method == "index":
                stats = self.symbol_index.index_workspace()
                return {"id": req_id, "result": stats}
            if method == "get_symbol":
                syms = self.symbol_index.get_symbol(params["name"], limit=int(params.get("limit", 20)))
                return {"id": req_id, "result": [asdict(s) for s in syms]}
            if method == "find_references":
                refs = self.symbol_index.find_references(params["symbol"], limit=int(params.get("limit", 50)))
                return {"id": req_id, "result": [asdict(r) for r in refs]}
            if method == "repo_map":
                rmap = self.symbol_index.repo_map(max_chars=int(params.get("max_chars", 2400)))
                return {"id": req_id, "result": {"repo_map": rmap}}
            return {"id": req_id, "error": f"Unknown method: {method}"}
        except Exception as exc:
            return {"id": req_id, "error": str(exc)}

    async def _client_handler(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                req = json.loads(line.decode("utf-8"))
                resp = await self.handle_request(req)
                writer.write((json.dumps(resp) + "\n").encode("utf-8"))
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def start(self) -> int:
        """Start the daemon and return the bound port."""
        self.symbol_index.index_workspace()
        self._server = await asyncio.start_server(self._client_handler, self.host, self.port)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None


async def query_daemon(host: str, port: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Send a single JSON-RPC request to a running ``WorkspaceDaemon``."""
    reader, writer = await asyncio.open_connection(host, port)
    try:
        payload = json.dumps({"id": 1, "method": method, "params": params or {}}) + "\n"
        writer.write(payload.encode("utf-8"))
        await writer.drain()
        line = await reader.readline()
        return json.loads(line.decode("utf-8"))
    finally:
        writer.close()
        await writer.wait_closed()
