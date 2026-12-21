"""Tests for warm WorkspaceDaemon and JSONL TelemetryLogger/replay."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_cli.daemon.server import WorkspaceDaemon, query_daemon
from agent_cli.storage.telemetry import TelemetryLogger, summarize_trace


@pytest.mark.asyncio
async def test_workspace_daemon_serves_symbol_and_repo_map(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text("def compute(x: int) -> int:\n    return x * 2\n", encoding="utf-8")

    daemon = WorkspaceDaemon(tmp_path)
    port = await daemon.start()
    try:
        health = await query_daemon("127.0.0.1", port, "health")
        assert health["result"]["status"] == "ok"

        syms = await query_daemon("127.0.0.1", port, "get_symbol", {"name": "compute"})
        assert len(syms["result"]) == 1
        assert syms["result"][0]["name"] == "compute"

        rmap = await query_daemon("127.0.0.1", port, "repo_map")
        assert "compute" in rmap["result"]["repo_map"]
    finally:
        await daemon.stop()


def test_telemetry_logger_and_summarize_trace(tmp_path: Path) -> None:
    logger = TelemetryLogger(tmp_path, session_id="eval_1")
    logger.log("turn_started", 1, {"role": "planning"})
    logger.log("tool_call", 1, {"name": "read_file"})
    logger.log("tool_result", 1, {"name": "read_file", "is_error": False})
    logger.log("checkpoint_created", 1, {"id": "cp_1"})
    logger.log("done", 1, {"content": "Finished"})

    summary = summarize_trace(logger.trace_path)
    assert summary.session_id == "eval_1"
    assert summary.turns == 1
    assert summary.tool_calls == 1
    assert summary.tool_errors == 0
    assert summary.checkpoints == 1
    assert summary.final_status == "done"
