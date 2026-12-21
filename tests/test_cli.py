"""Smoke tests for the Typer CLI entry point."""

from __future__ import annotations

import re

from typer.testing import CliRunner

from agent_cli.main import app

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _plain_output(result: object) -> str:
    """Return captured CLI output across Click/Typer streams with ANSI escapes stripped."""
    stdout = getattr(result, "stdout", "") or ""
    output = getattr(result, "output", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    combined = stdout if stdout.strip() else (output if output.strip() else stderr)
    return _ANSI_RE.sub("", combined)


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    plain = _plain_output(result)
    assert "HELIOS" in plain
    assert "run" in plain
    assert "chat" in plain
    assert "diff" in plain
    assert "rewind" in plain
    assert "index" in plain
    assert "sessions" in plain
    assert "cmd" in plain
    assert "doctor" in plain
    assert "worktree" in plain
    assert "replay" in plain
    assert "providers" in plain
    assert "models" in plain
    assert "agents" in plain
    assert "skills" in plain
    assert "plugins" in plain
    assert "memory" in plain
    assert "mascot" in plain
    assert "budget" in plain
    assert "catalog" in plain


def test_cli_doctor() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Python:" in _plain_output(result)


def test_cli_run_help() -> None:
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    plain = _plain_output(result)
    assert "--json" in plain
    assert "--auto-approve" in plain


def test_cli_run_help_ansi_safe() -> None:
    result = runner.invoke(app, ["run", "--help"], color=True)
    assert result.exit_code == 0
    plain = _plain_output(result)
    assert "--json" in plain
    assert "--auto-approve" in plain
