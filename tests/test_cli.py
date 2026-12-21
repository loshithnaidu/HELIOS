"""Smoke tests for the Typer CLI entry point."""

from __future__ import annotations

from typer.testing import CliRunner

from agent_cli.main import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "HELIOS" in result.stdout
    assert "run" in result.stdout
    assert "chat" in result.stdout
    assert "diff" in result.stdout
    assert "rewind" in result.stdout
    assert "index" in result.stdout
    assert "sessions" in result.stdout
    assert "cmd" in result.stdout
    assert "doctor" in result.stdout
    assert "worktree" in result.stdout
    assert "replay" in result.stdout
    assert "providers" in result.stdout
    assert "models" in result.stdout
    assert "agents" in result.stdout
    assert "skills" in result.stdout
    assert "plugins" in result.stdout
    assert "memory" in result.stdout
    assert "mascot" in result.stdout
    assert "budget" in result.stdout
    assert "catalog" in result.stdout


def test_cli_doctor() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Python:" in result.stdout


def test_cli_run_help() -> None:
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "--json" in result.stdout
    assert "--auto-approve" in result.stdout
