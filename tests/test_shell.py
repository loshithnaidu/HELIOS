"""Tests for cross-shell execution adapters."""

from __future__ import annotations

import sys

import pytest

from agent_cli.tools.shell import (
    ShellAdapter,
    ShellType,
    detect_available_shells,
    get_adapter,
    run_shell,
    truncate_output,
)


def test_truncate_output_preserves_head_and_tail() -> None:
    lines = [f"line-{i}\n" for i in range(100)]
    text = "".join(lines)
    truncated, did_truncate = truncate_output(text, max_lines=20, max_chars=10_000)
    assert did_truncate is True
    assert "line-0" in truncated
    assert "line-99" in truncated
    assert "truncated 80 lines" in truncated


def test_powershell_adapter_uses_encoded_command() -> None:
    adapter = ShellAdapter(shell_type=ShellType.POWERSHELL, executable="powershell.exe")
    argv = adapter.build_argv('Write-Output "hello $env:USERNAME"')
    assert argv[0] == "powershell.exe"
    assert "-EncodedCommand" in argv
    assert "-NoProfile" in argv


def test_bash_adapter_uses_lc() -> None:
    adapter = ShellAdapter(shell_type=ShellType.BASH, executable="/bin/bash")
    argv = adapter.build_argv("echo hello")
    assert argv == ["/bin/bash", "-lc", "echo hello"]


@pytest.mark.asyncio
async def test_run_shell_default_echo() -> None:
    available = detect_available_shells()
    assert available, "Expected at least one shell on PATH"
    adapter = get_adapter()
    cmd = 'Write-Output "ok-shell"' if adapter.shell_type in (ShellType.POWERSHELL, ShellType.PWSH) else 'echo "ok-shell"'
    result = await run_shell(cmd, timeout_seconds=15.0)
    assert result.exit_code == 0
    assert result.timed_out is False
    assert "ok-shell" in result.stdout


@pytest.mark.asyncio
async def test_run_shell_timeout() -> None:
    adapter = get_adapter()
    if adapter.shell_type in (ShellType.POWERSHELL, ShellType.PWSH):
        cmd = "Start-Sleep -Seconds 5"
    else:
        cmd = "sleep 5"
    result = await run_shell(cmd, timeout_seconds=0.5)
    assert result.timed_out is True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell specific test")
@pytest.mark.asyncio
async def test_windows_powershell_quoting_safety() -> None:
    result = await run_shell(
        "$x = 'a & b | c'; Write-Output $x",
        shell=ShellType.POWERSHELL,
        timeout_seconds=30.0,
    )
    assert result.exit_code == 0
    assert "a & b | c" in result.stdout


def test_summarize_failure_log_extracts_pytest_and_tail() -> None:
    from agent_cli.tools.shell import summarize_failure_log

    raw = "\n".join(
        [f"noise line {i}" for i in range(30)]
        + [
            "FAILED tests/test_app.py::test_login - AssertionError: expected 200",
            '  File "src/app.py", line 42, in login',
            "AssertionError: expected 200",
        ]
    )
    summary = summarize_failure_log(raw)
    assert "FAILED tests/test_app.py::test_login" in summary
    assert "src/app.py" in summary
    assert "AssertionError" in summary
