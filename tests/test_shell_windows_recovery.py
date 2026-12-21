"""Regression tests for Windows PowerShell command validation, CLIXML cleanup, and recovered tool summaries."""

from __future__ import annotations

import base64
from io import StringIO
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from agent_cli.core.loop import AgentEvent, AgentLoop
from agent_cli.core.providers import ProviderConfigStore
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.tools.shell import (
    ShellAdapter,
    ShellType,
    run_shell,
    strip_clixml,
    validate_shell_command,
)
from agent_cli.tui.app import HeliosTUIApp
from agent_cli.tui.renderer import render_tui_v2


def test_validate_shell_command_catches_unix_and_incomplete_ps_flags() -> None:
    err_ls = validate_shell_command("ls -la | head -30", ShellType.POWERSHELL)
    assert err_ls is not None and "Get-ChildItem" in err_ls

    err_head = validate_shell_command("Get-Content a.py | head -10", ShellType.POWERSHELL)
    assert err_head is not None and "Select-Object -First" in err_head

    err_grep = validate_shell_command("grep -rn foo src/", ShellType.POWERSHELL)
    assert err_grep is not None and "Select-String" in err_grep

    err_dir = validate_shell_command("dir /b /s D:\\agent\\src", ShellType.POWERSHELL)
    assert err_dir is not None and "Get-ChildItem -Recurse" in err_dir

    err_filter = validate_shell_command("Get-ChildItem -Path docs -Recurse -Filter", ShellType.POWERSHELL)
    assert err_filter is not None and "-Filter" in err_filter

    # Valid PowerShell passes
    assert validate_shell_command("Get-ChildItem -Path docs -Recurse -Filter '*.md'", ShellType.POWERSHELL) is None


def test_strip_clixml_drops_progress_and_preserves_errors_and_warnings() -> None:
    progress_only = (
        "#< CLIXML\n"
        '<Objs Version="1.1.0.1" xmlns="http://schemas.microsoft.com/powershell/2004/04">'
        '<Obj S="progress" RefId="0"><TN RefId="0"><T>System.Management.Automation.PSCustomObject</T></TN></Obj>'
        "</Objs>"
    )
    assert strip_clixml(progress_only) == ""

    with_error = (
        "#< CLIXML\n"
        '<Objs Version="1.1.0.1">'
        '<Obj S="progress" RefId="0"></Obj>'
        '<S S="Error">Cannot find path _x000D__x000A_</S>'
        '<S S="warning">Deprecated flag</S>'
        "</Objs>"
    )
    cleaned = strip_clixml(with_error)
    assert "Cannot find path" in cleaned
    assert "WARNING: Deprecated flag" in cleaned
    assert "CLIXML" not in cleaned
    assert "progress" not in cleaned


def test_powershell_argv_suppresses_progress_preference() -> None:
    adapter = ShellAdapter(ShellType.POWERSHELL, "powershell.exe")
    argv = adapter.build_argv("Get-Location")
    encoded = argv[-1]
    decoded = base64.b64decode(encoded).decode("utf-16-le")
    assert "$ProgressPreference = 'SilentlyContinue'" in decoded


@pytest.mark.asyncio
async def test_run_shell_rejects_invalid_ps_command_without_executing(tmp_path: Path) -> None:
    res = await run_shell(
        "Get-ChildItem -Path docs -Recurse -Filter",
        cwd=tmp_path,
        shell=ShellType.POWERSHELL,
    )
    assert res.exit_code == 2
    assert "missing its required value" in res.stderr


@pytest.mark.asyncio
async def test_invalid_ps_command_rejected_without_powershell_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from unittest.mock import AsyncMock

    # Simulate Linux runner with no PowerShell/pwsh installed
    monkeypatch.setattr(
        "agent_cli.tools.shell.detect_available_shells",
        lambda: {ShellType.BASH: "/bin/bash", ShellType.SH: "/bin/sh"},
    )
    mock_exec = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", mock_exec)

    res = await run_shell(
        "Get-ChildItem -Path docs -Recurse -Filter",
        cwd=tmp_path,
        shell=ShellType.POWERSHELL,
    )
    assert res.exit_code == 2
    assert "missing its required value" in res.stderr
    assert mock_exec.await_count == 0

    res_unix = await run_shell(
        "ls -la | head -10",
        cwd=tmp_path,
        shell=ShellType.PWSH,
    )
    assert res_unix.exit_code == 2
    assert "Get-ChildItem" in res_unix.stderr
    assert mock_exec.await_count == 0


@pytest.mark.asyncio
async def test_valid_command_raises_when_requested_shell_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "agent_cli.tools.shell.detect_available_shells",
        lambda: {ShellType.BASH: "/bin/bash", ShellType.SH: "/bin/sh"},
    )
    with pytest.raises(ValueError, match="Requested shell 'powershell' is not available"):
        await run_shell("Get-Location", cwd=tmp_path, shell=ShellType.POWERSHELL)


def test_cross_platform_shell_adapter_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_cli.tools.shell import get_adapter

    # Linux with pwsh installed keeps pwsh distinct from powershell
    monkeypatch.setattr("agent_cli.tools.shell.sys.platform", "linux")
    monkeypatch.setattr(
        "agent_cli.tools.shell.detect_available_shells",
        lambda: {ShellType.PWSH: "/usr/bin/pwsh", ShellType.BASH: "/bin/bash", ShellType.SH: "/bin/sh"},
    )
    assert get_adapter(ShellType.PWSH).executable == "/usr/bin/pwsh"
    with pytest.raises(ValueError, match="powershell"):
        get_adapter(ShellType.POWERSHELL)

    # Windows with both powershell.exe and pwsh.exe resolves each explicitly
    monkeypatch.setattr("agent_cli.tools.shell.sys.platform", "win32")
    monkeypatch.setattr(
        "agent_cli.tools.shell.detect_available_shells",
        lambda: {
            ShellType.POWERSHELL: r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            ShellType.PWSH: r"C:\Program Files\PowerShell\7\pwsh.exe",
        },
    )
    ps = get_adapter(ShellType.POWERSHELL)
    pwsh = get_adapter(ShellType.PWSH)
    assert ps.shell_type == ShellType.POWERSHELL and ps.executable.endswith("powershell.exe")
    assert pwsh.shell_type == ShellType.PWSH and pwsh.executable.endswith("pwsh.exe")
    assert ps.executable != pwsh.executable


def test_tui_collapses_recovered_tool_error_and_keeps_unresolved_visible(tmp_path: Path) -> None:
    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
    )
    app.state.add_user_message("inspect")
    # run_shell fails once, then succeeds (recovered)
    app.state.handle_event(AgentEvent(type="tool_call", turn=1, data={"id": "s1", "name": "run_shell", "arguments": {"command": "ls -la"}}))
    app.state.handle_event(AgentEvent(type="tool_result", turn=1, data={"id": "s1", "name": "run_shell", "is_error": True, "output_preview": "invalid"}))
    app.state.handle_event(AgentEvent(type="tool_call", turn=1, data={"id": "s2", "name": "run_shell", "arguments": {"command": "Get-ChildItem"}}))
    app.state.handle_event(AgentEvent(type="tool_result", turn=1, data={"id": "s2", "name": "run_shell", "is_error": False, "output_preview": "ok"}))
    # read_file fails and never recovers (unresolved)
    app.state.handle_event(AgentEvent(type="tool_call", turn=1, data={"id": "r1", "name": "read_file", "arguments": {"path": "missing.py"}}))
    app.state.handle_event(AgentEvent(type="tool_result", turn=1, data={"id": "r1", "name": "read_file", "is_error": True, "output_preview": "not found"}))

    buf = StringIO()
    Console(file=buf, width=120).print(render_tui_v2(app.state, width=120, height=30))
    collapsed = buf.getvalue()
    assert "run_shell completed after 1 retry" in collapsed
    assert "read_file(missing.py)" in collapsed

    app.handle_key("CTRL_E")
    buf2 = StringIO()
    Console(file=buf2, width=120).print(render_tui_v2(app.state, width=120, height=40))
    expanded = buf2.getvalue()
    assert "run_shell(ls -la)" in expanded
    assert "run_shell(Get-ChildItem)" in expanded
