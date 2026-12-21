"""Cross-shell execution with explicit adapters for PowerShell, bash/zsh, and WSL."""

from __future__ import annotations

import asyncio
import base64
import os
import re
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable


class ShellType(str, Enum):
    """Supported shell adapters."""

    POWERSHELL = "powershell"
    PWSH = "pwsh"
    BASH = "bash"
    ZSH = "zsh"
    WSL = "wsl"
    SH = "sh"


@dataclass(frozen=True)
class ShellAdapter:
    """Adapter encapsulating executable resolution and safe command invocation."""

    shell_type: ShellType
    executable: str

    def build_argv(self, command: str) -> list[str]:
        """Build an argument vector that safely passes ``command`` without shell-quoting bugs."""
        if self.shell_type in (ShellType.POWERSHELL, ShellType.PWSH):
            # Force UTF-8 output encoding and suppress CLIXML progress noise on stderr.
            wrapped = (
                "$ProgressPreference = 'SilentlyContinue'; "
                "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                "$OutputEncoding = [System.Text.Encoding]::UTF8; "
                f"{command}"
            )
            encoded = base64.b64encode(wrapped.encode("utf-16-le")).decode("ascii")
            return [
                self.executable,
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-EncodedCommand",
                encoded,
            ]
        if self.shell_type == ShellType.WSL:
            return [self.executable, "--", "bash", "-lc", command]
        if self.shell_type in (ShellType.BASH, ShellType.ZSH):
            return [self.executable, "-lc", command]
        return [self.executable, "-c", command]


@dataclass(frozen=True)
class ShellResult:
    """Structured result of a shell command execution."""

    command: str
    shell: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    truncated: bool
    duration_ms: int
    log_path: str | None = None
    failure_summary: str = ""

    def format_for_llm(self) -> str:
        """Render a concise, token-efficient summary for the agent loop."""
        parts = [f"shell={self.shell} exit_code={self.exit_code} duration_ms={self.duration_ms}"]
        if self.timed_out:
            parts.append("STATUS: TIMED OUT")
        if self.failure_summary:
            parts.append(f"--- failure summary ---\n{self.failure_summary}")
            if self.log_path:
                parts.append(f"Full log saved to: {self.log_path}")
            return "\n".join(parts)
        if self.truncated:
            parts.append("NOTE: output truncated (head+tail preserved)")
        if self.stdout.strip():
            parts.append(f"--- stdout ---\n{self.stdout.rstrip()}")
        if self.stderr.strip():
            parts.append(f"--- stderr ---\n{self.stderr.rstrip()}")
        if not self.stdout.strip() and not self.stderr.strip():
            parts.append("(no output)")
        return "\n".join(parts)


def detect_available_shells() -> dict[ShellType, str]:
    """Return a mapping of available shell types to their resolved executable paths."""
    candidates: list[tuple[ShellType, list[str]]] = [
        (ShellType.PWSH, ["pwsh", "pwsh.exe"]),
        (ShellType.POWERSHELL, ["powershell", "powershell.exe"]),
        (ShellType.WSL, ["wsl", "wsl.exe"]),
        (ShellType.ZSH, ["zsh"]),
        (ShellType.BASH, ["bash"]),
        (ShellType.SH, ["sh"]),
    ]
    found: dict[ShellType, str] = {}
    for shell_type, names in candidates:
        for name in names:
            path = shutil.which(name)
            if path:
                found[shell_type] = path
                break
    return found


def get_adapter(shell: ShellType | str | None = None) -> ShellAdapter:
    """Resolve a ``ShellAdapter`` for the requested or platform-default shell."""
    available = detect_available_shells()
    if shell is not None:
        target = ShellType(shell) if isinstance(shell, str) else shell
        if target in available:
            return ShellAdapter(shell_type=target, executable=available[target])
        raise ValueError(
            f"Requested shell '{target.value}' is not available. "
            f"Available: {[s.value for s in available]}"
        )

    if sys.platform == "win32":
        preference = [ShellType.PWSH, ShellType.POWERSHELL, ShellType.BASH, ShellType.WSL]
    else:
        preference = [ShellType.ZSH, ShellType.BASH, ShellType.SH, ShellType.PWSH]

    for candidate in preference:
        if candidate in available:
            return ShellAdapter(shell_type=candidate, executable=available[candidate])

    raise RuntimeError("No supported shell executable found on PATH.")


def truncate_output(
    text: str,
    max_lines: int = 200,
    max_chars: int = 16_000,
) -> tuple[str, bool]:
    """Keep head and tail of large outputs so both early and late diagnostics survive."""
    if not text:
        return "", False

    lines = text.splitlines(keepends=True)
    truncated = False

    if len(lines) > max_lines:
        head_count = max_lines // 2
        tail_count = max_lines - head_count
        omitted_lines = len(lines) - max_lines
        marker = f"\n... [truncated {omitted_lines} lines] ...\n"
        text = "".join(lines[:head_count]) + marker + "".join(lines[-tail_count:])
        truncated = True

    if len(text) > max_chars:
        half = (max_chars - 80) // 2
        omitted_chars = len(text) - (2 * half)
        marker = f"\n... [truncated {omitted_chars} chars] ...\n"
        text = text[:half] + marker + text[-half:]
        truncated = True

    return text, truncated


def summarize_failure_log(raw_output: str) -> str:
    """Extract failed tests, file:line locations, assertions, and last 15 lines."""
    lines = [ln.rstrip() for ln in raw_output.splitlines()]
    failed_tests = [ln for ln in lines if ln.startswith("FAILED ") or "FAIL " in ln][:10]
    locations = [
        ln for ln in lines if re.search(r"([A-Za-z0-9_./\\-]+\.[A-Za-z]+:\d+|File \".*\", line \d+)", ln)
    ][:10]
    assertions = [
        ln for ln in lines if re.search(r"(AssertionError|Error:|Exception:|assert )", ln)
    ][:8]
    tail = lines[-15:]

    sections: list[str] = []
    if failed_tests:
        sections.append("Failed tests:\n" + "\n".join(f"  {t}" for t in failed_tests))
    if locations:
        sections.append("Locations:\n" + "\n".join(f"  {loc}" for loc in locations))
    if assertions:
        sections.append("Assertions/Errors:\n" + "\n".join(f"  {a}" for a in assertions))
    if tail:
        sections.append("Last 15 lines:\n" + "\n".join(tail))
    return "\n".join(sections)


async def _read_stream(
    stream: asyncio.StreamReader | None,
    sink: list[str],
    stream_name: str,
    on_output: Callable[[str, str], None] | None,
) -> None:
    if stream is None:
        return
    while True:
        chunk = await stream.readline()
        if not chunk:
            break
        decoded = chunk.decode("utf-8", errors="replace")
        sink.append(decoded)
        if on_output is not None:
            on_output(stream_name, decoded)


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.kill()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=3.0)
    except asyncio.TimeoutError:
        pass


_CLIXML_BLOCK_RE = re.compile(r"#<\s*CLIXML.*?(<Objs.*?</Objs>)", re.DOTALL | re.IGNORECASE)
_CLIXML_ERR_RE = re.compile(r'<S\s+S="Error">(.*?)</S>', re.DOTALL | re.IGNORECASE)
_CLIXML_WARN_RE = re.compile(r'<S\s+S="warning">(.*?)</S>', re.DOTALL | re.IGNORECASE)
_DANGLING_PS_FLAG_RE = re.compile(
    r"(?:^|\s)-(Filter|Path|LiteralPath|Include|Exclude|Name|Value|Pattern|First|Last|Encoding|Destination)\s*(?:\||$)",
    re.IGNORECASE,
)


def strip_clixml(text: str) -> str:
    """Remove PowerShell CLIXML progress metadata from stderr while preserving genuine errors/warnings."""
    if "CLIXML" not in text and "<Objs" not in text:
        return text
    preserved: list[str] = []
    for match in _CLIXML_BLOCK_RE.finditer(text):
        xml_body = match.group(1)
        for err in _CLIXML_ERR_RE.findall(xml_body):
            cleaned = err.replace("_x000D__x000A_", "\n").replace("_x000A_", "\n").strip()
            if cleaned:
                preserved.append(cleaned)
        for warn in _CLIXML_WARN_RE.findall(xml_body):
            cleaned = warn.replace("_x000D__x000A_", "\n").replace("_x000A_", "\n").strip()
            if cleaned:
                preserved.append(f"WARNING: {cleaned}")
    remainder = _CLIXML_BLOCK_RE.sub("", text).strip()
    parts = [p for p in [remainder, *preserved] if p]
    return "\n".join(parts)


def validate_shell_command(command: str, shell_type: ShellType) -> str | None:
    """Validate shell command syntax before execution and return actionable feedback on errors."""
    stripped = command.strip()
    if not stripped:
        return "Validation error: command is empty."
    if shell_type in (ShellType.POWERSHELL, ShellType.PWSH):
        dangling = _DANGLING_PS_FLAG_RE.search(stripped)
        if dangling:
            flag = dangling.group(1)
            return (
                f"Validation error: PowerShell parameter '-{flag}' is missing its required value. "
                f"Provide an argument (e.g., -{flag} '*.py') or use read_file/search_text instead."
            )
        if re.search(r"(?:^|[|;&])\s*ls\s+-[la]+", stripped):
            return (
                "Validation error: 'ls -la' is Unix syntax unsupported in Windows PowerShell. "
                "Use 'Get-ChildItem' (or the read_file tool on a directory)."
            )
        if re.search(r"\|\s*head\s+-?\d+", stripped):
            return (
                "Validation error: 'head' is Unix syntax unsupported in Windows PowerShell. "
                "Use 'Select-Object -First N' instead."
            )
        if re.search(r"\|\s*tail\s+-?\d+", stripped):
            return (
                "Validation error: 'tail' is Unix syntax unsupported in Windows PowerShell. "
                "Use 'Select-Object -Last N' instead."
            )
        if re.search(r"(?:^|[|;&])\s*grep\s+", stripped):
            return (
                "Validation error: 'grep' is Unix syntax unsupported in Windows PowerShell. "
                "Use 'Select-String' (or the search_text tool) instead."
            )
        if re.search(r"(?:^|[|;&])\s*dir\s+/[bs]", stripped, re.IGNORECASE):
            return (
                "Validation error: 'dir /b /s' is cmd.exe syntax unsupported in Windows PowerShell. "
                "Use 'Get-ChildItem -Recurse' instead."
            )
    return None


async def run_shell(
    command: str,
    *,
    cwd: str | Path | None = None,
    shell: ShellType | str | None = None,
    timeout_seconds: float = 60.0,
    max_lines: int = 200,
    max_chars: int = 16_000,
    env_overrides: dict[str, str] | None = None,
    on_output: Callable[[str, str], None] | None = None,
) -> ShellResult:
    """Execute ``command`` using an explicit shell adapter with timeout and output capping."""
    work_dir = Path(cwd).resolve() if cwd else Path.cwd().resolve()
    if not work_dir.is_dir():
        raise FileNotFoundError(f"Working directory does not exist: {work_dir}")

    # Parse and validate before resolving the requested shell binary so invalid
    # commands return structured feedback even on platforms without that shell.
    requested_shell = ShellType(shell) if isinstance(shell, str) else shell
    adapter: ShellAdapter | None = None
    if requested_shell is None:
        adapter = get_adapter(None)
        shell_type = adapter.shell_type
    else:
        shell_type = requested_shell

    validation_err = validate_shell_command(command, shell_type)
    if validation_err is not None:
        return ShellResult(
            command=command,
            shell=shell_type.value,
            exit_code=2,
            stdout="",
            stderr=validation_err,
            timed_out=False,
            truncated=False,
            duration_ms=0,
        )

    if adapter is None:
        adapter = get_adapter(shell_type)

    argv = adapter.build_argv(command)
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)

    started = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(work_dir),
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    timed_out = False

    read_tasks = asyncio.gather(
        _read_stream(proc.stdout, stdout_chunks, "stdout", on_output),
        _read_stream(proc.stderr, stderr_chunks, "stderr", on_output),
    )

    try:
        await asyncio.wait_for(asyncio.gather(proc.wait(), read_tasks), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        timed_out = True
        await _terminate_process(proc)
        await asyncio.gather(read_tasks, return_exceptions=True)

    duration_ms = int((time.monotonic() - started) * 1000)
    raw_stdout = "".join(stdout_chunks)
    raw_stderr = strip_clixml("".join(stderr_chunks))

    stdout_capped, out_trunc = truncate_output(raw_stdout, max_lines=max_lines, max_chars=max_chars)
    stderr_capped, err_trunc = truncate_output(raw_stderr, max_lines=max_lines, max_chars=max_chars)

    exit_code = proc.returncode if proc.returncode is not None else -1
    combined_raw = "\n".join(p for p in (raw_stdout, raw_stderr) if p.strip())
    log_path: str | None = None
    failure_summary = ""
    if exit_code != 0 and (len(combined_raw.splitlines()) > 25 or len(combined_raw) > 1500):
        logs_dir = work_dir / ".agent" / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = logs_dir / f"shell_{uuid.uuid4().hex[:8]}.log"
        log_file.write_text(combined_raw, encoding="utf-8")
        log_path = str(log_file)
        failure_summary = summarize_failure_log(combined_raw)

    return ShellResult(
        command=command,
        shell=adapter.shell_type.value,
        exit_code=exit_code,
        stdout=stdout_capped,
        stderr=stderr_capped,
        timed_out=timed_out,
        truncated=out_trunc or err_trunc,
        duration_ms=duration_ms,
        log_path=log_path,
        failure_summary=failure_summary,
    )
