"""Optional bridge to the standalone helios-mascot TypeScript graphical mascot."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MascotCapabilitiesReport:
    is_tty: bool
    protocol: str
    terminal_name: str
    reason: str
    available: bool


def default_mascot_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "helios-mascot"


class MascotBridge:
    """Invokes the standalone ``helios-mascot`` CLI only when graphical rendering is verified."""

    def __init__(self, mascot_dir: str | Path | None = None) -> None:
        self.mascot_dir = Path(mascot_dir).resolve() if mascot_dir else default_mascot_dir()
        self._live_proc: subprocess.Popen[str] | None = None

    def is_installed(self) -> bool:
        return (self.mascot_dir / "dist" / "cli.js").is_file() and bool(shutil.which("node"))

    def start_live(self) -> bool:
        """Start side-by-side live graphical mascot if terminal graphics are supported."""
        if self._live_proc is not None and self._live_proc.poll() is None:
            return True
        cap = self.detect_capabilities()
        if not cap.available:
            return False
        node_bin = shutil.which("node")
        cli_js = self.mascot_dir / "dist" / "cli.js"
        if not node_bin or not cli_js.is_file():
            return False
        self._live_proc = subprocess.Popen(
            [node_bin, str(cli_js), "live"],
            stdin=subprocess.PIPE,
            stdout=None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return True

    def set_state(self, state_name: str) -> None:
        if self._live_proc is None or self._live_proc.poll() is not None or self._live_proc.stdin is None:
            return
        try:
            self._live_proc.stdin.write(json.dumps({"state": state_name}) + "\n")
            self._live_proc.stdin.flush()
        except OSError:
            pass

    def on_agent_event(self, event_type: str, data: dict[str, object] | None = None) -> None:
        """Translate AgentLoop runtime events into helios-mascot graphical states."""
        payload = data or {}
        if event_type == "turn_started":
            self.set_state("thinking")
        elif event_type == "tool_call":
            name = str(payload.get("name", "")).lower()
            if "read" in name or "symbol" in name or "repo_map" in name:
                self.set_state("reading")
            elif "search" in name or "references" in name or "explore" in name:
                self.set_state("searching")
            elif "edit" in name or "shell" in name:
                self.set_state("coding")
            else:
                self.set_state("thinking")
        elif event_type == "approval_requested":
            self.set_state("waiting")
        elif event_type in ("verifying", "reviewing"):
            self.set_state("thinking")
        elif event_type == "revising":
            self.set_state("coding")
        elif event_type in ("completed", "done"):
            self.set_state("success")
        elif event_type in ("error", "budget_exceeded", "blocked"):
            self.set_state("error")
        elif event_type == "cancelled":
            self.set_state("idle")

    def stop_live(self) -> None:
        if self._live_proc is None:
            return
        try:
            if self._live_proc.stdin is not None:
                self._live_proc.stdin.write(json.dumps({"command": "stop"}) + "\n")
                self._live_proc.stdin.flush()
                self._live_proc.stdin.close()
            self._live_proc.wait(timeout=2.0)
        except Exception:
            self._live_proc.kill()
        finally:
            self._live_proc = None

    def detect_capabilities(self) -> MascotCapabilitiesReport:
        node_bin = shutil.which("node")
        cli_js = self.mascot_dir / "dist" / "cli.js"
        if not node_bin or not cli_js.is_file():
            return MascotCapabilitiesReport(
                is_tty=sys.stdout.isatty(),
                protocol="none",
                terminal_name="unavailable",
                reason="helios-mascot build (dist/cli.js) or Node.js not found.",
                available=False,
            )
        try:
            proc = subprocess.run(
                [node_bin, str(cli_js), "capabilities"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            data = json.loads(proc.stdout)
            proto = str(data.get("protocol", "none"))
            return MascotCapabilitiesReport(
                is_tty=bool(data.get("isTTY", False)),
                protocol=proto,
                terminal_name=str(data.get("terminalName", "unknown")),
                reason=str(data.get("reason", "")),
                available=proto != "none",
            )
        except Exception as exc:
            return MascotCapabilitiesReport(
                is_tty=sys.stdout.isatty(),
                protocol="none",
                terminal_name="error",
                reason=f"Capability probe failed: {exc}",
                available=False,
            )

    def run_command(self, *args: str) -> subprocess.CompletedProcess[str]:
        node_bin = shutil.which("node")
        cli_js = self.mascot_dir / "dist" / "cli.js"
        if not node_bin or not cli_js.is_file():
            raise FileNotFoundError("helios-mascot is not built or Node.js is missing.")
        return subprocess.run(
            [node_bin, str(cli_js), *args],
            text=True,
            check=False,
        )
