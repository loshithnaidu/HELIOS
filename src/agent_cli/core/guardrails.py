"""Loop detection and token/cost budget guardrails."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal


ApprovalTier = Literal["auto", "ask_once", "hard_confirm"]

_AUTO_SHELL_PATTERNS = (
    r"^\s*(?:python\s+-m\s+)?pytest\b",
    r"^\s*ruff\s+check\b",
    r"^\s*git\s+(?:status|diff|log)\b",
    r"^\s*(?:ls|dir|Get-ChildItem|pwd|Get-Location)\b",
)

_DESTRUCTIVE_SHELL_PATTERNS = (
    r"\brm\s+-rf\b",
    r"\bRemove-Item\b.*-Recurse",
    r"\bdel\s+/s\b",
    r"\bgit\s+reset\s+--hard\b",
    r"\bgit\s+push\s+--force\b",
    r"\bFormat-Volume\b",
)


def classify_approval_tier(tool_name: str, arguments: dict[str, Any]) -> ApprovalTier:
    """Classify a tool call into confidence-based approval tiers."""
    if tool_name in (
        "read_file",
        "search_text",
        "get_symbol",
        "find_references",
        "get_repo_map",
        "explore_subagent",
    ):
        return "auto"
    if tool_name == "edit_file":
        return "ask_once"
    if tool_name == "run_shell":
        cmd = str(arguments.get("command", ""))
        for pat in _DESTRUCTIVE_SHELL_PATTERNS:
            if re.search(pat, cmd, re.IGNORECASE):
                return "hard_confirm"
        for pat in _AUTO_SHELL_PATTERNS:
            if re.search(pat, cmd, re.IGNORECASE):
                return "auto"
        return "ask_once"
    return "ask_once"


def _normalize_fingerprint(tool_name: str, args: dict[str, Any], error_text: str) -> str:
    canonical_args = json.dumps(args, sort_keys=True, default=str)
    # Normalize error by taking first 160 chars stripped of line numbers/volatile whitespace
    err_norm = " ".join(error_text.strip().split())[:160]
    raw = f"{tool_name}|{canonical_args}|{err_norm}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class LoopDecision:
    """Action recommended by the loop detector."""

    action: Literal["continue", "pivot", "ask_user"]
    repeat_count: int
    message: str = ""


class LoopDetector:
    """Detects repeated identical tool+error cycles to prevent token burn."""

    def __init__(self, *, pivot_threshold: int = 2, stop_threshold: int = 3) -> None:
        if stop_threshold < pivot_threshold:
            raise ValueError("stop_threshold must be >= pivot_threshold")
        self.pivot_threshold = pivot_threshold
        self.stop_threshold = stop_threshold
        self._failure_counts: dict[str, int] = {}
        self._last_fingerprint: str | None = None

    def record(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        is_error: bool,
        error_text: str = "",
    ) -> LoopDecision:
        if not is_error:
            # A successful tool call breaks the consecutive failure streak for that tool
            self._last_fingerprint = None
            return LoopDecision(action="continue", repeat_count=0)

        fp = _normalize_fingerprint(tool_name, args, error_text)
        count = self._failure_counts.get(fp, 0) + 1
        self._failure_counts[fp] = count
        self._last_fingerprint = fp

        if count >= self.stop_threshold:
            return LoopDecision(
                action="ask_user",
                repeat_count=count,
                message=(
                    f"Tool '{tool_name}' failed {count} times with the same arguments and error. "
                    "Stopping autonomous retries to ask the user for guidance."
                ),
            )
        if count >= self.pivot_threshold:
            return LoopDecision(
                action="pivot",
                repeat_count=count,
                message=(
                    f"LOOP GUARDRAIL: '{tool_name}' has failed {count} times identically. "
                    "Do NOT retry the same call. Pivot strategy: inspect the surrounding file/context, "
                    "verify assumptions, or ask the user."
                ),
            )
        return LoopDecision(action="continue", repeat_count=count)

    def reset(self) -> None:
        self._failure_counts.clear()
        self._last_fingerprint = None


@dataclass
class BudgetGuard:
    """Tracks token and USD spend against configurable per-task limits."""

    max_tokens: int | None = None
    max_cost_usd: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost_usd: float = 0.0
    history: list[tuple[str, int, int, float]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def record_usage(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float = 0.0,
    ) -> None:
        self.input_tokens += max(0, input_tokens)
        self.output_tokens += max(0, output_tokens)
        self.total_cost_usd += max(0.0, cost_usd)
        self.history.append((model, input_tokens, output_tokens, cost_usd))

    def check_exceeded(self) -> str | None:
        """Return a human-readable reason if any budget limit is exceeded, else None."""
        if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
            return f"Token budget exceeded ({self.total_tokens} >= {self.max_tokens})."
        if self.max_cost_usd is not None and self.total_cost_usd >= self.max_cost_usd:
            return f"Cost budget exceeded (${self.total_cost_usd:.4f} >= ${self.max_cost_usd:.4f})."
        return None
