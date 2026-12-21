"""Agent Energy System: resource-aware execution, unknown pricing tracking, and safe budget pauses."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class EnergyBudget:
    """Configurable resource limits. Default monetary limit is zero paid usage."""

    max_model_calls: int | None = None
    max_retries: int | None = None
    max_duration_seconds: float | None = None
    max_tokens: int | None = None
    max_cost_usd: float = 0.0


@dataclass(frozen=True)
class EnergyLimitStatus:
    """Outcome of checking energy limits."""

    exceeded: bool
    warning: bool
    reason: str = ""


@dataclass
class AgentEnergyManager:
    """Tracks actual model calls, tokens, retries, tool executions, elapsed time, and known/unknown cost."""

    budget: EnergyBudget = field(default_factory=EnergyBudget)
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    unknown_token_calls: int = 0
    tool_executions: int = 0
    retry_attempts: int = 0
    known_cost_usd: float = 0.0
    unknown_pricing_calls: int = 0
    started_at: float = field(default_factory=time.monotonic)
    call_log: list[dict[str, object]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    def record_model_call(
        self,
        *,
        model: str,
        input_tokens: int | None,
        output_tokens: int | None,
        cost_usd: float | None,
        pricing_known: bool = True,
        retries: int = 0,
    ) -> None:
        self.model_calls += 1
        self.retry_attempts += max(0, retries)

        if input_tokens is None or output_tokens is None:
            self.unknown_token_calls += 1
        else:
            self.input_tokens += max(0, input_tokens)
            self.output_tokens += max(0, output_tokens)

        if not pricing_known or cost_usd is None:
            self.unknown_pricing_calls += 1
        else:
            self.known_cost_usd += max(0.0, cost_usd)

        self.call_log.append(
            {
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd if pricing_known else None,
                "pricing_known": pricing_known,
            }
        )

    def record_tool_execution(self, count: int = 1) -> None:
        self.tool_executions += max(0, count)

    def record_retry(self, count: int = 1) -> None:
        self.retry_attempts += max(0, count)

    def check_limits(self) -> EnergyLimitStatus:
        """Check whether any hard energy limit is exceeded or approaching (>=80%)."""
        b = self.budget
        if b.max_model_calls is not None and self.model_calls >= b.max_model_calls:
            return EnergyLimitStatus(
                True,
                False,
                f"Model-call limit reached ({self.model_calls} >= {b.max_model_calls}).",
            )
        if b.max_retries is not None and self.retry_attempts > b.max_retries:
            return EnergyLimitStatus(
                True,
                False,
                f"Retry limit reached ({self.retry_attempts} > {b.max_retries}).",
            )
        if b.max_duration_seconds is not None and self.elapsed_seconds >= b.max_duration_seconds:
            return EnergyLimitStatus(
                True,
                False,
                f"Task duration limit reached ({self.elapsed_seconds:.2f}s >= {b.max_duration_seconds:.2f}s).",
            )
        if b.max_tokens is not None and self.total_tokens >= b.max_tokens:
            return EnergyLimitStatus(
                True,
                False,
                f"Token limit reached ({self.total_tokens} >= {b.max_tokens}).",
            )
        if self.known_cost_usd > b.max_cost_usd + 1e-9:
            return EnergyLimitStatus(
                True,
                False,
                f"Monetary budget exceeded (${self.known_cost_usd:.4f} > ${b.max_cost_usd:.4f}).",
            )

        # Warning check at >= 80% of call or token budget
        warn = False
        warn_reason = ""
        if b.max_model_calls is not None and b.max_model_calls > 0:
            if self.model_calls >= max(1, int(b.max_model_calls * 0.8)):
                warn = True
                warn_reason = f"Approaching model-call limit ({self.model_calls}/{b.max_model_calls})."
        if b.max_tokens is not None and b.max_tokens > 0:
            if self.total_tokens >= max(1, int(b.max_tokens * 0.8)):
                warn = True
                warn_reason = f"Approaching token limit ({self.total_tokens}/{b.max_tokens})."
        return EnergyLimitStatus(False, warn, warn_reason)

    def format_energy_report(self) -> str:
        cost_str = f"${self.known_cost_usd:.4f}"
        if self.unknown_pricing_calls > 0:
            cost_str += f" (+ {self.unknown_pricing_calls} call(s) with UNKNOWN pricing)"
        tok_str = f"{self.total_tokens} (in={self.input_tokens}, out={self.output_tokens})"
        if self.unknown_token_calls > 0:
            tok_str += f" (+ {self.unknown_token_calls} call(s) with unknown token usage)"
        return (
            "Energy Consumption Report:\n"
            f"- Model calls: {self.model_calls}\n"
            f"- Tool executions: {self.tool_executions}\n"
            f"- Retries: {self.retry_attempts}\n"
            f"- Elapsed time: {self.elapsed_seconds:.2f}s\n"
            f"- Tokens: {tok_str}\n"
            f"- Known cost: {cost_str} (budget cap: ${self.budget.max_cost_usd:.4f})"
        )
