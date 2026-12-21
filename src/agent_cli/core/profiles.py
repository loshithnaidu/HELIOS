"""Phase 2: Model capability profiles, provider health monitoring, and repeatable coding benchmarks."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from agent_cli.core.router import ModelRouter, TaskRole


@dataclass
class ModelCapabilityProfile:
    """Measured capability profile for a model; unmeasured fields remain None ('unknown')."""

    provider_id: str
    model_id: str
    access_status: str
    context_window: int
    known_input_cost_per_1m: float | None = None
    known_output_cost_per_1m: float | None = None
    coding_accuracy: float | None = None
    tool_call_success_rate: float | None = None
    instruction_following: float | None = None
    avg_latency_ms: float | None = None
    reliability_score: float | None = None
    samples_run: int = 0

    def summary_dict(self) -> dict[str, Any]:
        def _fmt(val: float | None) -> float | str:
            return round(val, 4) if val is not None else "unknown"

        return {
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "access_status": self.access_status,
            "context_window": self.context_window,
            "coding_accuracy": _fmt(self.coding_accuracy),
            "tool_call_success_rate": _fmt(self.tool_call_success_rate),
            "instruction_following": _fmt(self.instruction_following),
            "avg_latency_ms": _fmt(self.avg_latency_ms),
            "reliability_score": _fmt(self.reliability_score),
            "samples_run": self.samples_run,
        }


@dataclass
class HealthRecord:
    """Runtime health counters for a provider/model endpoint."""

    successes: int = 0
    timeouts: int = 0
    rate_limits: int = 0
    errors: int = 0
    recoveries: int = 0
    consecutive_failures: int = 0
    retry_after_until: float = 0.0
    last_error: str = ""
    latencies_ms: list[float] = field(default_factory=list)


class ProviderHealthMonitor:
    """Tracks timeouts, rate limits, errors, latency, and recoveries per model endpoint."""

    def __init__(self) -> None:
        self._records: dict[str, HealthRecord] = {}

    def get(self, key: str) -> HealthRecord:
        return self._records.setdefault(key, HealthRecord())

    def record_success(self, key: str, latency_ms: float) -> None:
        rec = self.get(key)
        if rec.consecutive_failures > 0:
            rec.recoveries += 1
        rec.consecutive_failures = 0
        rec.successes += 1
        rec.retry_after_until = 0.0
        rec.latencies_ms.append(latency_ms)

    def record_failure(
        self,
        key: str,
        error_text: str,
        *,
        is_timeout: bool = False,
        is_rate_limit: bool = False,
        retry_after_seconds: float | None = None,
    ) -> None:
        rec = self.get(key)
        rec.consecutive_failures += 1
        rec.last_error = error_text
        if is_timeout:
            rec.timeouts += 1
        elif is_rate_limit:
            rec.rate_limits += 1
            if retry_after_seconds and retry_after_seconds > 0:
                rec.retry_after_until = time.monotonic() + retry_after_seconds
        else:
            rec.errors += 1

    def is_cooling_down(self, key: str) -> bool:
        rec = self.get(key)
        return rec.retry_after_until > time.monotonic()

    def reliability_score(self, key: str) -> float | None:
        rec = self.get(key)
        total = rec.successes + rec.timeouts + rec.rate_limits + rec.errors
        if total == 0:
            return None
        return rec.successes / total


@dataclass(frozen=True)
class BenchmarkTask:
    id: str
    category: str
    prompt: str
    tools: list[dict[str, Any]] | None = None


DEFAULT_CODING_BENCHMARK: tuple[BenchmarkTask, ...] = (
    BenchmarkTask(
        id="code_generation",
        category="code_generation",
        prompt="Write a Python function `def add(a: int, b: int) -> int:` that returns a + b.",
    ),
    BenchmarkTask(
        id="bug_fixing",
        category="bug_fixing",
        prompt="Fix the bug in `def is_even(n): return n % 2 == 1` and return the corrected `return n % 2 == 0`.",
    ),
    BenchmarkTask(
        id="instruction_following",
        category="instruction_following",
        prompt='Reply with ONLY valid JSON: {"status": "ok", "count": 3}',
    ),
    BenchmarkTask(
        id="structured_tool_call",
        category="structured_tool_call",
        prompt='Call read_file with path="README.md".',
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
    ),
    BenchmarkTask(
        id="multi_step_completion",
        category="multi_step_completion",
        prompt="List two short steps (1. and 2.) to verify a Python module, then end with DONE.",
    ),
)


@dataclass
class BenchmarkSuiteResult:
    provider_id: str
    model_id: str
    scores: dict[str, float]
    overall_score: float
    avg_latency_ms: float
    profile: ModelCapabilityProfile


def _score_task(task: BenchmarkTask, content: str, tool_calls: list[Any]) -> float:
    low = content.lower()
    if task.id == "code_generation":
        return 1.0 if ("def add" in content and "return" in content) else 0.0
    if task.id == "bug_fixing":
        return 1.0 if "n % 2 == 0" in content else 0.0
    if task.id == "instruction_following":
        try:
            parsed = json.loads(content.strip())
            return 1.0 if parsed == {"status": "ok", "count": 3} else 0.5
        except Exception:
            return 0.0
    if task.id == "structured_tool_call":
        for tc in tool_calls:
            if getattr(tc, "name", "") == "read_file":
                return 1.0
        return 0.0
    if task.id == "multi_step_completion":
        has_steps = ("1." in content and "2." in content)
        has_done = "done" in low
        return 1.0 if (has_steps and has_done) else (0.5 if (has_steps or has_done) else 0.0)
    return 0.0


async def run_coding_benchmark(
    router: ModelRouter,
    *,
    role: TaskRole = TaskRole.CODING,
    allow_paid: bool = False,
) -> BenchmarkSuiteResult:
    """Run the 5-task repeatable coding benchmark on ``role`` without paid usage unless approved."""
    spec = router.spec_for(role)
    if spec.is_billable and not allow_paid:
        raise PermissionError(
            f"Benchmark blocked on billable model '{spec.model}' ({spec.provider.value}); pass allow_paid=True to authorize."
        )

    scores: dict[str, float] = {}
    latencies: list[float] = []
    for task in DEFAULT_CODING_BENCHMARK:
        t0 = time.monotonic()
        resp = await router.complete(
            role=role,
            messages=[{"role": "user", "content": task.prompt}],
            tools=task.tools,
            temperature=0.0,
        )
        latencies.append((time.monotonic() - t0) * 1000.0)
        scores[task.id] = _score_task(task, resp.content or "", list(resp.tool_calls or []))

    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    overall = sum(scores.values()) / len(scores) if scores else 0.0
    coding_acc = (scores.get("code_generation", 0.0) + scores.get("bug_fixing", 0.0)) / 2.0
    tool_rate = scores.get("structured_tool_call", 0.0)
    instr = (scores.get("instruction_following", 0.0) + scores.get("multi_step_completion", 0.0)) / 2.0

    profile = ModelCapabilityProfile(
        provider_id=spec.provider.value,
        model_id=spec.model,
        access_status="paid" if spec.is_billable else ("local" if spec.is_local else "free"),
        context_window=spec.context_window,
        known_input_cost_per_1m=spec.input_cost_per_1m,
        known_output_cost_per_1m=spec.output_cost_per_1m,
        coding_accuracy=coding_acc,
        tool_call_success_rate=tool_rate,
        instruction_following=instr,
        avg_latency_ms=avg_lat,
        reliability_score=1.0,
        samples_run=len(DEFAULT_CODING_BENCHMARK),
    )
    return BenchmarkSuiteResult(
        provider_id=spec.provider.value,
        model_id=spec.model,
        scores=scores,
        overall_score=overall,
        avg_latency_ms=avg_lat,
        profile=profile,
    )
