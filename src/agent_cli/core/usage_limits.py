"""Phase 6: Local HELIOS usage dashboard tracking and configurable daily safety limits."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


@dataclass
class DailyLimits:
    """Local HELIOS safety limits (these do NOT increase external provider quotas)."""

    daily_request_limit: int = 500
    daily_token_limit: int = 2_000_000
    per_provider_limit: int = 250
    per_model_limit: int = 200
    max_requests_per_task: int = 40
    timezone_name: str = "UTC"


@dataclass
class UsageStats:
    date: str = field(default_factory=_utc_today_str)
    requests_today: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    rate_limited_requests: int = 0
    tokens_used: int = 0
    known_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    by_provider: dict[str, int] = field(default_factory=dict)
    by_model: dict[str, int] = field(default_factory=dict)

    @property
    def avg_latency_ms(self) -> float | None:
        if self.successful_requests <= 0:
            return None
        return self.total_latency_ms / self.successful_requests


class UsageTracker:
    """Persists daily local usage stats and enforces DailyLimits."""

    def __init__(
        self,
        *,
        stats_path: str | Path | None = None,
        limits_path: str | Path | None = None,
    ) -> None:
        base_dir = Path.cwd().resolve() / ".agent" / "cache"
        self.stats_path = Path(stats_path).resolve() if stats_path else base_dir / "usage_stats.json"
        self.limits_path = Path(limits_path).resolve() if limits_path else base_dir / "daily_limits.json"

    def load_limits(self) -> DailyLimits:
        if not self.limits_path.is_file():
            return DailyLimits()
        try:
            data = json.loads(self.limits_path.read_text(encoding="utf-8"))
            return DailyLimits(**{k: v for k, v in data.items() if k in DailyLimits.__dataclass_fields__})
        except Exception:
            return DailyLimits()

    def save_limits(self, limits: DailyLimits) -> None:
        self.limits_path.parent.mkdir(parents=True, exist_ok=True)
        self.limits_path.write_text(json.dumps(asdict(limits), indent=2), encoding="utf-8")

    def load_stats(self) -> UsageStats:
        today = _utc_today_str()
        if not self.stats_path.is_file():
            return UsageStats(date=today)
        try:
            data = json.loads(self.stats_path.read_text(encoding="utf-8"))
            if data.get("date") != today:
                return UsageStats(date=today)
            return UsageStats(**{k: v for k, v in data.items() if k in UsageStats.__dataclass_fields__})
        except Exception:
            return UsageStats(date=today)

    def save_stats(self, stats: UsageStats) -> None:
        self.stats_path.parent.mkdir(parents=True, exist_ok=True)
        self.stats_path.write_text(json.dumps(asdict(stats), indent=2), encoding="utf-8")

    def record_request(
        self,
        *,
        provider_id: str,
        model_id: str,
        success: bool,
        rate_limited: bool = False,
        tokens: int = 0,
        latency_ms: float = 0.0,
        cost_usd: float = 0.0,
    ) -> UsageStats:
        stats = self.load_stats()
        stats.requests_today += 1
        if success:
            stats.successful_requests += 1
            stats.total_latency_ms += max(0.0, latency_ms)
        else:
            stats.failed_requests += 1
        if rate_limited:
            stats.rate_limited_requests += 1
        stats.tokens_used += max(0, tokens)
        stats.known_cost_usd += max(0.0, cost_usd)
        stats.by_provider[provider_id] = stats.by_provider.get(provider_id, 0) + 1
        stats.by_model[model_id] = stats.by_model.get(model_id, 0) + 1
        self.save_stats(stats)
        return stats

    def check_allowed(
        self,
        provider_id: str,
        model_id: str,
        *,
        task_requests: int = 0,
    ) -> tuple[bool, str]:
        limits = self.load_limits()
        stats = self.load_stats()
        if stats.requests_today >= limits.daily_request_limit:
            return False, f"Local daily request limit reached ({stats.requests_today}/{limits.daily_request_limit}). Resets at 00:00 UTC."
        if stats.tokens_used >= limits.daily_token_limit:
            return False, f"Local daily token limit reached ({stats.tokens_used}/{limits.daily_token_limit}). Resets at 00:00 UTC."
        if stats.by_provider.get(provider_id, 0) >= limits.per_provider_limit:
            return False, f"Local per-provider daily limit reached for '{provider_id}' ({limits.per_provider_limit})."
        if stats.by_model.get(model_id, 0) >= limits.per_model_limit:
            return False, f"Local per-model daily limit reached for '{model_id}' ({limits.per_model_limit})."
        if task_requests >= limits.max_requests_per_task:
            return False, f"Per-task request limit reached ({limits.max_requests_per_task})."
        return True, "OK"

    def format_dashboard(self) -> dict[str, Any]:
        stats = self.load_stats()
        limits = self.load_limits()
        return {
            "scope": "local_helios_tracking (does not reflect external provider quotas)",
            "reset_schedule": f"00:00 {limits.timezone_name}",
            "stats": asdict(stats),
            "avg_latency_ms": round(stats.avg_latency_ms, 2) if stats.avg_latency_ms is not None else "unknown",
            "limits": asdict(limits),
        }
