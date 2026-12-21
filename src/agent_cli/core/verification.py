"""Phase 4: Live model verification, capability probes, and persistent verification store."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from agent_cli.core.discovery import VerificationStatus
from agent_cli.core.profiles import run_coding_benchmark
from agent_cli.core.providers import ProviderRegistry
from agent_cli.core.router import ModelRouter, ModelSpec, TaskRole, _adapter_to_provider_kind, verify_tool_calling


@dataclass
class VerificationRecord:
    provider_id: str
    model_id: str
    status: VerificationStatus
    verified_at: float
    latency_ms: float | None = None
    coding_score: float | None = None
    tool_calling_ok: bool | None = None
    multi_turn_ok: bool | None = None
    last_error: str = ""
    retry_after_seconds: float | None = None


class VerificationStore:
    """Persists verification results under .agent/cache/model_verification.json (no secrets)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (
            Path(path).resolve()
            if path
            else Path.cwd().resolve() / ".agent" / "cache" / "model_verification.json"
        )

    def load_all(self) -> dict[str, VerificationRecord]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            out: dict[str, VerificationRecord] = {}
            for k, v in (raw.get("records") or {}).items():
                out[k] = VerificationRecord(**v)
            return out
        except Exception:
            return {}

    def get(self, provider_id: str, model_id: str) -> VerificationRecord | None:
        return self.load_all().get(f"{provider_id}:{model_id}")

    def save(self, record: VerificationRecord) -> None:
        all_recs = self.load_all()
        all_recs[f"{record.provider_id}:{record.model_id}"] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "records": {k: asdict(v) for k, v in all_recs.items()}}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _classify_http_error(exc: Exception) -> tuple[VerificationStatus, float | None, str]:
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        ra = exc.response.headers.get("retry-after")
        ra_sec = float(ra) if (ra and ra.isdigit()) else None
        if code in (401, 403):
            return "auth_required", None, f"HTTP {code}: authentication required or forbidden"
        if code == 404:
            return "invalid_model", None, "HTTP 404: model not found on provider"
        if code == 429:
            return "rate_limited", ra_sec, "HTTP 429: rate limit exceeded"
        if code in (400, 422):
            return "unsupported", None, f"HTTP {code}: unsupported request parameters"
        if code >= 500:
            return "temporarily_unavailable", None, f"HTTP {code}: provider error"
        return "failed", None, f"HTTP {code}"
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return "temporarily_unavailable", None, f"Network/timeout error: {type(exc).__name__}"
    return "failed", None, str(exc)


async def verify_model_live(
    registry: ProviderRegistry,
    provider_id: str,
    model_id: str,
    *,
    store: VerificationStore | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    allow_paid: bool = False,
    run_benchmark: bool = True,
) -> VerificationRecord:
    """Verify live inference, multi-turn, coding, and tool calling for one model."""
    st = store or VerificationStore()
    prov = registry.get(provider_id)
    if not prov.is_configured():
        rec = VerificationRecord(
            provider_id=prov.id,
            model_id=model_id,
            status="auth_required",
            verified_at=time.time(),
            last_error=f"Missing {prov.api_key_env or 'API key'}",
        )
        st.save(rec)
        return rec

    base_url = registry.resolve_base_url(prov.id)
    if prov.adapter == "ollama" and not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"

    spec = ModelSpec(
        provider=_adapter_to_provider_kind(prov.adapter),
        model=model_id,
        base_url=base_url,
        api_key_env=prov.api_key_env if prov.requires_api_key else None,
        is_local=prov.is_local,
        context_window=prov.default_context_window,
    )
    if not prov.is_local and prov.requires_api_key and not prov.free_tier_available and not allow_paid:
        rec = VerificationRecord(
            provider_id=prov.id,
            model_id=model_id,
            status="unsupported",
            verified_at=time.time(),
            last_error="Paid verification blocked (₹0 budget).",
        )
        st.save(rec)
        return rec

    router = ModelRouter(routes={TaskRole.CODING: spec}, max_retries=1, transport=transport)
    t0 = time.monotonic()
    try:
        # 1. Basic inference + multi-turn check
        r1 = await router.complete(
            role=TaskRole.CODING,
            messages=[{"role": "user", "content": "Reply with OK"}],
            temperature=0.0,
        )
        if not r1.content.strip() and not r1.tool_calls:
            raise ValueError("Empty response from model")
        r2 = await router.complete(
            role=TaskRole.CODING,
            messages=[
                {"role": "user", "content": "Remember the word HELIOS."},
                {"role": "assistant", "content": "Remembered."},
                {"role": "user", "content": "What word did I ask you to remember?"},
            ],
            temperature=0.0,
        )
        multi_turn_ok = bool(r2.content.strip())
    except Exception as exc:
        status, ra_sec, err_msg = _classify_http_error(exc)
        rec = VerificationRecord(
            provider_id=prov.id,
            model_id=model_id,
            status=status,
            verified_at=time.time(),
            latency_ms=(time.monotonic() - t0) * 1000.0,
            last_error=err_msg,
            retry_after_seconds=ra_sec,
        )
        st.save(rec)
        return rec

    latency_ms = (time.monotonic() - t0) * 1000.0
    tool_ok, _ = await verify_tool_calling(router, TaskRole.CODING)
    coding_score: float | None = None
    if run_benchmark:
        try:
            bench = await run_coding_benchmark(router, role=TaskRole.CODING, allow_paid=allow_paid)
            coding_score = bench.overall_score
        except Exception:
            coding_score = None

    final_status: VerificationStatus = "verified"
    if tool_ok:
        final_status = "tool_calling_verified"
    elif coding_score is not None and coding_score >= 0.6:
        final_status = "coding_verified"

    rec = VerificationRecord(
        provider_id=prov.id,
        model_id=model_id,
        status=final_status,
        verified_at=time.time(),
        latency_ms=latency_ms,
        coding_score=coding_score,
        tool_calling_ok=tool_ok,
        multi_turn_ok=multi_turn_ok,
    )
    st.save(rec)
    return rec
