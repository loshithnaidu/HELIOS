"""NVIDIA NIM first-launch onboarding, persistence, format validation, and real verification."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

NVIDIA_PROVIDER_ID = "nvidia"
NVIDIA_API_KEY_ENV = "NVIDIA_API_KEY"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_API_KEY_URL = "https://build.nvidia.com/explore/discover?modal=api-key"
NVIDIA_EXPLORE_URL = "https://build.nvidia.com/explore"

VerifyState = Literal[
    "Connected",
    "Invalid key",
    "Access denied",
    "Rate limited",
    "Network error",
    "Verification failed",
]

ModelAccessLabel = Literal[
    "Free Endpoint",
    "Downloadable Free Endpoint",
    "Other endpoint",
]

NVIDIA_ONBOARDING_BENEFITS: tuple[str, ...] = (
    "Access selected free serverless inference endpoints.",
    "Discover available reasoning and coding models.",
    "Connect an NVIDIA API key to HELIOS.",
    "Use supported models through the existing NVIDIA provider integration.",
    "Explore new available models through NVIDIA's catalog.",
)

NVIDIA_SETUP_STEPS: tuple[str, ...] = (
    "1. Sign in or register with NVIDIA.",
    "2. Open the NVIDIA API Catalog.",
    '3. Select a model with the "Free Endpoint" designation.',
    "4. Generate or obtain an API key through NVIDIA's interface.",
    "5. Copy the key.",
    "6. Return to HELIOS.",
    "7. Paste the key into a secure masked input field.",
    "8. Save and verify the connection.",
)

NVIDIA_DISCLAIMER = (
    "Free endpoints are subject to availability, rate limits, usage restrictions "
    "and NVIDIA policies."
)


@dataclass(frozen=True)
class NvidiaModelEntry:
    id: str
    access_label: ModelAccessLabel = "Other endpoint"


@dataclass
class NvidiaVerifyResult:
    state: VerifyState
    ok: bool
    message: str
    models: list[NvidiaModelEntry] = field(default_factory=list)


class NvidiaOnboardingStore:
    """Persists first-launch NVIDIA welcome dismissal state (never stores API keys)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else (Path.home() / ".helios" / "onboarding.json")

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write(self, data: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError:
            pass

    @property
    def is_dismissed(self) -> bool:
        return bool(self._read().get("nvidia_welcome_dismissed", False))

    def should_show_welcome(self, *, has_nvidia_key: bool | None = None) -> bool:
        if self.is_dismissed:
            return False
        if has_nvidia_key is None:
            has_nvidia_key = bool(os.environ.get(NVIDIA_API_KEY_ENV, "").strip())
        return not has_nvidia_key

    def mark_dismissed(self, reason: str = "later") -> None:
        data = self._read()
        data["nvidia_welcome_dismissed"] = True
        data["nvidia_welcome_reason"] = reason
        data["nvidia_welcome_at"] = time.time()
        self._write(data)

    def reset(self) -> None:
        data = self._read()
        data.pop("nvidia_welcome_dismissed", None)
        data.pop("nvidia_welcome_reason", None)
        data.pop("nvidia_welcome_at", None)
        self._write(data)


def validate_nvidia_key_format(secret: str) -> tuple[bool, str]:
    """Validate basic format of an NVIDIA Endpoints API key without exposing it."""
    val = (secret or "").strip()
    if not val:
        return False, "Paste an NVIDIA API key or press Esc to go back."
    if any(ch.isspace() for ch in val):
        return False, "API key must not contain spaces or newlines."
    if len(val) < 12:
        return False, "API key looks too short. Copy the full key from build.nvidia.com."
    if val.lower().startswith("ngc-") or val.lower().startswith("ngc_"):
        return (
            False,
            "That looks like an NGC personal key. Use an NVIDIA Endpoints API key from build.nvidia.com.",
        )
    return True, ""


def _classify_nvidia_model(item: dict[str, Any]) -> NvidiaModelEntry:
    mid = str(item.get("id") or "").strip()
    raw_labels = " ".join(
        str(item.get(k) or "") for k in ("label", "tier", "endpoint_type", "description")
    ).lower()
    if "downloadable" in raw_labels and "free" in raw_labels:
        label: ModelAccessLabel = "Downloadable Free Endpoint"
    elif "free endpoint" in raw_labels or item.get("free_endpoint") is True:
        label = "Free Endpoint"
    else:
        label = "Other endpoint"
    return NvidiaModelEntry(id=mid, access_label=label)


async def verify_nvidia_api_key(
    api_key: str,
    *,
    base_url: str = NVIDIA_BASE_URL,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 12.0,
) -> NvidiaVerifyResult:
    """Perform a real GET /models check against NVIDIA NIM without logging or exposing the key."""
    ok_fmt, fmt_msg = validate_nvidia_key_format(api_key)
    if not ok_fmt:
        return NvidiaVerifyResult(state="Invalid key", ok=False, message=fmt_msg)

    url = f"{base_url.rstrip('/')}/models"
    headers = {"Authorization": f"Bearer {api_key.strip()}", "Accept": "application/json"}
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http.get(url, headers=headers)
        if resp.status_code == 200:
            models: list[NvidiaModelEntry] = []
            try:
                payload = resp.json()
                raw_data = payload.get("data") if isinstance(payload, dict) else []
                if isinstance(raw_data, list):
                    for item in raw_data:
                        if isinstance(item, dict) and item.get("id"):
                            models.append(_classify_nvidia_model(item))
            except Exception:
                models = []
            count_msg = f"{len(models)} model(s) listed" if models else "Authenticated"
            return NvidiaVerifyResult(
                state="Connected",
                ok=True,
                message=f"Connected — {count_msg}.",
                models=models,
            )
        if resp.status_code == 401:
            return NvidiaVerifyResult(
                state="Invalid key",
                ok=False,
                message="Invalid key (HTTP 401). Confirm it is an NVIDIA Endpoints API key.",
            )
        if resp.status_code == 403:
            return NvidiaVerifyResult(
                state="Access denied",
                ok=False,
                message="Access denied (HTTP 403). Check account permissions on build.nvidia.com.",
            )
        if resp.status_code == 429:
            return NvidiaVerifyResult(
                state="Rate limited",
                ok=False,
                message="Rate limited (HTTP 429). Wait briefly and try again.",
            )
        return NvidiaVerifyResult(
            state="Verification failed",
            ok=False,
            message=f"Verification failed (HTTP {resp.status_code}).",
        )
    except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError, httpx.RequestError):
        return NvidiaVerifyResult(
            state="Network error",
            ok=False,
            message="Network error reaching integrate.api.nvidia.com. Key saved locally if Remember is enabled.",
        )
    except Exception as exc:
        return NvidiaVerifyResult(
            state="Verification failed",
            ok=False,
            message=f"Verification failed ({type(exc).__name__}).",
        )
    finally:
        if owns_client:
            await http.aclose()


def verify_nvidia_api_key_sync(
    api_key: str,
    *,
    base_url: str = NVIDIA_BASE_URL,
    timeout_s: float = 10.0,
) -> NvidiaVerifyResult:
    """Synchronous convenience wrapper for CLI/TUI key verification without nested loop errors."""
    ok_fmt, fmt_msg = validate_nvidia_key_format(api_key)
    if not ok_fmt:
        return NvidiaVerifyResult(state="Invalid key", ok=False, message=fmt_msg)
    url = f"{base_url.rstrip('/')}/models"
    headers = {"Authorization": f"Bearer {api_key.strip()}", "Accept": "application/json"}
    try:
        with httpx.Client(timeout=timeout_s) as http:
            resp = http.get(url, headers=headers)
        if resp.status_code == 200:
            models: list[NvidiaModelEntry] = []
            try:
                payload = resp.json()
                raw_data = payload.get("data") if isinstance(payload, dict) else []
                if isinstance(raw_data, list):
                    for item in raw_data:
                        if isinstance(item, dict) and item.get("id"):
                            models.append(_classify_nvidia_model(item))
            except Exception:
                models = []
            count_msg = f"{len(models)} model(s) listed" if models else "Authenticated"
            return NvidiaVerifyResult(
                state="Connected",
                ok=True,
                message=f"Connected — {count_msg}.",
                models=models,
            )
        if resp.status_code == 401:
            return NvidiaVerifyResult(
                state="Invalid key",
                ok=False,
                message="Invalid key (HTTP 401). Confirm it is an NVIDIA Endpoints API key.",
            )
        if resp.status_code == 403:
            return NvidiaVerifyResult(
                state="Access denied",
                ok=False,
                message="Access denied (HTTP 403). Check account permissions on build.nvidia.com.",
            )
        if resp.status_code == 429:
            return NvidiaVerifyResult(
                state="Rate limited",
                ok=False,
                message="Rate limited (HTTP 429). Wait briefly and try again.",
            )
        return NvidiaVerifyResult(
            state="Verification failed",
            ok=False,
            message=f"Verification failed (HTTP {resp.status_code}).",
        )
    except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError, httpx.RequestError):
        return NvidiaVerifyResult(
            state="Network error",
            ok=False,
            message="Network error reaching integrate.api.nvidia.com.",
        )
    except Exception as exc:
        return NvidiaVerifyResult(
            state="Verification failed",
            ok=False,
            message=f"Verification failed ({type(exc).__name__}).",
        )
