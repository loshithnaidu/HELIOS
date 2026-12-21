"""Tests for NVIDIA NIM first-launch welcome popup, onboarding, masking, and verification."""

from __future__ import annotations

import io
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from rich.console import Console

from agent_cli.core.credentials import CredentialStore
from agent_cli.core.loop import AgentLoop
from agent_cli.core.nvidia_onboarding import (
    NVIDIA_API_KEY_ENV,
    NVIDIA_API_KEY_URL,
    NVIDIA_DISCLAIMER,
    NVIDIA_EXPLORE_URL,
    NvidiaModelEntry,
    NvidiaOnboardingStore,
    NvidiaVerifyResult,
    validate_nvidia_key_format,
    verify_nvidia_api_key,
)
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.tui.app import HeliosTUIApp
from agent_cli.tui.renderer import render_tui_v2


class _MemoryBackend:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, target_name: str) -> str | None:
        return self.data.get(target_name)

    def set(self, target_name: str, secret: str) -> None:
        self.data[target_name] = secret

    def delete(self, target_name: str) -> bool:
        return self.data.pop(target_name, None) is not None


def _make_app(
    tmp_path: Path,
    *,
    onboarding_store: NvidiaOnboardingStore | None = None,
    credential_store: CredentialStore | None = None,
    nvidia_verifier=None,
) -> HeliosTUIApp:
    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock", base_url="https://mock.local/v1")
    router = ModelRouter(
        routes={r: spec for r in TaskRole},
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
    )
    loop = AgentLoop(workspace_root=tmp_path, router=router)
    console = Console(file=io.StringIO(), width=140, height=36, force_terminal=True)
    return HeliosTUIApp(
        loop=loop,
        console=console,
        onboarding_store=onboarding_store or NvidiaOnboardingStore(tmp_path / "onboarding.json"),
        credential_store=credential_store or CredentialStore(backend=_MemoryBackend()),
        nvidia_verifier=nvidia_verifier,
    )


def _render_str(app: HeliosTUIApp, width: int = 140, height: int = 36) -> str:
    buf = io.StringIO()
    con = Console(file=buf, width=width, height=height, force_terminal=False)
    con.print(render_tui_v2(app.state, width=width, height=height))
    return buf.getvalue()


def test_first_launch_welcome_and_dismissal_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NVIDIA_API_KEY_ENV, raising=False)
    store = NvidiaOnboardingStore(tmp_path / "onboarding.json")
    app = _make_app(tmp_path, onboarding_store=store)

    assert app.maybe_show_nvidia_welcome() is True
    assert app.state.active_popup == "nvidia_welcome"

    rendered = _render_str(app, 140, 36)
    assert "Welcome to HELIOS" in rendered
    assert "Get Free AI API Access with NVIDIA NIM" in rendered
    assert "Free Endpoint" in rendered
    assert "Get My Free NVIDIA API Key" in rendered
    assert "Explore Free Models" in rendered
    assert "Setup Later" in rendered
    assert "Don't Show Again" in rendered
    assert NVIDIA_DISCLAIMER[:40] in rendered

    # Responsive rendering on narrow terminal
    narrow = _render_str(app, 74, 28)
    assert "Welcome to HELIOS" in narrow

    # Select "Don't Show Again" (index 4)
    app.handle_key("DOWN")
    app.handle_key("DOWN")
    app.handle_key("DOWN")
    app.handle_key("DOWN")
    app.handle_key("ENTER")
    assert app.state.active_popup == "none"
    assert store.is_dismissed is True

    # Subsequent launch does NOT re-show popup
    app2 = _make_app(tmp_path, onboarding_store=store)
    assert app2.maybe_show_nvidia_welcome() is False
    assert app2.state.active_popup == "none"


def test_reopen_with_nvidia_and_browser_actions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NVIDIA_API_KEY_ENV, raising=False)
    store = NvidiaOnboardingStore(tmp_path / "onboarding.json")
    store.mark_dismissed("later")
    app = _make_app(tmp_path, onboarding_store=store)

    opened: list[str] = []
    with patch("agent_cli.tui.app.webbrowser.open", side_effect=lambda u: opened.append(u)):
        app._submit_user_text("/nvidia")
        assert app.state.active_popup == "nvidia_welcome"

        # Primary action: Get My Free NVIDIA API Key
        app.handle_key("ENTER")
        assert opened[-1] == NVIDIA_API_KEY_URL
        assert app.state.nvidia_welcome.show_guide is True
        guide_txt = " ".join(_render_str(app, 120, 34).split())
        assert "not an NGC personal key" in guide_txt
        assert "1. Sign in or register with NVIDIA." in guide_txt

        # Secondary action: Explore Free Models
        app.handle_key("DOWN")
        app.handle_key("ENTER")
        assert opened[-1] == NVIDIA_EXPLORE_URL

        # Slash command /free-models
        app.handle_key("ESC")
        app._submit_user_text("/free-models")
        assert opened[-1] == NVIDIA_EXPLORE_URL


def test_api_key_masking_persistence_and_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NVIDIA_API_KEY_ENV, raising=False)
    backend = _MemoryBackend()
    cred_store = CredentialStore(backend=backend)
    fake_secret = "nvapi-SUPER-SECRET-TEST-KEY-123456"

    called_keys: list[str] = []

    def _ok_verifier(key: str) -> NvidiaVerifyResult:
        called_keys.append(key)
        return NvidiaVerifyResult(
            state="Connected",
            ok=True,
            message="Connected — 2 model(s) listed.",
            models=[
                NvidiaModelEntry(id="nvidia/nemotron-3", access_label="Free Endpoint"),
                NvidiaModelEntry(id="meta/llama-local", access_label="Downloadable Free Endpoint"),
            ],
        )

    app = _make_app(tmp_path, credential_store=cred_store, nvidia_verifier=_ok_verifier)
    app.open_nvidia_connect_key()
    assert app.state.active_popup == "connect_key"

    for ch in fake_secret:
        app.handle_key(ch)

    rendered = _render_str(app, 120, 34)
    assert fake_secret not in rendered
    assert "*" * len(fake_secret) in rendered
    assert "not an NGC personal key" in rendered

    # Save & verify
    app.handle_key("ENTER")
    assert called_keys == [fake_secret]
    assert backend.get(f"HELIOS:{NVIDIA_API_KEY_ENV}") == fake_secret
    assert os.environ.get(NVIDIA_API_KEY_ENV) == fake_secret
    assert app.state.active_popup == "none"
    assert app.state.connect_key.key_input == ""
    assert "Connected" in app.state.turns[-1].content
    assert fake_secret not in app.state.turns[-1].content


def test_invalid_key_format_and_ngc_warning(tmp_path: Path) -> None:
    ok, msg = validate_nvidia_key_format("ngc-abc1234567890123")
    assert ok is False
    assert "NGC personal key" in msg

    ok2, msg2 = validate_nvidia_key_format("short")
    assert ok2 is False
    assert "too short" in msg2

    ok3, _ = validate_nvidia_key_format("nvapi-valid-looking-key-12345")
    assert ok3 is True


@pytest.mark.asyncio
async def test_verify_nvidia_api_key_http_states() -> None:
    def _make_client(status: int, json_body: dict | None = None, exc: Exception | None = None) -> httpx.AsyncClient:
        def handler(request: httpx.Request) -> httpx.Response:
            if exc is not None:
                raise exc
            return httpx.Response(status, json=json_body or {})

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    secret = "nvapi-mock-test-key-0123456789"
    res_ok = await verify_nvidia_api_key(
        secret,
        client=_make_client(
            200,
            {
                "data": [
                    {"id": "nvidia/a", "free_endpoint": True},
                    {"id": "nvidia/b", "label": "Downloadable Free Endpoint"},
                    {"id": "nvidia/c"},
                ]
            },
        ),
    )
    assert res_ok.state == "Connected"
    assert res_ok.ok is True
    assert [m.access_label for m in res_ok.models] == [
        "Free Endpoint",
        "Downloadable Free Endpoint",
        "Other endpoint",
    ]

    assert (await verify_nvidia_api_key(secret, client=_make_client(401))).state == "Invalid key"
    assert (await verify_nvidia_api_key(secret, client=_make_client(403))).state == "Access denied"
    assert (await verify_nvidia_api_key(secret, client=_make_client(429))).state == "Rate limited"
    assert (await verify_nvidia_api_key(secret, client=_make_client(500))).state == "Verification failed"
    assert (
        await verify_nvidia_api_key(
            secret,
            client=_make_client(0, exc=httpx.ConnectError("offline")),
        )
    ).state == "Network error"


def test_welcome_popup_focus_isolation_preserves_draft_and_scroll(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NVIDIA_API_KEY_ENV, raising=False)
    app = _make_app(tmp_path)
    app.state.composer.set_text("unfinished draft text")
    app.state.scroll_offset = 5
    app.state.last_max_scroll = 20

    app.open_nvidia_welcome()
    for key in ("UP", "DOWN", "PGUP", "PGDN", "x", "y", "BACKSPACE"):
        app.handle_key(key)

    assert app.state.composer.text == "unfinished draft text"
    assert app.state.scroll_offset == 5
    app.handle_key("ESC")
    assert app.state.active_popup == "none"
    assert app.state.composer.text == "unfinished draft text"
    assert app.state.scroll_offset == 5


def test_invalid_nvidia_key_not_persisted_and_esc_returns_to_welcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(NVIDIA_API_KEY_ENV, raising=False)
    backend = _MemoryBackend()
    cred_store = CredentialStore(backend=backend)

    def _bad_verifier(key: str) -> NvidiaVerifyResult:
        return NvidiaVerifyResult(state="Invalid key", ok=False, message="Invalid key (HTTP 401).")

    app = _make_app(tmp_path, credential_store=cred_store, nvidia_verifier=_bad_verifier)
    app.open_nvidia_welcome(show_guide=False)
    # Jump to "Connect API Key" (index 2)
    app.handle_key("DOWN")
    app.handle_key("DOWN")
    app.handle_key("ENTER")
    assert app.state.active_popup == "connect_key"

    # ESC returns to nvidia_welcome even when show_guide is False
    app.handle_key("ESC")
    assert app.state.active_popup == "nvidia_welcome"

    # Reopen and enter invalid key -> rejected BEFORE saving
    app.handle_key("ENTER")
    for ch in "nvapi-invalid-key-123456":
        app.handle_key(ch)
    app.handle_key("ENTER")
    assert app.state.active_popup == "connect_key"
    assert app.state.connect_key.key_input == ""
    assert app.state.connect_key.verification_status == "Invalid key"
    assert backend.get(f"HELIOS:{NVIDIA_API_KEY_ENV}") is None
    assert not os.environ.get(NVIDIA_API_KEY_ENV)


def test_network_error_does_not_claim_connected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NVIDIA_API_KEY_ENV, raising=False)
    backend = _MemoryBackend()
    cred_store = CredentialStore(backend=backend)

    def _net_verifier(key: str) -> NvidiaVerifyResult:
        return NvidiaVerifyResult(state="Network error", ok=False, message="Offline.")

    app = _make_app(tmp_path, credential_store=cred_store, nvidia_verifier=_net_verifier)
    app.open_nvidia_connect_key()
    for ch in "nvapi-offline-key-123456":
        app.handle_key(ch)
    app.handle_key("ENTER")
    assert app.state.active_popup == "none"
    last = app.state.turns[-1].content
    assert "Saved credentials" in last
    assert "Connected " not in last
    assert "Network error" in last
