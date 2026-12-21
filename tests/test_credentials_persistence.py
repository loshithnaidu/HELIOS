"""Tests for persistent provider authentication (Windows Credential Manager wrapper with mocked backend)."""

from __future__ import annotations

import os
from io import StringIO
from pathlib import Path

import httpx
import pytest
from rich.console import Console

from agent_cli.core.credentials import CredentialStore
from agent_cli.core.loop import AgentLoop
from agent_cli.core.providers import ProviderConfigStore, ProviderRegistry
from agent_cli.core.router import ModelRouter, ModelSpec, ProviderKind, TaskRole
from agent_cli.tui.app import HeliosTUIApp
from agent_cli.tui.popups import ConnectKeyState, ProviderManagerState
from agent_cli.tui.renderer import render_tui_v2


class _FakeCredBackend:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, target_name: str) -> str | None:
        return self.data.get(target_name)

    def set(self, target_name: str, secret: str) -> None:
        self.data[target_name] = secret

    def delete(self, target_name: str) -> bool:
        return self.data.pop(target_name, None) is not None


def test_credential_store_save_restore_respects_existing_env_and_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _FakeCredBackend()
    store = CredentialStore(backend=backend)
    assert store.save_key("NVIDIA_API_KEY", "nvapi-saved-123") is True
    assert store.load_key("NVIDIA_API_KEY") == "nvapi-saved-123"

    # Restores into env when missing
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    restored = store.restore_into_env(ProviderRegistry())
    assert "nvidia" in restored
    assert os.environ.get("NVIDIA_API_KEY") == "nvapi-saved-123"

    # Does NOT override an explicitly set shell env var
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-shell-override")
    store.restore_into_env(ProviderRegistry())
    assert os.environ.get("NVIDIA_API_KEY") == "nvapi-shell-override"

    # Delete removes from backend
    assert store.delete_key("NVIDIA_API_KEY") is True
    assert store.load_key("NVIDIA_API_KEY") is None


def test_tui_remember_key_session_only_masking_and_disconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    backend = _FakeCredBackend()
    cstore = CredentialStore(backend=backend)

    spec = ModelSpec(provider=ProviderKind.OPENAI_COMPAT, model="mock", base_url="https://mock.local/v1")
    router = ModelRouter(routes={r: spec for r in TaskRole}, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    loop = AgentLoop(router=router, workspace_root=tmp_path)
    app = HeliosTUIApp(
        loop=loop,
        console=Console(file=StringIO(), width=120),
        provider_config_store=ProviderConfigStore(tmp_path / "providers.json"),
        credential_store=cstore,
    )

    # 1. Remember key (default ON) persists and masks secret
    secret = "nvapi-secret-99999"
    app.state.connect_key = ConnectKeyState(
        provider_id="nvidia",
        provider_name="NVIDIA NIM",
        model_id="nvidia/nemotron-3.5-lightning-30b-a3b",
        api_key_env="NVIDIA_API_KEY",
        signup_url="https://build.nvidia.com/",
    )
    app.state.active_popup = "connect_key"
    for ch in secret:
        app.handle_key(ch)
    buf = StringIO()
    Console(file=buf, width=100).print(render_tui_v2(app.state, width=100, height=30))
    rendered = buf.getvalue()
    assert secret not in rendered
    assert "Remember this key" in rendered
    app.handle_key("ENTER")
    assert cstore.load_key("NVIDIA_API_KEY") == secret
    assert os.environ.get("NVIDIA_API_KEY") == secret

    # 2. Disconnect removes saved credential and clears env var
    app.state.provider_manager = ProviderManagerState.from_registry(ProviderRegistry())
    app.state.active_popup = "providers"
    nv_idx = next(i for i, it in enumerate(app.state.provider_manager.items) if it.provider_id == "nvidia")
    app.state.provider_manager.selected_idx = nv_idx
    app.handle_key("D")
    assert cstore.load_key("NVIDIA_API_KEY") is None
    assert "NVIDIA_API_KEY" not in os.environ

    # 3. Session-only (TAB toggles Remember OFF) does NOT persist
    app.state.connect_key = ConnectKeyState(
        provider_id="nvidia",
        provider_name="NVIDIA NIM",
        model_id="nvidia/nemotron-3.5-lightning-30b-a3b",
        api_key_env="NVIDIA_API_KEY",
        signup_url="https://build.nvidia.com/",
    )
    app.state.active_popup = "connect_key"
    app.handle_key("TAB")
    assert app.state.connect_key.remember_key is False
    for ch in "nvapi-temp-only":
        app.handle_key(ch)
    app.handle_key("ENTER")
    assert os.environ.get("NVIDIA_API_KEY") == "nvapi-temp-only"
    assert cstore.load_key("NVIDIA_API_KEY") is None
