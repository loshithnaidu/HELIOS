"""Universal provider registry, capability matrix, dynamic discovery, and local model cache."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

AdapterKind = Literal[
    "openai_compat",
    "anthropic",
    "gemini",
    "ollama",
    "cohere",
    "bedrock",
    "vertex",
    "cloudflare",
]


@dataclass(frozen=True)
class ProviderCapabilities:
    """Explicit per-provider capability flags (never assume all providers support everything)."""

    streaming: bool = True
    tool_calling: bool = True
    structured_outputs: bool = False
    reasoning: bool = False
    multimodal: bool = False
    supports_discovery: bool = True


@dataclass(frozen=True)
class ProviderDefinition:
    """Metadata and authentication/endpoint configuration for a supported provider."""

    id: str
    name: str
    adapter: AdapterKind
    default_base_url: str
    api_key_env: str | None
    is_local: bool = False
    default_context_window: int = 128_000
    capabilities: ProviderCapabilities = field(default_factory=ProviderCapabilities)
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "
    requires_api_key: bool = True
    free_tier_available: bool = False
    signup_url: str = ""

    def is_configured(self) -> bool:
        if self.is_local or not self.requires_api_key or not self.api_key_env:
            return True
        return bool(os.environ.get(self.api_key_env, "").strip())


@dataclass(frozen=True)
class DiscoveredModel:
    """Normalized model entry from dynamic discovery, cache, or manual override."""

    id: str
    provider_id: str
    context_window: int = 128_000
    is_local: bool = False
    supports_tools: bool = True
    supports_reasoning: bool = False
    supports_multimodal: bool = False
    supports_structured: bool = False
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    source: Literal["discovered", "cache", "manual"] = "discovered"


@dataclass(frozen=True)
class ProviderHealth:
    """Result of a provider connectivity/auth health check."""

    provider_id: str
    ok: bool
    latency_ms: int
    message: str


_BUILTIN_PROVIDERS: tuple[ProviderDefinition, ...] = (
    ProviderDefinition(
        id="gemini",
        name="Google Gemini",
        adapter="gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key_env="GEMINI_API_KEY",
        default_context_window=1_000_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
        free_tier_available=True,
        signup_url="https://aistudio.google.com/apikey",
    ),
    ProviderDefinition(
        id="openai",
        name="OpenAI",
        adapter="openai_compat",
        default_base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
    ),
    ProviderDefinition(
        id="anthropic",
        name="Anthropic",
        adapter="anthropic",
        default_base_url="https://api.anthropic.com",
        api_key_env="ANTHROPIC_API_KEY",
        default_context_window=200_000,
        capabilities=ProviderCapabilities(True, True, False, True, True, True),
        auth_header="x-api-key",
        auth_prefix="",
    ),
    ProviderDefinition(
        id="deepseek",
        name="DeepSeek",
        adapter="openai_compat",
        default_base_url="https://api.deepseek.com/v1",
        api_key_env="DEEPSEEK_API_KEY",
        default_context_window=64_000,
        capabilities=ProviderCapabilities(True, True, True, True, False, True),
    ),
    ProviderDefinition(
        id="mistral",
        name="Mistral",
        adapter="openai_compat",
        default_base_url="https://api.mistral.ai/v1",
        api_key_env="MISTRAL_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
        free_tier_available=True,
        signup_url="https://console.mistral.ai/api-keys/",
    ),
    ProviderDefinition(
        id="xai",
        name="xAI",
        adapter="openai_compat",
        default_base_url="https://api.x.ai/v1",
        api_key_env="XAI_API_KEY",
        default_context_window=131_072,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
    ),
    ProviderDefinition(
        id="nvidia",
        name="NVIDIA NIM",
        adapter="openai_compat",
        default_base_url="https://integrate.api.nvidia.com/v1",
        api_key_env="NVIDIA_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, False, False, True),
        free_tier_available=True,
        signup_url="https://build.nvidia.com/",
    ),
    ProviderDefinition(
        id="groq",
        name="Groq",
        adapter="openai_compat",
        default_base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
        free_tier_available=True,
        signup_url="https://console.groq.com/keys",
    ),
    ProviderDefinition(
        id="cohere",
        name="Cohere",
        adapter="openai_compat",
        default_base_url="https://api.cohere.ai/compatibility/v1",
        api_key_env="COHERE_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, False, True),
        free_tier_available=True,
        signup_url="https://dashboard.cohere.com/api-keys",
    ),
    ProviderDefinition(
        id="openrouter",
        name="OpenRouter",
        adapter="openai_compat",
        default_base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_context_window=200_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
        free_tier_available=True,
        signup_url="https://openrouter.ai/keys",
    ),
    ProviderDefinition(
        id="opencode",
        name="OpenCode Zen",
        adapter="openai_compat",
        default_base_url="https://opencode.ai/zen/v1",
        api_key_env="OPENCODE_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, False, True),
        free_tier_available=True,
        signup_url="https://opencode.ai/",
    ),
    ProviderDefinition(
        id="kilo",
        name="Kilo Gateway",
        adapter="openai_compat",
        default_base_url="https://api.kilo.ai/api/gateway",
        api_key_env="KILO_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, False, True),
        free_tier_available=True,
        signup_url="https://kilo.ai/",
    ),
    ProviderDefinition(
        id="ovhcloud",
        name="OVHcloud AI Endpoints",
        adapter="openai_compat",
        default_base_url="https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
        api_key_env="OVHCLOUD_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, False, False, True),
        requires_api_key=False,
        free_tier_available=True,
    ),
    ProviderDefinition(
        id="pollinations",
        name="Pollinations AI",
        adapter="openai_compat",
        default_base_url="https://gen.pollinations.ai/v1",
        api_key_env="POLLINATIONS_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, False, False, False, True),
        requires_api_key=True,
        free_tier_available=True,
        signup_url="https://enter.pollinations.ai",
    ),
    ProviderDefinition(
        id="together",
        name="Together AI",
        adapter="openai_compat",
        default_base_url="https://api.together.xyz/v1",
        api_key_env="TOGETHER_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
    ),
    ProviderDefinition(
        id="fireworks",
        name="Fireworks AI",
        adapter="openai_compat",
        default_base_url="https://api.fireworks.ai/inference/v1",
        api_key_env="FIREWORKS_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
    ),
    ProviderDefinition(
        id="cerebras",
        name="Cerebras",
        adapter="openai_compat",
        default_base_url="https://api.cerebras.ai/v1",
        api_key_env="CEREBRAS_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, False, True),
        free_tier_available=True,
        signup_url="https://cloud.cerebras.ai/",
    ),
    ProviderDefinition(
        id="sambanova",
        name="SambaNova",
        adapter="openai_compat",
        default_base_url="https://api.sambanova.ai/v1",
        api_key_env="SAMBANOVA_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, False, False, False, True),
        free_tier_available=True,
        signup_url="https://cloud.sambanova.ai/",
    ),
    ProviderDefinition(
        id="huggingface",
        name="Hugging Face",
        adapter="openai_compat",
        default_base_url="https://router.huggingface.co/v1",
        api_key_env="HF_TOKEN",
        default_context_window=32_768,
        capabilities=ProviderCapabilities(True, True, False, False, False, True),
        free_tier_available=True,
        signup_url="https://huggingface.co/settings/tokens",
    ),
    ProviderDefinition(
        id="nebius",
        name="Nebius",
        adapter="openai_compat",
        default_base_url="https://api.studio.nebius.com/v1",
        api_key_env="NEBIUS_API_KEY",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, False, True),
    ),
    ProviderDefinition(
        id="github_models",
        name="GitHub Models",
        adapter="openai_compat",
        default_base_url="https://models.inference.ai.azure.com",
        api_key_env="GITHUB_TOKEN",
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, False),
        free_tier_available=True,
        signup_url="https://github.com/settings/tokens",
    ),
    ProviderDefinition(
        id="bedrock",
        name="AWS Bedrock",
        adapter="bedrock",
        default_base_url="https://bedrock-runtime.us-east-1.amazonaws.com",
        api_key_env="AWS_BEARER_TOKEN_BEDROCK",
        default_context_window=200_000,
        capabilities=ProviderCapabilities(True, True, False, True, True, False),
    ),
    ProviderDefinition(
        id="vertex",
        name="Google Vertex AI",
        adapter="vertex",
        default_base_url="https://us-central1-aiplatform.googleapis.com/v1",
        api_key_env="GOOGLE_VERTEX_API_KEY",
        default_context_window=1_000_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, False),
    ),
    ProviderDefinition(
        id="cloudflare",
        name="Cloudflare Workers AI",
        adapter="openai_compat",
        default_base_url="https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        api_key_env="CLOUDFLARE_API_TOKEN",
        default_context_window=32_768,
        capabilities=ProviderCapabilities(True, True, True, False, False, True),
        free_tier_available=True,
        signup_url="https://dash.cloudflare.com/profile/api-tokens",
    ),
    ProviderDefinition(
        id="vercel_gateway",
        name="Vercel AI Gateway",
        adapter="openai_compat",
        default_base_url="https://ai-gateway.vercel.sh/v1",
        api_key_env="AI_GATEWAY_API_KEY",
        default_context_window=200_000,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
    ),
    ProviderDefinition(
        id="ollama",
        name="Ollama (Local)",
        adapter="ollama",
        default_base_url="http://localhost:11434",
        api_key_env=None,
        is_local=True,
        default_context_window=32_768,
        capabilities=ProviderCapabilities(True, True, True, True, True, True),
    ),
    ProviderDefinition(
        id="lmstudio",
        name="LM Studio (Local)",
        adapter="openai_compat",
        default_base_url="http://localhost:1234/v1",
        api_key_env=None,
        is_local=True,
        default_context_window=32_768,
        capabilities=ProviderCapabilities(True, True, True, True, False, True),
    ),
    ProviderDefinition(
        id="llamacpp",
        name="llama.cpp (Local)",
        adapter="openai_compat",
        default_base_url="http://localhost:8080/v1",
        api_key_env=None,
        is_local=True,
        default_context_window=32_768,
        capabilities=ProviderCapabilities(True, True, True, False, False, True),
    ),
    ProviderDefinition(
        id="vllm",
        name="vLLM (Local)",
        adapter="openai_compat",
        default_base_url="http://localhost:8000/v1",
        api_key_env=None,
        is_local=True,
        default_context_window=65_536,
        capabilities=ProviderCapabilities(True, True, True, True, False, True),
    ),
    ProviderDefinition(
        id="localai",
        name="LocalAI (Local)",
        adapter="openai_compat",
        default_base_url="http://localhost:8080/v1",
        api_key_env=None,
        is_local=True,
        default_context_window=32_768,
        capabilities=ProviderCapabilities(True, True, False, False, False, True),
    ),
    ProviderDefinition(
        id="custom",
        name="Custom OpenAI-Compatible",
        adapter="openai_compat",
        default_base_url="http://localhost:8000/v1",
        api_key_env="OPENAI_API_KEY",
        is_local=False,
        default_context_window=128_000,
        capabilities=ProviderCapabilities(True, True, False, False, False, True),
    ),
)


class ProviderRegistry:
    """Registry of built-in + custom providers with dynamic discovery and local model cache."""

    def __init__(
        self,
        *,
        cache_path: str | Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._providers: dict[str, ProviderDefinition] = {p.id: p for p in _BUILTIN_PROVIDERS}
        self._base_url_overrides: dict[str, str] = {}
        self._manual_models: dict[str, list[DiscoveredModel]] = {}
        self._verified_local_models: dict[str, set[str]] = {}
        self._transport = transport
        self.cache_path = (
            Path(cache_path).resolve()
            if cache_path
            else Path.cwd().resolve() / ".agent" / "models_cache.json"
        )

    def list_providers(self) -> list[ProviderDefinition]:
        return list(self._providers.values())

    def get(self, provider_id: str) -> ProviderDefinition:
        key = provider_id.lower()
        if key not in self._providers:
            raise KeyError(f"Unknown provider: '{provider_id}'")
        return self._providers[key]

    def register_provider(self, definition: ProviderDefinition) -> None:
        self._providers[definition.id.lower()] = definition

    def set_base_url(self, provider_id: str, base_url: str) -> None:
        self.get(provider_id)
        self._base_url_overrides[provider_id.lower()] = base_url.rstrip("/")

    def resolve_base_url(self, provider_id: str) -> str:
        prov = self.get(provider_id)
        url = self._base_url_overrides.get(prov.id, prov.default_base_url).rstrip("/")
        if "{account_id}" in url:
            acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
            if not acct:
                raise ValueError(
                    "Cloudflare Workers AI requires CLOUDFLARE_ACCOUNT_ID to be set in environment."
                )
            url = url.replace("{account_id}", acct)
        return url

    def register_manual_model(self, model: DiscoveredModel) -> None:
        """Allow manual model registration when dynamic discovery is unavailable."""
        key = model.provider_id.lower()
        items = self._manual_models.setdefault(key, [])
        items[:] = [m for m in items if m.id != model.id]
        items.append(model)
        if model.is_local:
            self._verified_local_models.setdefault(key, set()).add(model.id)

    def is_local_model_installed(self, provider_id: str, model_id: str) -> bool:
        return model_id in self._verified_local_models.get(provider_id.lower(), set())

    def _load_cache(self) -> dict[str, list[dict[str, Any]]]:
        if not self.cache_path.is_file():
            return {}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_cache(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def get_cached_models(self, provider_id: str) -> list[DiscoveredModel]:
        key = provider_id.lower()
        manual = list(self._manual_models.get(key, []))
        raw = self._load_cache().get(key, [])
        cached = [DiscoveredModel(**{**item, "source": "cache"}) for item in raw]
        seen = {m.id for m in manual}
        return manual + [m for m in cached if m.id not in seen]

    def _auth_headers(self, prov: ProviderDefinition) -> dict[str, str]:
        headers: dict[str, str] = {}
        if prov.api_key_env:
            key = os.environ.get(prov.api_key_env, "").strip()
            if key:
                headers[prov.auth_header] = f"{prov.auth_prefix}{key}"
        if prov.adapter == "anthropic":
            headers["anthropic-version"] = "2023-06-01"
        return headers

    async def discover_models(
        self,
        provider_id: str,
        *,
        timeout_seconds: float = 10.0,
    ) -> list[DiscoveredModel]:
        """Query the provider's model listing endpoint and update local cache."""
        prov = self.get(provider_id)
        base = self.resolve_base_url(prov.id)

        if not prov.capabilities.supports_discovery:
            return self.get_cached_models(prov.id)

        headers = self._auth_headers(prov)
        discovered: list[DiscoveredModel] = []

        async with httpx.AsyncClient(timeout=timeout_seconds, transport=self._transport) as client:
            if prov.adapter == "ollama":
                resp = await client.get(f"{base}/api/tags")
                resp.raise_for_status()
                for item in resp.json().get("models") or []:
                    discovered.append(
                        DiscoveredModel(
                            id=item["name"],
                            provider_id=prov.id,
                            context_window=prov.default_context_window,
                            is_local=True,
                            supports_tools=prov.capabilities.tool_calling,
                            supports_reasoning=prov.capabilities.reasoning,
                            supports_multimodal=prov.capabilities.multimodal,
                            supports_structured=prov.capabilities.structured_outputs,
                            source="discovered",
                        )
                    )
            elif prov.adapter == "gemini":
                api_key = os.environ.get(prov.api_key_env or "", "").strip()
                url = f"{base}/models?key={api_key}" if api_key else f"{base}/models"
                resp = await client.get(url)
                resp.raise_for_status()
                for item in resp.json().get("models") or []:
                    raw_name = str(item.get("name", ""))
                    model_id = raw_name.split("/")[-1]
                    if model_id:
                        discovered.append(
                            DiscoveredModel(
                                id=model_id,
                                provider_id=prov.id,
                                context_window=int(item.get("inputTokenLimit") or prov.default_context_window),
                                is_local=False,
                                supports_tools=True,
                                supports_reasoning=True,
                                supports_multimodal=True,
                                supports_structured=True,
                                source="discovered",
                            )
                        )
            else:
                resp = await client.get(f"{base}/models", headers=headers)
                resp.raise_for_status()
                payload = resp.json()
                raw_items = payload if isinstance(payload, list) else (payload.get("data") or [])
                for item in raw_items:
                    if isinstance(item, str):
                        model_id = item
                        ctx = prov.default_context_window
                    elif isinstance(item, dict):
                        model_id = item.get("id") or item.get("name")
                        ctx = int(item.get("context_length") or item.get("max_input_tokens") or prov.default_context_window)
                    else:
                        continue
                    if model_id:
                        discovered.append(
                            DiscoveredModel(
                                id=str(model_id),
                                provider_id=prov.id,
                                context_window=ctx,
                                is_local=prov.is_local,
                                supports_tools=prov.capabilities.tool_calling,
                                supports_reasoning=prov.capabilities.reasoning,
                                supports_multimodal=prov.capabilities.multimodal,
                                supports_structured=prov.capabilities.structured_outputs,
                                source="discovered",
                            )
                        )

        cache = self._load_cache()
        cache[prov.id] = [asdict(m) for m in discovered]
        self._save_cache(cache)

        if prov.is_local:
            self._verified_local_models[prov.id] = {m.id for m in discovered} | {
                m.id for m in self._manual_models.get(prov.id, [])
            }

        manual = self._manual_models.get(prov.id, [])
        seen = {m.id for m in manual}
        return list(manual) + [m for m in discovered if m.id not in seen]

    async def discover_free_models(
        self,
        *,
        timeout_seconds: float = 2.5,
    ) -> dict[str, list[DiscoveredModel]]:
        """Probe keyless free providers, running local providers, and configured free-tier providers."""
        results: dict[str, list[DiscoveredModel]] = {}
        targets = [
            p.id
            for p in self._providers.values()
            if p.capabilities.supports_discovery
            and (p.is_local or not p.requires_api_key or (p.free_tier_available and p.is_configured()))
        ]
        for pid in targets:
            try:
                models = await self.discover_models(pid, timeout_seconds=timeout_seconds)
                if models:
                    results[pid] = models
            except Exception:
                continue
        return results

    async def health_check(
        self,
        provider_id: str,
        *,
        timeout_seconds: float = 5.0,
    ) -> ProviderHealth:
        """Check provider configuration and endpoint reachability."""
        prov = self.get(provider_id)
        if not prov.is_configured():
            return ProviderHealth(
                provider_id=prov.id,
                ok=False,
                latency_ms=0,
                message=f"Missing API key environment variable: {prov.api_key_env}",
            )
        started = time.monotonic()
        try:
            models = await self.discover_models(prov.id, timeout_seconds=timeout_seconds)
            ms = int((time.monotonic() - started) * 1000)
            return ProviderHealth(
                provider_id=prov.id,
                ok=True,
                latency_ms=ms,
                message=f"OK ({len(models)} model(s) available)",
            )
        except Exception as exc:
            ms = int((time.monotonic() - started) * 1000)
            # Never leak API keys in query params or headers
            msg = str(exc)
            if prov.api_key_env:
                secret = os.environ.get(prov.api_key_env, "").strip()
                if secret:
                    msg = msg.replace(secret, "***")
            return ProviderHealth(
                provider_id=prov.id,
                ok=False,
                latency_ms=ms,
                message=f"Health check failed: {msg}",
            )


class ProviderConfigStore:
    """Persists active provider, custom base URLs, and per-role model selections."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (
            Path(path).resolve()
            if path
            else Path.home() / ".helios" / "providers.json"
        )

    def load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"active_provider": "openai", "roles": {}, "base_urls": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {
                "active_provider": data.get("active_provider", "openai"),
                "roles": data.get("roles") or {},
                "base_urls": data.get("base_urls") or {},
            }
        except Exception:
            return {"active_provider": "openai", "roles": {}, "base_urls": {}}

    def save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def set_provider(self, provider_id: str, *, base_url: str | None = None) -> dict[str, Any]:
        data = self.load()
        data["active_provider"] = provider_id.lower()
        if base_url:
            data["base_urls"][provider_id.lower()] = base_url.rstrip("/")
        self.save(data)
        return data

    def set_role_model(self, role: str, provider_id: str, model_id: str) -> dict[str, Any]:
        data = self.load()
        data["roles"][role.lower()] = {"provider": provider_id.lower(), "model": model_id}
        self.save(data)
        return data
