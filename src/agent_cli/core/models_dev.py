"""Models.dev open-source model catalog service with local caching, strict pricing checks, and provider mapping."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from agent_cli.core.providers import DiscoveredModel, ProviderRegistry

DEFAULT_CATALOG_URLS: tuple[str, ...] = (
    "https://models.dev/api.json",
    "https://models.dev/models.json",
    "https://models.dev/catalog.json",
)

# Map models.dev provider keys -> HELIOS ProviderRegistry IDs
_MODELS_DEV_PROVIDER_MAP: dict[str, str] = {
    "google": "gemini",
    "google-vertex": "vertex",
    "amazon-bedrock": "bedrock",
    "openai": "openai",
    "anthropic": "anthropic",
    "deepseek": "deepseek",
    "mistral": "mistral",
    "xai": "xai",
    "nvidia": "nvidia",
    "groq": "groq",
    "cohere": "cohere",
    "openrouter": "openrouter",
    "opencode": "opencode",
    "kilo": "kilo",
    "kilocode": "kilo",
    "ovhcloud": "ovhcloud",
    "togetherai": "together",
    "together": "together",
    "fireworks-ai": "fireworks",
    "fireworks": "fireworks",
    "cerebras": "cerebras",
    "sambanova": "sambanova",
    "huggingface": "huggingface",
    "nebius": "nebius",
    "github-models": "github_models",
    "cloudflare-workers-ai": "cloudflare",
    "vercel": "vercel_gateway",
    "ollama": "ollama",
    "lmstudio": "lmstudio",
    "llama-cpp": "llamacpp",
    "vllm": "vllm",
    "localai": "localai",
}


class ModelsDevError(RuntimeError):
    """Raised when the Models.dev catalog cannot be fetched and no valid cache is available."""


@dataclass(frozen=True)
class CatalogModel:
    """Normalized model metadata entry from Models.dev."""

    id: str
    name: str
    catalog_provider_id: str
    helios_provider_id: str | None
    adapter_supported: bool
    is_local: bool
    context_window: int
    max_output_tokens: int | None
    tool_calling: bool
    reasoning: bool
    multimodal: bool
    pricing_known: bool
    input_cost_per_1m: float | None
    output_cost_per_1m: float | None
    free_tier_eligible: Literal["unknown", "verified", "ineligible"] = "unknown"
    modalities_input: list[str] = field(default_factory=list)

    @property
    def is_free(self) -> bool:
        """Return True ONLY when pricing is explicitly known to be $0.00 in and out."""
        return (
            self.pricing_known
            and self.input_cost_per_1m == 0.0
            and self.output_cost_per_1m == 0.0
        )

    def pricing_label(self) -> str:
        if not self.pricing_known:
            return "UNKNOWN"
        if self.is_free:
            return "FREE ($0.00)"
        return f"${self.input_cost_per_1m:.2f}/${self.output_cost_per_1m:.2f} per 1M"


@dataclass(frozen=True)
class CatalogProvider:
    """Normalized provider summary from Models.dev."""

    catalog_id: str
    name: str
    helios_provider_id: str | None
    adapter_supported: bool
    model_count: int


def map_provider_id(catalog_provider_id: str, registry: ProviderRegistry) -> tuple[str | None, bool]:
    """Map a Models.dev provider ID to a HELIOS provider ID and whether its adapter is supported."""
    key = catalog_provider_id.lower()
    mapped = _MODELS_DEV_PROVIDER_MAP.get(key, key)
    try:
        registry.get(mapped)
        return mapped, True
    except KeyError:
        return None, False


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
        return num if num >= 0.0 else None
    except (TypeError, ValueError):
        return None


def _parse_catalog_payload(
    raw: Any,
    registry: ProviderRegistry,
) -> tuple[list[CatalogProvider], list[CatalogModel]]:
    """Parse Models.dev JSON (provider-keyed dict) while tolerating malformed entries."""
    if not isinstance(raw, dict):
        raise ModelsDevError("Malformed Models.dev catalog payload: expected top-level JSON object.")

    providers: list[CatalogProvider] = []
    models: list[CatalogModel] = []

    for cat_prov_id, prov_obj in raw.items():
        if not isinstance(prov_obj, dict):
            continue
        raw_models = prov_obj.get("models")
        if not isinstance(raw_models, dict):
            continue

        helios_pid, adapter_ok = map_provider_id(str(cat_prov_id), registry)
        is_local_prov = False
        if helios_pid:
            try:
                is_local_prov = registry.get(helios_pid).is_local
            except KeyError:
                is_local_prov = False

        prov_name = str(prov_obj.get("name") or cat_prov_id)
        prov_model_count = 0

        for model_key, m_obj in raw_models.items():
            if not isinstance(m_obj, dict):
                continue
            model_id = str(m_obj.get("id") or model_key).strip()
            if not model_id:
                continue

            cost = m_obj.get("cost")
            in_cost = _parse_float(cost.get("input")) if isinstance(cost, dict) else None
            out_cost = _parse_float(cost.get("output")) if isinstance(cost, dict) else None
            pricing_known = in_cost is not None and out_cost is not None

            limit = m_obj.get("limit") if isinstance(m_obj.get("limit"), dict) else {}
            ctx_raw = limit.get("context")
            out_raw = limit.get("output")
            context_window = int(ctx_raw) if isinstance(ctx_raw, (int, float)) and ctx_raw > 0 else 128_000
            max_out = int(out_raw) if isinstance(out_raw, (int, float)) and out_raw > 0 else None

            mods = m_obj.get("modalities") if isinstance(m_obj.get("modalities"), dict) else {}
            in_mods = [str(x).lower() for x in (mods.get("input") or [])] if isinstance(mods.get("input"), list) else []
            multimodal = any(m in ("image", "audio", "video", "pdf") for m in in_mods) or bool(m_obj.get("attachment"))

            models.append(
                CatalogModel(
                    id=model_id,
                    name=str(m_obj.get("name") or model_id),
                    catalog_provider_id=str(cat_prov_id),
                    helios_provider_id=helios_pid,
                    adapter_supported=adapter_ok,
                    is_local=is_local_prov,
                    context_window=context_window,
                    max_output_tokens=max_out,
                    tool_calling=bool(m_obj.get("tool_call", False)),
                    reasoning=bool(m_obj.get("reasoning", False)),
                    multimodal=multimodal,
                    pricing_known=pricing_known,
                    input_cost_per_1m=in_cost,
                    output_cost_per_1m=out_cost,
                    free_tier_eligible="unknown",
                    modalities_input=in_mods,
                )
            )
            prov_model_count += 1

        if prov_model_count > 0:
            providers.append(
                CatalogProvider(
                    catalog_id=str(cat_prov_id),
                    name=prov_name,
                    helios_provider_id=helios_pid,
                    adapter_supported=adapter_ok,
                    model_count=prov_model_count,
                )
            )

    return providers, models


class ModelsDevCatalog:
    """Service for fetching, caching, and querying the Models.dev open-source catalog."""

    def __init__(
        self,
        *,
        workspace_root: str | Path = ".",
        cache_path: str | Path | None = None,
        ttl_seconds: int = 86_400,
        urls: tuple[str, ...] = DEFAULT_CATALOG_URLS,
        registry: ProviderRegistry | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.cache_path = (
            Path(cache_path).resolve()
            if cache_path
            else self.workspace_root / ".agent" / "cache" / "models_dev.json"
        )
        self.ttl_seconds = ttl_seconds
        self.urls = urls
        self.registry = registry or ProviderRegistry()
        self._transport = transport

    def _read_cache_envelope(self) -> dict[str, Any] | None:
        if not self.cache_path.is_file():
            return None
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "payload" in data:
                return data
            return None
        except Exception:
            return None

    def _write_cache_envelope(self, url: str, payload: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "fetched_at": time.time(),
            "source_url": url,
            "payload": payload,
        }
        self.cache_path.write_text(json.dumps(envelope), encoding="utf-8")

    def is_cache_fresh(self) -> bool:
        env = self._read_cache_envelope()
        if env is None:
            return False
        fetched_at = float(env.get("fetched_at", 0.0))
        return (time.time() - fetched_at) < self.ttl_seconds

    async def load_catalog(
        self,
        *,
        force_refresh: bool = False,
        offline: bool = False,
        timeout_seconds: float = 15.0,
    ) -> tuple[list[CatalogProvider], list[CatalogModel]]:
        """Load providers and models from fresh cache or remote Models.dev endpoints."""
        envelope = self._read_cache_envelope()
        if not force_refresh and envelope is not None and (offline or self.is_cache_fresh()):
            return _parse_catalog_payload(envelope["payload"], self.registry)

        if offline:
            raise ModelsDevError(
                f"Offline mode requested and no cached catalog found at {self.cache_path}."
            )

        last_err: Exception | None = None
        async with httpx.AsyncClient(timeout=timeout_seconds, transport=self._transport) as client:
            for url in self.urls:
                try:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    payload = resp.json()
                    providers, models = _parse_catalog_payload(payload, self.registry)
                    self._write_cache_envelope(url, payload)
                    return providers, models
                except Exception as exc:
                    last_err = exc
                    continue

        # Graceful fallback to stale cache on network/schema error
        if envelope is not None:
            return _parse_catalog_payload(envelope["payload"], self.registry)

        raise ModelsDevError(f"Failed to fetch Models.dev catalog: {last_err}")

    def filter_models(
        self,
        models: list[CatalogModel],
        *,
        query: str | None = None,
        provider_id: str | None = None,
        free_only: bool = False,
        local_only: bool = False,
        tool_calling: bool = False,
        reasoning: bool = False,
        supported_only: bool = False,
    ) -> list[CatalogModel]:
        """Filter catalog models without ever classifying missing pricing as free."""
        results = models
        if provider_id:
            pid = provider_id.lower()
            results = [
                m
                for m in results
                if m.catalog_provider_id.lower() == pid
                or (m.helios_provider_id and m.helios_provider_id.lower() == pid)
            ]
        if supported_only:
            results = [m for m in results if m.adapter_supported]
        if free_only:
            results = [m for m in results if m.is_free]
        if local_only:
            results = [m for m in results if m.is_local]
        if tool_calling:
            results = [m for m in results if m.tool_calling]
        if reasoning:
            results = [m for m in results if m.reasoning]
        if query:
            q = query.lower()
            results = [
                m
                for m in results
                if q in m.id.lower() or q in m.name.lower() or q in m.catalog_provider_id.lower()
            ]
        return results

    def merge_with_manual_overrides(
        self,
        catalog_models: list[CatalogModel],
        provider_id: str,
    ) -> list[CatalogModel]:
        """Preserve manual model overrides from ``ProviderRegistry`` ahead of catalog entries."""
        manuals: list[DiscoveredModel] = [
            m for m in self.registry.get_cached_models(provider_id) if m.source == "manual"
        ]
        manual_entries = [
            CatalogModel(
                id=m.id,
                name=f"{m.id} (manual)",
                catalog_provider_id=provider_id,
                helios_provider_id=provider_id,
                adapter_supported=True,
                is_local=m.is_local,
                context_window=m.context_window,
                max_output_tokens=None,
                tool_calling=m.supports_tools,
                reasoning=m.supports_reasoning,
                multimodal=m.supports_multimodal,
                pricing_known=m.is_local,
                input_cost_per_1m=0.0 if m.is_local else None,
                output_cost_per_1m=0.0 if m.is_local else None,
            )
            for m in manuals
        ]
        seen = {m.id for m in manual_entries}
        return manual_entries + [m for m in catalog_models if m.id not in seen]
