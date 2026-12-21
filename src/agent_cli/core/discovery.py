"""Phase 3: Free coding-model discovery, capability classification, and hardware-aware local checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import httpx

from agent_cli.core.providers import DiscoveredModel, ProviderRegistry

ModelCategory = Literal[
    "coding",
    "reasoning",
    "instruct",
    "tool_calling",
    "embedding",
    "translation",
    "speech",
    "image_generation",
    "reranking",
]

VerificationStatus = Literal[
    "discovered",
    "auth_required",
    "not_tested",
    "verified",
    "coding_verified",
    "tool_calling_verified",
    "rate_limited",
    "temporarily_unavailable",
    "invalid_model",
    "unsupported",
    "failed",
]

_EXCLUDED_CODING_CATEGORIES: frozenset[ModelCategory] = frozenset(
    {"embedding", "translation", "speech", "image_generation", "reranking"}
)

_FAMILY_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("deepseek", "DeepSeek"),
    ("qwen", "Qwen"),
    ("gemini", "Gemini"),
    ("gpt-oss", "GPT-OSS"),
    ("glm", "GLM"),
    ("llama", "Llama"),
    ("mistral", "Mistral"),
    ("codestral", "Mistral"),
    ("nemotron", "Nemotron"),
    ("starcoder", "StarCoder"),
    ("kimi", "Kimi"),
    ("gemma", "Gemma"),
    ("claude", "Claude"),
    ("gpt-", "GPT"),
)


def detect_model_family(model_id: str) -> str:
    low = model_id.lower()
    for needle, family in _FAMILY_KEYWORDS:
        if needle in low:
            return family
    return "Unknown"


def classify_model(model_id: str, *, supports_tools: bool = False) -> ModelCategory:
    """Classify a model ID into a primary capability category."""
    low = model_id.lower()
    if any(k in low for k in ("embed", "bge-", "e5-")):
        return "embedding"
    if "translate" in low:
        return "translation"
    if any(k in low for k in ("whisper", "tts", "speech", "audio")):
        return "speech"
    if any(k in low for k in ("dall-e", "imagen", "flux", "stable-diffusion", "sdxl")):
        return "image_generation"
    if "rerank" in low:
        return "reranking"
    if any(k in low for k in ("coder", "codestral", "starcoder", "codellama")):
        return "coding"
    if any(k in low for k in ("deepseek-r1", "reasoner", "o1", "o3", "o4", "thinking", "qwq")):
        return "reasoning"
    if supports_tools:
        return "tool_calling"
    return "instruct"


def is_coding_eligible(model_id: str, *, supports_tools: bool = False) -> bool:
    return classify_model(model_id, supports_tools=supports_tools) not in _EXCLUDED_CODING_CATEGORIES


@dataclass
class ModelMetadataRecord:
    """Structured model metadata; unverified or missing attributes remain None/'unknown'."""

    provider: str
    model_id: str
    display_name: str
    family: str
    category: ModelCategory
    context_window: int | None
    auth_required: bool
    pricing_status: str
    coding_capable: bool | None = None
    tool_calling: bool | None = None
    structured_output: bool | None = None
    last_verified_at: float | None = None
    verification_status: VerificationStatus = "not_tested"
    rate_limit_status: str = "unknown"
    availability_status: str = "discovered"
    size_bytes: int | None = None
    cpu_recommended: bool | None = None


async def discover_ollama_local_models(
    registry: ProviderRegistry,
    *,
    system_ram_gb: float = 16.0,
    timeout_seconds: float = 2.0,
) -> tuple[bool, list[ModelMetadataRecord]]:
    """Probe local Ollama runtime and flag CPU-friendly models (16 GB RAM, no dedicated GPU)."""
    base = registry.resolve_base_url("ollama").rstrip("/")
    max_cpu_bytes = int(max(4.0, system_ram_gb * 0.55) * (1024**3))
    try:
        async with httpx.AsyncClient(timeout=timeout_seconds, transport=registry._transport) as client:
            resp = await client.get(f"{base}/api/tags")
            resp.raise_for_status()
            raw_models = resp.json().get("models") or []
    except Exception:
        return False, []

    records: list[ModelMetadataRecord] = []
    discovered: list[DiscoveredModel] = []
    for item in raw_models:
        mid = str(item.get("name", "")).strip()
        if not mid:
            continue
        size_b = item.get("size")
        size_int = int(size_b) if isinstance(size_b, (int, float)) else None
        cpu_ok = (size_int <= max_cpu_bytes) if size_int is not None else None
        cat = classify_model(mid, supports_tools=True)
        discovered.append(
            DiscoveredModel(
                id=mid,
                provider_id="ollama",
                context_window=128_000,
                is_local=True,
                supports_tools=True,
                source="discovered",
            )
        )
        records.append(
            ModelMetadataRecord(
                provider="ollama",
                model_id=mid,
                display_name=f"Ollama · {mid}",
                family=detect_model_family(mid),
                category=cat,
                context_window=128_000,
                auth_required=False,
                pricing_status="FREE ($0.00 local)",
                coding_capable=is_coding_eligible(mid, supports_tools=True),
                tool_calling=True,
                structured_output=None,
                verification_status="discovered",
                rate_limit_status="none (local)",
                availability_status="installed",
                size_bytes=size_int,
                cpu_recommended=cpu_ok,
            )
        )
    registry._verified_local_models["ollama"] = {m.id for m in discovered}
    return True, records
