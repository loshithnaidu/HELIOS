"""Multi-provider LLM router with streaming, tool calling, and role-based routing."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Literal

import httpx


class ProviderKind(str, Enum):
    OPENAI_COMPAT = "openai_compat"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OLLAMA = "ollama"
    VERTEX = "vertex"
    BEDROCK = "bedrock"


class TaskRole(str, Enum):
    PLANNING = "planning"
    ARCHITECTURE = "architecture"
    CODING = "coding"
    EDITING = "coding"  # backward-compatible alias
    EXPLORATION = "exploration"
    TRIAGE = "exploration"  # backward-compatible alias
    REVIEW = "review"
    TESTING = "testing"
    DEBUGGING = "debugging"
    DOCUMENTATION = "documentation"
    SUMMARIZATION = "summarization"


ToolProfile = Literal["minimal", "full"]


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a single model endpoint."""

    provider: ProviderKind
    model: str
    base_url: str
    api_key_env: str | None = None
    tool_profile: ToolProfile = "full"
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    context_window: int = 128_000
    is_local: bool = False
    supports_reasoning: bool = False
    supports_structured: bool = False
    supports_multimodal: bool = False

    @property
    def is_billable(self) -> bool:
        return not self.is_local and (
            self.input_cost_per_1m > 0.0 or self.output_cost_per_1m > 0.0 or bool(self.api_key_env)
        )

    def resolve_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return os.environ.get(self.api_key_env, "")

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_cost_per_1m + output_tokens * self.output_cost_per_1m) / 1_000_000.0


@dataclass(frozen=True)
class ToolCallRequest:
    """Normalized tool call emitted by any provider."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class UsageStats:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from any provider."""

    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    usage: UsageStats = field(default_factory=UsageStats)
    model: str = ""
    finish_reason: str = "stop"


StreamCallback = Callable[[str], Awaitable[None] | None]


def build_tool_schemas(profile: ToolProfile) -> list[dict[str, Any]]:
    """Return OpenAI-style tool definitions tailored to ``minimal`` or ``full`` profiles."""
    if profile == "minimal":
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read lines from a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer"},
                            "end_line": {"type": "integer"},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace old_text with new_text in a file and verify syntax.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "old_text": {"type": "string"},
                            "new_text": {"type": "string"},
                            "create_if_missing": {"type": "boolean"},
                        },
                        "required": ["path", "old_text", "new_text"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_text",
                    "description": "Search for text in workspace files.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string"},
                            "root": {"type": "string"},
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_shell",
                    "description": "Run a shell command.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                        },
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_symbol",
                    "description": "Look up symbol signature and location.",
                    "parameters": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_references",
                    "description": "Find references to a symbol.",
                    "parameters": {
                        "type": "object",
                        "properties": {"symbol": {"type": "string"}},
                        "required": ["symbol"],
                    },
                },
            },
        ]

    # Full profile for frontier models
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": (
                    "Read a line-numbered range of a file. Prefer reading targeted ranges "
                    "instead of whole files."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path relative to workspace root."},
                        "start_line": {"type": "integer", "description": "1-based start line.", "default": 1},
                        "end_line": {"type": "integer", "description": "1-based inclusive end line."},
                        "max_lines": {"type": "integer", "description": "Max lines to return.", "default": 300},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": (
                    "Atomically patch a file by replacing old_text with new_text (or creating a new file "
                    "with old_text='' and create_if_missing=true). Automatically runs syntax/lint "
                    "verification and reports only newly introduced errors."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Target file path."},
                        "old_text": {"type": "string", "description": "Exact text to replace (empty if creating)."},
                        "new_text": {"type": "string", "description": "Replacement text."},
                        "create_if_missing": {"type": "boolean", "default": False},
                        "allow_multiple": {"type": "boolean", "default": False},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_text",
                "description": "Search for a literal or regex pattern across workspace files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Search pattern."},
                        "root": {"type": "string", "default": "."},
                        "file_glob": {"type": "string", "description": "Optional glob filter (e.g. '*.py')."},
                        "regex": {"type": "boolean", "default": False},
                        "case_sensitive": {"type": "boolean", "default": False},
                        "max_matches": {"type": "integer", "default": 50},
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": (
                    "Execute a command using the workspace's native shell adapter "
                    "(PowerShell on Windows, bash/zsh on POSIX, or explicit shell)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Command to execute."},
                        "cwd": {"type": "string", "description": "Optional working directory."},
                        "shell": {
                            "type": "string",
                            "enum": ["powershell", "pwsh", "bash", "zsh", "wsl", "sh"],
                        },
                        "timeout_seconds": {"type": "number", "default": 60.0},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_symbol",
                "description": (
                    "Retrieve exact symbol signatures and line ranges from the incremental SQLite+tree-sitter "
                    "index instead of reading whole files."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Symbol name or suffix."},
                        "limit": {"type": "integer", "default": 20},
                    },
                    "required": ["name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "find_references",
                "description": "Find call sites and identifier references for a symbol across the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string", "description": "Symbol name."},
                        "limit": {"type": "integer", "default": 50},
                    },
                    "required": ["symbol"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "explore_subagent",
                "description": (
                    "Delegate noisy, multi-file read-only exploration or log/codebase analysis to an "
                    "ephemeral explorer sub-agent that returns only a concise structured summary."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Focused exploration question."},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_repo_map",
                "description": "Get a compact outline of indexed files and top symbols across the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "max_chars": {"type": "integer", "default": 2400},
                    },
                },
            },
        },
    ]


def _adapter_to_provider_kind(adapter: str) -> ProviderKind:
    if adapter == "anthropic":
        return ProviderKind.ANTHROPIC
    if adapter == "gemini":
        return ProviderKind.GEMINI
    if adapter == "ollama":
        return ProviderKind.OLLAMA
    if adapter == "vertex":
        return ProviderKind.VERTEX
    if adapter == "bedrock":
        return ProviderKind.BEDROCK
    return ProviderKind.OPENAI_COMPAT


async def verify_tool_calling(router: "ModelRouter", role: TaskRole = TaskRole.CODING) -> tuple[bool, str]:
    """Verify whether the active model for ``role`` emits structured tool calls."""
    ping_tool = [
        {
            "type": "function",
            "function": {
                "name": "ping_tool",
                "description": "Verification ping tool. Call this tool with ok=true.",
                "parameters": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                },
            },
        }
    ]
    try:
        resp = await router.complete(
            role=role,
            messages=[{"role": "user", "content": "Call ping_tool with ok=true."}],
            tools=ping_tool,
            temperature=0.0,
        )
        if resp.tool_calls:
            return True, f"Verified tool call ({resp.tool_calls[0].name})"
        return False, "Model responded with plain text instead of tool call"
    except Exception as exc:
        return False, f"Tool-call check failed: {exc}"


def default_router_from_env(config_path: str | None = None) -> "ModelRouter":
    """Build a ``ModelRouter`` from environment variables, saved OS credentials, and ``ProviderConfigStore``."""
    from agent_cli.core.credentials import CredentialStore
    from agent_cli.core.providers import ProviderConfigStore, ProviderRegistry

    reg = ProviderRegistry()
    # Restore saved Windows Credential Manager keys without overriding shell env vars
    CredentialStore().restore_into_env(reg)
    store = ProviderConfigStore(config_path)
    cfg = store.load()
    for pid, burl in (cfg.get("base_urls") or {}).items():
        try:
            reg.set_base_url(pid, burl)
        except KeyError:
            pass

    provider_raw = os.environ.get("AGENT_PROVIDER", cfg.get("active_provider", "openai")).lower()
    # Map legacy 'openai_compat' env value to 'openai' in registry
    lookup_id = "openai" if provider_raw == "openai_compat" else provider_raw

    try:
        prov = reg.get(lookup_id)
        base_url = reg.resolve_base_url(prov.id)
        if prov.adapter == "ollama" and not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        kind = _adapter_to_provider_kind(prov.adapter)
        api_key_env = (
            prov.api_key_env
            if (prov.requires_api_key or (prov.api_key_env and os.environ.get(prov.api_key_env, "").strip()))
            else None
        )
        is_local = prov.is_local
        ctx_win = prov.default_context_window
    except KeyError:
        prov = None
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        kind = ProviderKind.OPENAI_COMPAT
        api_key_env = "OPENAI_API_KEY"
        is_local = False
        ctx_win = 128_000

    default_models = {
        "anthropic": ("claude-sonnet-4-20250514", "claude-3-5-haiku-latest"),
        "gemini": ("gemini-2.5-pro", "gemini-2.5-flash"),
        "ollama": ("qwen2.5-coder:14b", "qwen2.5-coder:7b"),
        "deepseek": ("deepseek-chat", "deepseek-chat"),
        "groq": ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"),
    }
    def_flag, def_fast = default_models.get(lookup_id, ("gpt-4o", "gpt-4o-mini"))

    flagship = ModelSpec(
        provider=kind,
        model=os.environ.get("AGENT_MODEL", def_flag),
        base_url=os.environ.get("OPENAI_BASE_URL", base_url) if lookup_id == "openai" else base_url,
        api_key_env=api_key_env,
        tool_profile="minimal" if is_local else "full",
        is_local=is_local,
        context_window=ctx_win,
        supports_reasoning=prov.capabilities.reasoning if prov else False,
        supports_structured=prov.capabilities.structured_outputs if prov else False,
        supports_multimodal=prov.capabilities.multimodal if prov else False,
    )
    fast = ModelSpec(
        provider=kind,
        model=os.environ.get("AGENT_FAST_MODEL", def_fast),
        base_url=flagship.base_url,
        api_key_env=api_key_env,
        tool_profile="minimal" if is_local else "full",
        is_local=is_local,
        context_window=ctx_win,
        supports_reasoning=prov.capabilities.reasoning if prov else False,
        supports_structured=prov.capabilities.structured_outputs if prov else False,
        supports_multimodal=prov.capabilities.multimodal if prov else False,
    )

    routes: dict[TaskRole, ModelSpec] = {
        TaskRole.PLANNING: flagship,
        TaskRole.ARCHITECTURE: flagship,
        TaskRole.CODING: flagship,
        TaskRole.DEBUGGING: flagship,
        TaskRole.REVIEW: flagship,
        TaskRole.TESTING: fast,
        TaskRole.DOCUMENTATION: fast,
        TaskRole.EXPLORATION: fast,
        TaskRole.SUMMARIZATION: fast,
    }

    # Apply per-role overrides saved via `helios model` or TUI
    saved_roles = cfg.get("roles") or {}
    for role_name, role_cfg in saved_roles.items():
        try:
            tr = TaskRole(role_name.lower())
            r_prov = reg.get(role_cfg["provider"])
            r_base = reg.resolve_base_url(r_prov.id)
            if r_prov.adapter == "ollama" and not r_base.endswith("/v1"):
                r_base = f"{r_base}/v1"
            r_env = (
                r_prov.api_key_env
                if (r_prov.requires_api_key or (r_prov.api_key_env and os.environ.get(r_prov.api_key_env, "").strip()))
                else None
            )
            routes[tr] = ModelSpec(
                provider=_adapter_to_provider_kind(r_prov.adapter),
                model=role_cfg["model"],
                base_url=r_base,
                api_key_env=r_env,
                tool_profile="minimal" if r_prov.is_local else "full",
                is_local=r_prov.is_local,
                context_window=r_prov.default_context_window,
                supports_reasoning=r_prov.capabilities.reasoning,
                supports_structured=r_prov.capabilities.structured_outputs,
                supports_multimodal=r_prov.capabilities.multimodal,
            )
        except Exception:
            continue

    # If a coding model was explicitly chosen and other roles were not overridden,
    # keep all roles consistent with the selected coding model across restarts.
    if "coding" in saved_roles and TaskRole.CODING in routes:
        chosen_spec = routes[TaskRole.CODING]
        for tr in list(TaskRole):
            if tr.value not in saved_roles:
                routes[tr] = chosen_spec

    return ModelRouter(routes=routes)


BillableConsentFn = Callable[[ModelSpec], Awaitable[bool] | bool]


class ModelRouter:
    """Routes requests by task role with retries, fallback chains, and zero-cost/consent guards."""

    def __init__(
        self,
        routes: dict[TaskRole, ModelSpec],
        *,
        fallback_chains: dict[TaskRole, list[ModelSpec]] | None = None,
        zero_cost_mode: bool = False,
        require_billable_consent: bool = False,
        billable_consent_cb: BillableConsentFn | None = None,
        routing_policy: Literal["free_first", "best_performance", "manual", "local_only"] = "free_first",
        allow_fallback: bool | None = None,
        approved_budget_usd: float = 0.0,
        health_monitor: Any = None,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.5,
        timeout_seconds: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.routes = routes
        self.fallback_chains = fallback_chains or {}
        self.zero_cost_mode = zero_cost_mode
        self.require_billable_consent = require_billable_consent
        self.billable_consent_cb = billable_consent_cb
        self.routing_policy = routing_policy
        self.allow_fallback = bool(self.fallback_chains) if allow_fallback is None else allow_fallback
        self.approved_budget_usd = approved_budget_usd
        self.health_monitor = health_monitor
        self.last_fallback_notice = ""
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.timeout_seconds = timeout_seconds
        self._transport = transport
        self._consented_models: set[str] = set()

    def spec_for(self, role: TaskRole) -> ModelSpec:
        if role in self.routes:
            return self.routes[role]
        # Sensible fallback if caller passed a subset of roles
        return next(iter(self.routes.values()))

    def candidates_for(self, role: TaskRole) -> list[ModelSpec]:
        primary = self.spec_for(role)
        if self.routing_policy == "manual" or not self.allow_fallback:
            chain = [primary]
        else:
            chain = [primary, *self.fallback_chains.get(role, [])]
        if self.routing_policy == "local_only":
            chain = [s for s in chain if s.is_local]
        if self.zero_cost_mode:
            chain = [s for s in chain if not s.is_billable]
        elif self.routing_policy == "free_first":
            chain = sorted(chain, key=lambda s: 1 if s.is_billable else 0)
        if self.health_monitor is not None and len(chain) > 1:
            healthy = [
                s
                for s in chain
                if not self.health_monitor.is_cooling_down(f"{s.provider.value}:{s.model}")
            ]
            if healthy:
                chain = healthy
        return chain

    async def _ensure_billable_allowed(self, spec: ModelSpec) -> None:
        if self.zero_cost_mode and spec.is_billable:
            raise PermissionError(
                f"Zero-cost mode blocked billable model '{spec.model}' ({spec.provider.value})."
            )
        if not self.require_billable_consent or not spec.is_billable:
            return
        cache_key = f"{spec.provider.value}:{spec.model}"
        if cache_key in self._consented_models:
            return
        if self.billable_consent_cb is None:
            raise PermissionError(
                f"Explicit user consent required before calling billable model '{spec.model}'."
            )
        res = self.billable_consent_cb(spec)
        approved = await res if hasattr(res, "__await__") else bool(res)
        if not approved:
            raise PermissionError(f"User declined billable request for '{spec.model}'.")
        self._consented_models.add(cache_key)

    async def complete(
        self,
        *,
        role: TaskRole,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_token: StreamCallback | None = None,
        temperature: float = 0.1,
        structured_schema: dict[str, Any] | None = None,
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
    ) -> LLMResponse:
        candidates = self.candidates_for(role)
        if not candidates:
            raise PermissionError(
                f"No eligible models for role '{role.value}' (zero_cost_mode={self.zero_cost_mode})."
            )

        last_exc: Exception | None = None
        primary_model = candidates[0].model
        self.last_fallback_notice = ""
        for idx, spec in enumerate(candidates):
            await self._ensure_billable_allowed(spec)
            active_tools = tools if tools is not None else build_tool_schemas(spec.tool_profile)
            ep_key = f"{spec.provider.value}:{spec.model}"

            for attempt in range(self.max_retries + 1):
                t0 = time.monotonic()
                try:
                    async with httpx.AsyncClient(
                        timeout=self.timeout_seconds,
                        transport=self._transport,
                    ) as client:
                        if spec.provider in (ProviderKind.OPENAI_COMPAT, ProviderKind.OLLAMA):
                            res = await self._call_openai_compat(
                                client,
                                spec,
                                messages,
                                active_tools,
                                on_token=on_token,
                                temperature=temperature,
                                structured_schema=structured_schema,
                                reasoning_effort=reasoning_effort,
                            )
                        elif spec.provider == ProviderKind.ANTHROPIC:
                            res = await self._call_anthropic(
                                client, spec, messages, active_tools, on_token=on_token, temperature=temperature
                            )
                        elif spec.provider == ProviderKind.GEMINI:
                            res = await self._call_gemini(
                                client, spec, messages, active_tools, on_token=on_token, temperature=temperature
                            )
                        elif spec.provider == ProviderKind.VERTEX:
                            res = await self._call_vertex(
                                client, spec, messages, active_tools, on_token=on_token, temperature=temperature
                            )
                        elif spec.provider == ProviderKind.BEDROCK:
                            res = await self._call_bedrock(
                                client, spec, messages, active_tools, on_token=on_token, temperature=temperature
                            )
                        else:
                            raise ValueError(f"Unsupported provider: {spec.provider}")
                    if self.health_monitor is not None:
                        self.health_monitor.record_success(ep_key, (time.monotonic() - t0) * 1000.0)
                    if idx > 0 and last_exc is not None:
                        self.last_fallback_notice = (
                            f"Model '{primary_model}' failed ({last_exc}); switched to '{spec.model}'."
                        )
                    return res
                except httpx.HTTPStatusError as exc:
                    last_exc = exc
                    is_rl = exc.response.status_code == 429
                    if self.health_monitor is not None:
                        retry_after = exc.response.headers.get("retry-after")
                        ra_sec = float(retry_after) if (retry_after and retry_after.isdigit()) else None
                        self.health_monitor.record_failure(
                            ep_key, str(exc), is_rate_limit=is_rl, retry_after_seconds=ra_sec
                        )
                    retryable = exc.response.status_code in (429, 500, 502, 503, 504)
                    if retryable and attempt < self.max_retries:
                        await asyncio.sleep(self.base_backoff_seconds * (2**attempt))
                        continue
                    break
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    if self.health_monitor is not None:
                        self.health_monitor.record_failure(
                            ep_key, str(exc), is_timeout=isinstance(exc, httpx.TimeoutException)
                        )
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.base_backoff_seconds * (2**attempt))
                        continue
                    break

        assert last_exc is not None
        raise last_exc

    async def _emit(self, cb: StreamCallback | None, text: str) -> None:
        if cb is None or not text:
            return
        res = cb(text)
        if res is not None:
            await res

    async def _call_openai_compat(
        self,
        client: httpx.AsyncClient,
        spec: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_token: StreamCallback | None,
        temperature: float,
        structured_schema: dict[str, Any] | None = None,
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
    ) -> LLMResponse:
        url = f"{spec.base_url.rstrip('/')}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = spec.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        # Strip provider-specific cache_control keys for OpenAI-compatible endpoints
        clean_messages = [
            {k: v for k, v in m.items() if k != "cache_control"} for m in messages
        ]

        stream = on_token is not None
        payload: dict[str, Any] = {
            "model": spec.model,
            "messages": clean_messages,
            "temperature": temperature,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if structured_schema is not None and spec.supports_structured:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "structured_output", "schema": structured_schema},
            }
        if reasoning_effort is not None and spec.supports_reasoning:
            payload["reasoning_effort"] = reasoning_effort
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        if not stream:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            tool_calls = self._parse_openai_tool_calls(msg.get("tool_calls") or [])
            usage_raw = data.get("usage") or {}
            in_tok = int(usage_raw.get("prompt_tokens", 0))
            out_tok = int(usage_raw.get("completion_tokens", 0))
            return LLMResponse(
                content=content,
                tool_calls=tool_calls,
                usage=UsageStats(in_tok, out_tok, spec.estimate_cost(in_tok, out_tok)),
                model=data.get("model", spec.model),
                finish_reason=choice.get("finish_reason") or "stop",
            )

        content_parts: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        in_tok = 0
        out_tok = 0
        finish_reason = "stop"

        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                chunk = json.loads(raw)
                usage_raw = chunk.get("usage")
                if usage_raw:
                    in_tok = int(usage_raw.get("prompt_tokens", in_tok))
                    out_tok = int(usage_raw.get("completion_tokens", out_tok))
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    piece = delta["content"]
                    content_parts.append(piece)
                    await self._emit(on_token, piece)
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    entry = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]

        parsed_tcs: list[ToolCallRequest] = []
        for idx in sorted(tc_acc):
            item = tc_acc[idx]
            try:
                args = json.loads(item["arguments"]) if item["arguments"] else {}
            except json.JSONDecodeError:
                args = {"_raw": item["arguments"]}
            parsed_tcs.append(
                ToolCallRequest(
                    id=item["id"] or f"call_{uuid.uuid4().hex[:8]}",
                    name=item["name"],
                    arguments=args,
                )
            )

        return LLMResponse(
            content="".join(content_parts),
            tool_calls=parsed_tcs,
            usage=UsageStats(in_tok, out_tok, spec.estimate_cost(in_tok, out_tok)),
            model=spec.model,
            finish_reason=finish_reason,
        )

    def _parse_openai_tool_calls(self, raw_calls: list[dict[str, Any]]) -> list[ToolCallRequest]:
        parsed: list[ToolCallRequest] = []
        for tc in raw_calls:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args else {}
                except json.JSONDecodeError:
                    args = {"_raw": raw_args}
            else:
                args = dict(raw_args)
            parsed.append(
                ToolCallRequest(
                    id=tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    name=fn.get("name", ""),
                    arguments=args,
                )
            )
        return parsed

    def _convert_messages_for_anthropic(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        system_blocks: list[dict[str, Any]] = []
        converted: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role == "system":
                block: dict[str, Any] = {"type": "text", "text": msg.get("content", "")}
                if "cache_control" in msg:
                    block["cache_control"] = msg["cache_control"]
                system_blocks.append(block)
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": msg["content"]})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments", "{}")
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": fn["name"],
                            "input": args,
                        }
                    )
                converted.append({"role": "assistant", "content": blocks or ""})
            elif role == "tool":
                converted.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.get("tool_call_id", ""),
                                "content": msg.get("content", ""),
                            }
                        ],
                    }
                )
            else:
                converted.append({"role": "user", "content": msg.get("content", "")})
        return system_blocks, converted

    async def _call_anthropic(
        self,
        client: httpx.AsyncClient,
        spec: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_token: StreamCallback | None,
        temperature: float,
    ) -> LLMResponse:
        url = f"{spec.base_url.rstrip('/')}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": spec.resolve_api_key(),
            "anthropic-version": "2023-06-01",
        }
        system_blocks, anthropic_msgs = self._convert_messages_for_anthropic(messages)
        anthropic_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters", {"type": "object"}),
            }
            for t in tools
        ]
        payload: dict[str, Any] = {
            "model": spec.model,
            "max_tokens": 4096,
            "temperature": temperature,
            "messages": anthropic_msgs,
            "stream": on_token is not None,
        }
        if system_blocks:
            payload["system"] = system_blocks
        if anthropic_tools:
            payload["tools"] = anthropic_tools

        if on_token is None:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

            text_parts: list[str] = []
            tool_calls: list[ToolCallRequest] = []
            for block in data.get("content") or []:
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    tool_calls.append(
                        ToolCallRequest(
                            id=block.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                            name=block.get("name", ""),
                            arguments=block.get("input") or {},
                        )
                    )

            usage_raw = data.get("usage") or {}
            in_tok = int(usage_raw.get("input_tokens", 0))
            out_tok = int(usage_raw.get("output_tokens", 0))
            return LLMResponse(
                content="".join(text_parts),
                tool_calls=tool_calls,
                usage=UsageStats(in_tok, out_tok, spec.estimate_cost(in_tok, out_tok)),
                model=data.get("model", spec.model),
                finish_reason=data.get("stop_reason") or "stop",
            )

        # SSE streaming for Anthropic Messages API
        text_parts = []
        tool_blocks: dict[int, dict[str, Any]] = {}
        in_tok = 0
        out_tok = 0
        finish_reason = "stop"

        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                event = json.loads(raw)
                etype = event.get("type")
                if etype == "message_start":
                    u = (event.get("message") or {}).get("usage") or {}
                    in_tok = int(u.get("input_tokens", in_tok))
                elif etype == "content_block_start":
                    idx = int(event.get("index", 0))
                    blk = event.get("content_block") or {}
                    if blk.get("type") == "tool_use":
                        tool_blocks[idx] = {
                            "id": blk.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                            "name": blk.get("name", ""),
                            "input_json": "",
                        }
                elif etype == "content_block_delta":
                    idx = int(event.get("index", 0))
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        txt = delta.get("text", "")
                        text_parts.append(txt)
                        await self._emit(on_token, txt)
                    elif delta.get("type") == "input_json_delta" and idx in tool_blocks:
                        tool_blocks[idx]["input_json"] += delta.get("partial_json", "")
                elif etype == "message_delta":
                    u = event.get("usage") or {}
                    out_tok = int(u.get("output_tokens", out_tok))
                    finish_reason = (event.get("delta") or {}).get("stop_reason") or finish_reason

        parsed_tcs: list[ToolCallRequest] = []
        for idx in sorted(tool_blocks):
            tb = tool_blocks[idx]
            try:
                args = json.loads(tb["input_json"]) if tb["input_json"] else {}
            except json.JSONDecodeError:
                args = {"_raw": tb["input_json"]}
            parsed_tcs.append(ToolCallRequest(id=tb["id"], name=tb["name"], arguments=args))

        return LLMResponse(
            content="".join(text_parts),
            tool_calls=parsed_tcs,
            usage=UsageStats(in_tok, out_tok, spec.estimate_cost(in_tok, out_tok)),
            model=spec.model,
            finish_reason=finish_reason,
        )

    async def _call_gemini(
        self,
        client: httpx.AsyncClient,
        spec: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_token: StreamCallback | None,
        temperature: float,
    ) -> LLMResponse:
        api_key = spec.resolve_api_key()
        action = "streamGenerateContent?alt=sse&" if on_token is not None else "generateContent?"
        url = f"{spec.base_url.rstrip('/')}/models/{spec.model}:{action}key={api_key}"

        payload = self._build_gemini_payload(messages, tools, temperature)

        if on_token is None:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return self._parse_gemini_response(resp.json(), spec)

        text_parts: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        in_tok = 0
        out_tok = 0
        finish_reason = "stop"

        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                chunk = json.loads(raw)
                parsed = self._parse_gemini_response(chunk, spec)
                if parsed.content:
                    text_parts.append(parsed.content)
                    await self._emit(on_token, parsed.content)
                tool_calls.extend(parsed.tool_calls)
                if parsed.usage.input_tokens:
                    in_tok = parsed.usage.input_tokens
                if parsed.usage.output_tokens:
                    out_tok = parsed.usage.output_tokens
                finish_reason = parsed.finish_reason

        return LLMResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            usage=UsageStats(in_tok, out_tok, spec.estimate_cost(in_tok, out_tok)),
            model=spec.model,
            finish_reason=finish_reason,
        )

    def _build_gemini_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role == "system":
                system_parts.append(msg.get("content", ""))
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.get("content"):
                    parts.append({"text": msg["content"]})
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments", "{}")
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    parts.append({"functionCall": {"name": fn["name"], "args": args}})
                contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.get("name") or "tool",
                                    "response": {"result": msg.get("content", "")},
                                }
                            }
                        ],
                    }
                )
            else:
                contents.append({"role": "user", "parts": [{"text": msg.get("content", "")}]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t["function"]["name"],
                            "description": t["function"].get("description", ""),
                            "parameters": t["function"].get("parameters", {"type": "object"}),
                        }
                        for t in tools
                    ]
                }
            ]
        return payload

    def _parse_gemini_response(self, data: dict[str, Any], spec: ModelSpec) -> LLMResponse:
        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text_parts: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        for part in parts:
            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCallRequest(
                        id=f"call_{uuid.uuid4().hex[:8]}",
                        name=fc.get("name", ""),
                        arguments=fc.get("args") or {},
                    )
                )

        meta = data.get("usageMetadata") or {}
        in_tok = int(meta.get("promptTokenCount", 0))
        out_tok = int(meta.get("candidatesTokenCount", 0))
        return LLMResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            usage=UsageStats(in_tok, out_tok, spec.estimate_cost(in_tok, out_tok)),
            model=spec.model,
            finish_reason=cand.get("finishReason") or "stop",
        )

    async def _call_vertex(
        self,
        client: httpx.AsyncClient,
        spec: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_token: StreamCallback | None,
        temperature: float,
    ) -> LLMResponse:
        token = spec.resolve_api_key()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
        url = f"{spec.base_url.rstrip('/')}/publishers/google/models/{spec.model}:generateContent"
        payload = self._build_gemini_payload(messages, tools, temperature)
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        parsed = self._parse_gemini_response(resp.json(), spec)
        if parsed.content:
            await self._emit(on_token, parsed.content)
        return parsed

    async def _call_bedrock(
        self,
        client: httpx.AsyncClient,
        spec: ModelSpec,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_token: StreamCallback | None,
        temperature: float,
    ) -> LLMResponse:
        token = spec.resolve_api_key()
        if not token:
            raise PermissionError("AWS Bedrock requires AWS_BEARER_TOKEN_BEDROCK to be set.")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
        url = f"{spec.base_url.rstrip('/')}/model/{spec.model}/converse"

        system_blocks = [{"text": m["content"]} for m in messages if m["role"] == "system" and m.get("content")]
        converse_msgs = [
            {"role": "assistant" if m["role"] == "assistant" else "user", "content": [{"text": m.get("content", "")}]}
            for m in messages
            if m["role"] != "system"
        ]
        payload: dict[str, Any] = {
            "messages": converse_msgs,
            "inferenceConfig": {"temperature": temperature},
        }
        if system_blocks:
            payload["system"] = system_blocks

        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        out_msg = (data.get("output") or {}).get("message") or {}
        text = "".join(b.get("text", "") for b in out_msg.get("content") or [] if "text" in b)
        if text:
            await self._emit(on_token, text)
        u = data.get("usage") or {}
        in_tok = int(u.get("inputTokens", 0))
        out_tok = int(u.get("outputTokens", 0))
        return LLMResponse(
            content=text,
            usage=UsageStats(in_tok, out_tok, spec.estimate_cost(in_tok, out_tok)),
            model=spec.model,
            finish_reason=data.get("stopReason") or "stop",
        )
