"""Interactive popup states: Command Palette, Model Picker, Session Picker, and Approval Card."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from agent_cli.core.models_dev import CatalogModel
from agent_cli.core.providers import ProviderRegistry
from agent_cli.storage.sessions import SessionSummary


@dataclass(frozen=True)
class PaletteAction:
    id: str
    label: str
    hint: str = ""


BUILTIN_PALETTE_ACTIONS: tuple[PaletteAction, ...] = (
    PaletteAction("switch_model", "Switch model", "Open model & provider picker"),
    PaletteAction("manage_providers", "Manage providers & keys", "View status and connect free API keys"),
    PaletteAction("nvidia_setup", "NVIDIA NIM Free API setup", "Open NVIDIA NIM onboarding & key verification"),
    PaletteAction("nvidia_catalog", "Explore NVIDIA Free Models", "Open build.nvidia.com model catalog"),
    PaletteAction("cycle_routing_policy", "Switch routing policy", "Cycle Free First / Best Perf / Manual / Local Only"),
    PaletteAction("toggle_mode", "Switch Plan / Build mode", "Toggle read-only Plan vs Build"),
    PaletteAction("usage_dashboard", "Usage & daily limits", "Show local requests, tokens, latency, and limits"),
    PaletteAction("verify_active_model", "Verify active model", "Check live inference & tool calling on current model"),
    PaletteAction("view_diff", "View changes", "Open diff viewer for latest checkpoint"),
    PaletteAction("rewind", "Restore checkpoint", "Rewind latest checkpoint (with confirmation)"),
    PaletteAction("project_context", "Open project context", "Show Project DNA & Intent Guardian"),
    PaletteAction("task_usage", "View task usage", "Show Agent Energy & token/cost report"),
    PaletteAction("save_session", "Save session", "Persist current conversation to SQLite"),
    PaletteAction("clear_chat", "New / clear session", "Start a fresh conversation"),
    PaletteAction("toggle_mascot", "Toggle mascot", "Show/hide or expand HELIOS mascot"),
    PaletteAction("toggle_motion", "Toggle reduced motion", "Enable or disable mascot cursor-tracking & animation"),
    PaletteAction("view_checkpoints", "Time Machine checkpoints", "Browse saved task checkpoints and diffs"),
    PaletteAction("view_lessons", "Requirements & lessons", "View Intent Guardian constraints and Failure DNA"),
    PaletteAction("view_map", "Code Intelligence Map", "View static AST module dependency graph"),
    PaletteAction("view_mission", "Active mission", "View current goal-based mission status"),
    PaletteAction("export_chat", "Export conversation", "Save active chat to .agent/exports/*.md"),
    PaletteAction("reindex_project", "Re-index project DNA", "Refresh repo symbol & architecture index"),
    PaletteAction("review_changes", "Review latest changes", "Ask HELIOS to review modified files"),
    PaletteAction("toggle_theme", "Change theme", "Switch HELIOS Dark / Terminal Native"),
    PaletteAction("show_settings", "Settings", "Configure mode, policy, theme, and motion"),
    PaletteAction("show_about", "About HELIOS", "Version, architecture, and local-first info"),
    PaletteAction("resume_session", "Resume session", "Open recent sessions picker"),
    PaletteAction("toggle_tools", "Expand / collapse tools", "Toggle tool detail rows"),
    PaletteAction("show_help", "Keyboard shortcuts & help", "Show slash commands and hotkeys"),
)


def _compute_window(
    items: list[Any],
    selected_idx: int,
    scroll_offset: int,
    max_visible: int,
) -> tuple[list[Any], int, int]:
    """Clamp selection and return (visible_items, start_offset, clamped_selected_idx)."""
    if not items:
        return [], 0, 0
    clamped_idx = max(0, min(selected_idx, len(items) - 1))
    start = max(0, min(scroll_offset, max(0, len(items) - max_visible)))
    if clamped_idx < start:
        start = clamped_idx
    elif clamped_idx >= start + max_visible:
        start = clamped_idx - max_visible + 1
    return items[start : start + max_visible], start, clamped_idx


@dataclass
class CommandPaletteState:
    query: str = ""
    selected_idx: int = 0
    scroll_offset: int = 0

    def filtered_actions(self) -> list[PaletteAction]:
        q = self.query.strip().lower()
        if not q:
            return list(BUILTIN_PALETTE_ACTIONS)
        return [
            a
            for a in BUILTIN_PALETTE_ACTIONS
            if q in a.label.lower() or q in a.hint.lower() or q in a.id.lower()
        ]

    def set_query(self, query: str) -> None:
        self.query = query
        self.selected_idx = 0
        self.scroll_offset = 0

    def move_up(self) -> None:
        items = self.filtered_actions()
        if items:
            self.selected_idx = (self.selected_idx - 1) % len(items)

    def move_down(self) -> None:
        items = self.filtered_actions()
        if items:
            self.selected_idx = (self.selected_idx + 1) % len(items)

    def page_up(self, page_size: int = 8) -> None:
        items = self.filtered_actions()
        if items:
            self.selected_idx = max(0, self.selected_idx - page_size)

    def page_down(self, page_size: int = 8) -> None:
        items = self.filtered_actions()
        if items:
            self.selected_idx = min(len(items) - 1, self.selected_idx + page_size)

    def move_home(self) -> None:
        self.selected_idx = 0
        self.scroll_offset = 0

    def move_end(self) -> None:
        items = self.filtered_actions()
        if items:
            self.selected_idx = len(items) - 1

    def visible_window(self, max_visible: int = 10) -> tuple[list[PaletteAction], int, int]:
        vis, start, clamped = _compute_window(
            self.filtered_actions(), self.selected_idx, self.scroll_offset, max_visible
        )
        self.scroll_offset = start
        self.selected_idx = clamped
        return vis, start, clamped

    def selected_action(self) -> PaletteAction | None:
        items = self.filtered_actions()
        if not items:
            return None
        return items[min(self.selected_idx, len(items) - 1)]


_CODING_FAMILY_KEYWORDS: tuple[str, ...] = (
    "coder",
    "codestral",
    "deepseek",
    "qwen",
    "glm",
    "kimi",
    "nemotron",
    "gpt-oss",
    "gemini",
    "llama",
    "mistral",
    "gemma",
    "cohere",
    "minimax",
)


AccessCategory = Literal[
    "Free cloud — ready",
    "Free cloud — setup required",
    "Local — installed",
    "Paid cloud",
    "Unverified or unavailable",
]


def _is_coding_family(model_id: str) -> bool:
    low = model_id.lower()
    return any(k in low for k in _CODING_FAMILY_KEYWORDS)


def _is_utility_non_chat(model_id: str) -> bool:
    low = model_id.lower()
    return any(
        k in low
        for k in (
            "translate",
            "whisper",
            "embed",
            "rerank",
            "tts",
            "ocr",
            "bge-",
            "dall-e",
            "imagen",
            "flux",
            "stable-diffusion",
            "moderation",
            "speech",
            "audio",
        )
    )


@dataclass
class ConnectKeyState:
    """In-TUI masked API key onboarding state for free-tier providers."""

    provider_id: str = ""
    provider_name: str = ""
    model_id: str = ""
    api_key_env: str = ""
    signup_url: str = ""
    key_input: str = ""
    remember_key: bool = True
    error_message: str = ""
    verification_status: str = ""
    verification_message: str = ""
    return_popup: str = "model"


NVIDIA_WELCOME_ACTIONS: tuple[tuple[str, str], ...] = (
    ("get_key", "Get My Free NVIDIA API Key"),
    ("explore", "Explore Free Models"),
    ("connect", "Connect API Key"),
    ("later", "Setup Later"),
    ("dismiss", "Don't Show Again"),
)


@dataclass
class NvidiaWelcomeState:
    """First-launch NVIDIA NIM free API onboarding popup state."""

    selected_idx: int = 0
    show_guide: bool = False
    status_message: str = ""
    discovered_models: list[tuple[str, str]] = field(default_factory=list)

    def move_up(self) -> None:
        self.selected_idx = (self.selected_idx - 1) % len(NVIDIA_WELCOME_ACTIONS)

    def move_down(self) -> None:
        self.selected_idx = (self.selected_idx + 1) % len(NVIDIA_WELCOME_ACTIONS)

    def selected_action_id(self) -> str:
        return NVIDIA_WELCOME_ACTIONS[self.selected_idx % len(NVIDIA_WELCOME_ACTIONS)][0]


@dataclass(frozen=True)
class ModelPickerEntry:
    provider_id: str
    model_id: str
    display_name: str
    status_tag: str
    context_window: int
    tool_calling: bool
    pricing_label: str
    adapter_supported: bool
    is_local: bool
    pricing_known: bool
    reasoning: bool = False
    installed: bool = True
    requires_api_key: bool = True
    access_category: AccessCategory = "Unverified or unavailable"
    restriction_reason: str = ""
    signup_url: str = ""
    api_key_env: str | None = None
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None
    verification_status: str = "not_tested"
    rate_limited: bool = False


@dataclass
class ModelPickerState:
    entries: list[ModelPickerEntry] = field(default_factory=list)
    query: str = ""
    selected_idx: int = 0
    scroll_offset: int = 0
    free_only: bool = True
    filter_tab: Literal["free", "connected", "local", "verified", "all"] = "free"
    loading: bool = False

    def set_query(self, query: str) -> None:
        self.query = query
        self.selected_idx = 0
        self.scroll_offset = 0

    def cycle_filter_tab(self) -> None:
        order: tuple[Literal["free", "connected", "local", "verified", "all"], ...] = (
            "free",
            "connected",
            "local",
            "verified",
            "all",
        )
        idx = (order.index(self.filter_tab) + 1) % len(order)
        self.filter_tab = order[idx]
        self.free_only = self.filter_tab == "free"
        self.selected_idx = 0
        self.scroll_offset = 0

    def toggle_free_only(self) -> None:
        if self.filter_tab == "free":
            self.filter_tab = "all"
            self.free_only = False
        else:
            self.filter_tab = "free"
            self.free_only = True
        self.selected_idx = 0
        self.scroll_offset = 0

    @classmethod
    def from_registry_and_catalog(
        cls,
        registry: ProviderRegistry,
        catalog_models: list[CatalogModel] | None = None,
        *,
        free_only: bool = True,
    ) -> "ModelPickerState":
        entries: list[ModelPickerEntry] = []
        seen: set[tuple[str, str]] = set()

        for cm in catalog_models or []:
            pid = cm.helios_provider_id or cm.catalog_provider_id
            key = (pid, cm.id)
            if key in seen:
                continue
            seen.add(key)
            req_key = True
            installed = True
            signup_url = ""
            api_key_env: str | None = None
            restriction = ""
            access_cat: AccessCategory = "Unverified or unavailable"
            if not cm.adapter_supported:
                status = "Catalog only"
                access_cat = "Unverified or unavailable"
                restriction = "No HELIOS adapter for this provider"
            elif cm.is_local:
                installed = registry.is_local_model_installed(pid, cm.id)
                status = "Local" if installed else "Local — Not installed"
                req_key = False
                access_cat = "Local — installed" if installed else "Unverified or unavailable"
                if not installed:
                    restriction = "Not detected on local runtime"
            else:
                try:
                    prov_def = registry.get(pid)
                    req_key = prov_def.requires_api_key
                    signup_url = prov_def.signup_url
                    api_key_env = prov_def.api_key_env
                    if not prov_def.requires_api_key:
                        status = "Free — No key"
                        access_cat = "Free cloud — ready"
                        restriction = "Keyless public tier (rate-limited)"
                    elif prov_def.is_configured():
                        status = "Connected"
                        if cm.is_free:
                            access_cat = "Free cloud — ready"
                        elif cm.pricing_known:
                            access_cat = "Paid cloud"
                            restriction = "Explicit paid approval required"
                        else:
                            access_cat = "Unverified or unavailable"
                            restriction = "Pricing unknown"
                    elif cm.is_free:
                        status = "Free tier — Key"
                        access_cat = "Free cloud — setup required"
                        restriction = f"Requires {prov_def.api_key_env or 'API key'}"
                    else:
                        status = "Not connected"
                        access_cat = "Paid cloud" if cm.pricing_known else "Unverified or unavailable"
                        restriction = f"Requires {prov_def.api_key_env or 'API key'}"
                except KeyError:
                    status = "Catalog only"
                    access_cat = "Unverified or unavailable"
                    restriction = "Provider not in HELIOS registry"
            entries.append(
                ModelPickerEntry(
                    provider_id=pid,
                    model_id=cm.id,
                    display_name=f"{cm.catalog_provider_id} · {cm.id}",
                    status_tag=status,
                    context_window=cm.context_window,
                    tool_calling=cm.tool_calling,
                    pricing_label=cm.pricing_label(),
                    adapter_supported=cm.adapter_supported,
                    is_local=cm.is_local,
                    pricing_known=cm.pricing_known,
                    reasoning=cm.reasoning,
                    installed=installed,
                    requires_api_key=req_key,
                    access_category=access_cat,
                    restriction_reason=restriction,
                    signup_url=signup_url,
                    api_key_env=api_key_env,
                    input_cost_per_1m=cm.input_cost_per_1m,
                    output_cost_per_1m=cm.output_cost_per_1m,
                )
            )

        for prov in registry.list_providers():
            connected = prov.is_configured()
            for m in registry.get_cached_models(prov.id):
                key = (prov.id, m.id)
                if key in seen:
                    continue
                seen.add(key)
                installed = True
                restriction = ""
                if prov.is_local:
                    installed = registry.is_local_model_installed(prov.id, m.id)
                    status = "Local" if installed else "Local — Not installed"
                    pricing_known = True
                    pricing_lbl = "FREE ($0.00)"
                    access_cat = "Local — installed" if installed else "Unverified or unavailable"
                    if not installed:
                        restriction = "Not detected on local runtime"
                elif not prov.requires_api_key:
                    status = "Free — No key"
                    pricing_known = True
                    pricing_lbl = "FREE ($0.00)"
                    access_cat = "Free cloud — ready"
                    restriction = "Keyless public tier (rate-limited)"
                else:
                    status = "Connected" if connected else "Not connected"
                    pricing_known = False
                    pricing_lbl = "UNKNOWN"
                    access_cat = "Unverified or unavailable"
                    restriction = "Pricing unknown" if connected else f"Requires {prov.api_key_env or 'API key'}"
                entries.append(
                    ModelPickerEntry(
                        provider_id=prov.id,
                        model_id=m.id,
                        display_name=f"{prov.name} · {m.id}",
                        status_tag=status,
                        context_window=m.context_window,
                        tool_calling=m.supports_tools,
                        pricing_label=pricing_lbl,
                        adapter_supported=True,
                        is_local=prov.is_local,
                        pricing_known=pricing_known,
                        reasoning=m.supports_reasoning,
                        installed=installed,
                        requires_api_key=prov.requires_api_key,
                        access_category=access_cat,
                        restriction_reason=restriction,
                        signup_url=prov.signup_url,
                        api_key_env=prov.api_key_env,
                    )
                )

        # Smart ranking:
        # 1. Verified free & ready right now (Free — No key / Local installed / Connected free)
        # 2. Free tier (API key required)
        # 3. Coding capability
        # 4. Tool calling & reasoning
        # 5. Connection status
        # 6. Context window (descending)
        def _rank_key(e: ModelPickerEntry) -> tuple[Any, ...]:
            is_verified_free = e.pricing_known and e.pricing_label == "FREE ($0.00)"
            ready_now = (
                e.status_tag == "Free — No key"
                or (e.status_tag == "Local" and e.installed)
                or (e.status_tag == "Connected" and is_verified_free)
            )
            return (
                0 if ready_now else (1 if is_verified_free else 2),
                1 if _is_utility_non_chat(e.model_id) else 0,
                0 if e.adapter_supported else 1,
                0 if _is_coding_family(e.model_id) else 1,
                0 if e.tool_calling else 1,
                0 if e.reasoning else 1,
                0 if e.status_tag in ("Free — No key", "Local", "Connected") else 1,
                -e.context_window,
                e.display_name.lower(),
            )

        entries.sort(key=_rank_key)
        return cls(
            entries=entries,
            free_only=free_only,
            filter_tab="free" if free_only else "all",
        )

    def filtered(self) -> list[ModelPickerEntry]:
        items = [e for e in self.entries if not _is_utility_non_chat(e.model_id)]
        if self.filter_tab == "free" or (self.free_only and self.filter_tab == "free"):
            items = [
                e
                for e in items
                if e.adapter_supported
                and (e.is_local or e.pricing_label == "FREE ($0.00)")
            ]
        elif self.filter_tab == "connected":
            items = [e for e in items if e.status_tag in ("Connected", "Local", "Free — No key")]
        elif self.filter_tab == "local":
            items = [e for e in items if e.is_local]
        elif self.filter_tab == "verified":
            items = [
                e
                for e in items
                if e.verification_status in ("verified", "coding_verified", "tool_calling_verified")
            ]
        q = self.query.strip().lower()
        if not q:
            return items
        return [
            e
            for e in items
            if q in e.display_name.lower() or q in e.status_tag.lower() or q in e.provider_id.lower()
        ]

    def move_up(self) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = (self.selected_idx - 1) % len(items)

    def move_down(self) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = (self.selected_idx + 1) % len(items)

    def page_up(self, page_size: int = 8) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = max(0, self.selected_idx - page_size)

    def page_down(self, page_size: int = 8) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = min(len(items) - 1, self.selected_idx + page_size)

    def move_home(self) -> None:
        self.selected_idx = 0
        self.scroll_offset = 0

    def move_end(self) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = len(items) - 1

    def visible_window(self, max_visible: int = 8) -> tuple[list[ModelPickerEntry], int, int]:
        vis, start, clamped = _compute_window(
            self.filtered(), self.selected_idx, self.scroll_offset, max_visible
        )
        self.scroll_offset = start
        self.selected_idx = clamped
        return vis, start, clamped

    def selected(self) -> ModelPickerEntry | None:
        items = self.filtered()
        if not items:
            return None
        return items[min(self.selected_idx, len(items) - 1)]


@dataclass
class SessionPickerState:
    sessions: list[SessionSummary] = field(default_factory=list)
    query: str = ""
    selected_idx: int = 0
    scroll_offset: int = 0

    def set_query(self, query: str) -> None:
        self.query = query
        self.selected_idx = 0
        self.scroll_offset = 0

    def filtered(self) -> list[SessionSummary]:
        q = self.query.strip().lower()
        if not q:
            return self.sessions
        return [s for s in self.sessions if q in s.goal.lower() or q in s.session_id.lower()]

    def move_up(self) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = (self.selected_idx - 1) % len(items)

    def move_down(self) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = (self.selected_idx + 1) % len(items)

    def page_up(self, page_size: int = 8) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = max(0, self.selected_idx - page_size)

    def page_down(self, page_size: int = 8) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = min(len(items) - 1, self.selected_idx + page_size)

    def move_home(self) -> None:
        self.selected_idx = 0
        self.scroll_offset = 0

    def move_end(self) -> None:
        items = self.filtered()
        if items:
            self.selected_idx = len(items) - 1

    def visible_window(self, max_visible: int = 8) -> tuple[list[SessionSummary], int, int]:
        vis, start, clamped = _compute_window(
            self.filtered(), self.selected_idx, self.scroll_offset, max_visible
        )
        self.scroll_offset = start
        self.selected_idx = clamped
        return vis, start, clamped

    def selected(self) -> SessionSummary | None:
        items = self.filtered()
        if not items:
            return None
        return items[min(self.selected_idx, len(items) - 1)]


@dataclass
class ProviderManagerItem:
    provider_id: str
    name: str
    status: Literal["keyless", "connected", "local", "needs_key"]
    api_key_env: str
    signup_url: str
    free_tier: bool


@dataclass
class ProviderManagerState:
    items: list[ProviderManagerItem] = field(default_factory=list)
    selected_idx: int = 0
    scroll_offset: int = 0

    @classmethod
    def from_registry(cls, registry: ProviderRegistry) -> "ProviderManagerState":
        items: list[ProviderManagerItem] = []
        for p in registry.list_providers():
            if not (p.free_tier_available or p.is_local or p.is_configured()):
                continue
            if p.is_local:
                st: Literal["keyless", "connected", "local", "needs_key"] = "local"
            elif not p.requires_api_key:
                st = "keyless"
            elif p.is_configured():
                st = "connected"
            else:
                st = "needs_key"
            items.append(
                ProviderManagerItem(
                    provider_id=p.id,
                    name=p.name,
                    status=st,
                    api_key_env=p.api_key_env or "",
                    signup_url=p.signup_url,
                    free_tier=p.free_tier_available or p.is_local or not p.requires_api_key,
                )
            )
        order = {"keyless": 0, "connected": 1, "local": 2, "needs_key": 3}
        items.sort(key=lambda x: (order[x.status], x.name.lower()))
        return cls(items=items)

    def move_up(self) -> None:
        if self.items:
            self.selected_idx = (self.selected_idx - 1) % len(self.items)

    def move_down(self) -> None:
        if self.items:
            self.selected_idx = (self.selected_idx + 1) % len(self.items)

    def selected(self) -> ProviderManagerItem | None:
        if not self.items:
            return None
        return self.items[min(self.selected_idx, len(self.items) - 1)]

    def visible_window(self, max_visible: int = 10) -> tuple[list[ProviderManagerItem], int, int]:
        vis, start, clamped = _compute_window(self.items, self.selected_idx, self.scroll_offset, max_visible)
        self.scroll_offset = start
        self.selected_idx = clamped
        return vis, start, clamped


@dataclass
class ApprovalDialogState:
    """Polished approval card defaulting to the safest selection (Reject)."""

    tool_name: str
    operation_preview: str
    cwd: str
    relevant_files: list[str]
    purpose: str
    impact: str
    policy_note: str
    selected_option: Literal["approve", "reject", "details"] = "reject"
    show_details: bool = False
    raw_arguments: dict[str, Any] = field(default_factory=dict)

    def cycle_next(self) -> None:
        order: tuple[Literal["approve", "reject", "details"], ...] = ("approve", "reject", "details")
        idx = (order.index(self.selected_option) + 1) % len(order)
        self.selected_option = order[idx]

    def cycle_prev(self) -> None:
        order: tuple[Literal["approve", "reject", "details"], ...] = ("approve", "reject", "details")
        idx = (order.index(self.selected_option) - 1) % len(order)
        self.selected_option = order[idx]
