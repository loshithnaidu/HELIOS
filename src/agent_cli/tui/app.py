"""Event-driven HELIOS TUI v2 interactive application."""

from __future__ import annotations

import asyncio
import os
import sys
import webbrowser
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.live import Live

from agent_cli.core.code_graph import CodeIntelligenceMap
from agent_cli.core.credentials import CredentialStore
from agent_cli.core.decisions import DecisionArchaeology
from agent_cli.core.dream import DreamModeAnalyzer
from agent_cli.core.learning import AdaptiveLearningEngine
from agent_cli.core.loop import AgentEvent, AgentLoop
from agent_cli.core.mission_control import MissionState
from agent_cli.core.missions import MissionEngine
from agent_cli.core.models_dev import ModelsDevCatalog
from agent_cli.core.nvidia_onboarding import (
    NVIDIA_API_KEY_ENV,
    NVIDIA_API_KEY_URL,
    NVIDIA_EXPLORE_URL,
    NVIDIA_PROVIDER_ID,
    NvidiaOnboardingStore,
    NvidiaVerifyResult,
    validate_nvidia_key_format,
    verify_nvidia_api_key_sync,
)
from agent_cli.core.prediction import PredictiveThinkingEngine
from agent_cli.core.providers import ProviderConfigStore, ProviderRegistry
from agent_cli.core.reflection import SelfReflectionEngine
from agent_cli.core.router import ModelSpec, ProviderKind, TaskRole, _adapter_to_provider_kind
from agent_cli.core.usage_limits import UsageTracker
from agent_cli.core.verification import verify_model_live
from agent_cli.storage.intelligence_db import IntelligenceDB
from agent_cli.storage.sessions import SessionStore
from agent_cli.tools.mascot_bridge import MascotBridge
from agent_cli.tui.popups import (
    ApprovalDialogState,
    ConnectKeyState,
    ModelPickerEntry,
    ModelPickerState,
    NvidiaWelcomeState,
    ProviderManagerState,
)
from agent_cli.tui.renderer import render_tui_v2
from agent_cli.tui.state import TUIStateManager


class HeliosTUIApp:
    """Non-blocking, keyboard-driven Rich Live TUI v2 wrapping ``AgentLoop``."""

    def __init__(
        self,
        *,
        loop: AgentLoop,
        console: Console,
        session_id: str = "interactive",
        session_store: SessionStore | None = None,
        mascot_bridge: MascotBridge | None = None,
        provider_config_store: ProviderConfigStore | None = None,
        credential_store: CredentialStore | None = None,
        onboarding_store: NvidiaOnboardingStore | None = None,
        nvidia_verifier: Any | None = None,
    ) -> None:
        self.loop = loop
        self.console = console
        self.session_store = session_store or SessionStore(loop.workspace_root)
        self.mascot_bridge = mascot_bridge or MascotBridge()
        self.provider_config_store = provider_config_store or ProviderConfigStore()
        self.credential_store = credential_store or CredentialStore()
        self.onboarding_store = onboarding_store or NvidiaOnboardingStore()
        self._nvidia_verifier = nvidia_verifier or verify_nvidia_api_key_sync
        self.intelligence_db = IntelligenceDB(loop.workspace_root)
        self.decisions = DecisionArchaeology(self.intelligence_db)
        self.learning = AdaptiveLearningEngine(self.intelligence_db)
        self.predictor = PredictiveThinkingEngine(loop.workspace_root)
        self.code_map = CodeIntelligenceMap(loop.workspace_root)
        self.missions = MissionEngine(loop.workspace_root)
        self.dream = DreamModeAnalyzer(loop.workspace_root)
        self.reflection = SelfReflectionEngine()

        coding_spec = loop.router.spec_for(TaskRole.CODING)
        pricing_known = (
            coding_spec.is_local
            or coding_spec.input_cost_per_1m > 0
            or coding_spec.output_cost_per_1m > 0
        )
        self.state = TUIStateManager(
            session_id=session_id,
            mode=loop.mode,
            model_name=coding_spec.model,
            provider_name=coding_spec.provider.value,
            pricing_known=pricing_known,
        )
        self.state.workspace_label = str(loop.workspace_root)
        self._active_task: asyncio.Task[Any] | None = None
        self._cancel_event: asyncio.Event | None = None
        self._approval_future: asyncio.Future[bool] | None = None
        self._should_exit = False

        # Wire loop callbacks into TUIStateManager
        self.loop.event_callback = self._on_agent_event
        self.loop.approval_callback = self._on_approval_request
        self.loop.router.billable_consent_cb = self._on_billable_consent
        self.refresh_sidebar_data()

    def refresh_sidebar_data(self) -> None:
        """Refresh local sidebar stats and provider states with ZERO network calls."""
        try:
            self.state.sidebar_usage = UsageTracker().format_dashboard()
        except Exception:
            self.state.sidebar_usage = {}
        try:
            reg = ProviderRegistry()
            rows: list[tuple[str, str]] = []
            for p in reg.list_providers():
                if not (p.free_tier_available or p.is_local or p.is_configured()):
                    continue
                if p.is_local:
                    st = "Local"
                elif not p.requires_api_key:
                    st = "Keyless"
                elif p.is_configured():
                    st = "Connected"
                else:
                    st = "Key required"
                rows.append((p.name, st))
            order = {"Connected": 0, "Keyless": 1, "Local": 2, "Key required": 3}
            active_pid = self.state.provider_name.lower()
            rows.sort(
                key=lambda r: (
                    0 if r[0].lower().startswith(active_pid) or active_pid in r[0].lower() else 1,
                    order.get(r[1], 9),
                    r[0].lower(),
                )
            )
            self.state.sidebar_providers = rows
        except Exception:
            self.state.sidebar_providers = []

    def _on_agent_event(self, event: AgentEvent) -> None:
        self.state.total_tokens = self.loop.energy.total_tokens
        if self.loop.energy.unknown_pricing_calls > 0:
            self.state.pricing_known = False
            self.state.known_cost_usd = None
        else:
            self.state.known_cost_usd = self.loop.energy.known_cost_usd
        self.state.elapsed_seconds = self.loop.energy.elapsed_seconds
        self.state.handle_event(event)
        self.mascot_bridge.on_agent_event(event.type, event.data)

    async def _on_approval_request(self, tc: Any) -> bool:
        loop_ev = asyncio.get_running_loop()
        self._approval_future = loop_ev.create_future()
        args = tc.arguments if isinstance(tc.arguments, dict) else {}
        files = [str(args["path"])] if "path" in args else []
        preview = (
            f"{tc.name}({args.get('command') or args.get('path') or ''})"
        )
        self.state.approval_dialog = ApprovalDialogState(
            tool_name=tc.name,
            operation_preview=preview,
            cwd=str(self.loop.workspace_root),
            relevant_files=files,
            purpose=f"Execute {tc.name} as part of current task.",
            impact="Modifies workspace files or runs command." if tc.name in ("edit_file", "run_shell") else "Read-only",
            policy_note=f"Policy: {self.loop.approval_policy}",
            raw_arguments=args,
        )
        self.state.active_popup = "approval"
        try:
            return await self._approval_future
        finally:
            self.state.approval_dialog = None
            if self.state.active_popup == "approval":
                self.state.active_popup = "none"
            self._approval_future = None

    async def _on_billable_consent(self, spec: ModelSpec) -> bool:
        """Prompt explicit TUI approval before the first paid inference request."""
        loop_ev = asyncio.get_running_loop()
        self._approval_future = loop_ev.create_future()
        cost_txt = (
            f"${spec.input_cost_per_1m:.2f} in / ${spec.output_cost_per_1m:.2f} out per 1M tok"
            if (spec.input_cost_per_1m > 0 or spec.output_cost_per_1m > 0)
            else "API key / potentially billable"
        )
        self.state.approval_dialog = ApprovalDialogState(
            tool_name="paid_model",
            operation_preview=f"{spec.provider.value}/{spec.model}",
            cwd=str(self.loop.workspace_root),
            relevant_files=[],
            purpose=f"Authorize paid model request ({cost_txt}).",
            impact="May incur provider charges on your API account.",
            policy_note="Default budget is ₹0. Paid inference requires explicit approval.",
            raw_arguments={"provider": spec.provider.value, "model": spec.model, "pricing": cost_txt},
        )
        self.state.active_popup = "approval"
        try:
            return await self._approval_future
        finally:
            self.state.approval_dialog = None
            if self.state.active_popup == "approval":
                self.state.active_popup = "none"
            self._approval_future = None

    def execute_palette_action(self, action_id: str) -> None:
        self.state.active_popup = "none"
        if action_id == "toggle_mode":
            self.loop.mode = "plan" if self.loop.mode == "act" else "act"
            self.state.mode = self.loop.mode
            self.state.add_notice(f"Switched to {self.loop.mode.upper()} mode.")
        elif action_id == "view_diff":
            try:
                self.state.diff_text = self.loop.checkpoints.diff_checkpoint()
            except ValueError as exc:
                self.state.diff_text = str(exc)
            self.state.active_popup = "diff"
        elif action_id == "rewind":
            self._submit_user_text("Undo the last task")
        elif action_id == "project_context":
            dna = self.loop.project_dna.relevant_context_for(self.loop.memory.state.goal or "overview")
            self.state.add_notice(dna or "(no Project DNA indexed yet)")
        elif action_id == "task_usage":
            self.state.add_notice(self.loop.energy.format_energy_report())
        elif action_id == "toggle_mascot":
            self.state.show_mascot_expanded = not self.state.show_mascot_expanded
        elif action_id == "toggle_theme":
            self.state.theme_name = (
                "terminal-native" if self.state.theme_name == "helios-dark" else "helios-dark"
            )
        elif action_id == "toggle_tools":
            self.state.toggle_tools_expanded()
        elif action_id == "switch_model":
            reg = ProviderRegistry()
            cat = ModelsDevCatalog(workspace_root=self.loop.workspace_root, registry=reg)
            cached = []
            env = cat._read_cache_envelope()
            if env is not None:
                try:
                    from agent_cli.core.models_dev import _parse_catalog_payload

                    _, cached = _parse_catalog_payload(env["payload"], reg)
                except Exception:
                    cached = []
            self.state.model_picker = ModelPickerState.from_registry_and_catalog(
                reg, cached, free_only=True
            )
            if not cat.is_cache_fresh():
                self.state.model_picker.loading = True
                try:
                    asyncio.get_running_loop().create_task(self._refresh_models_dev_picker(cat, reg))
                except RuntimeError:
                    pass
            self.state.active_popup = "model"
        elif action_id == "resume_session":
            self.state.session_picker.sessions = self.session_store.list_sessions()
            self.state.active_popup = "sessions"
        elif action_id == "manage_providers":
            self.state.provider_manager = ProviderManagerState.from_registry(ProviderRegistry())
            self.state.active_popup = "providers"
            self.state.sync_mascot_for_popup()
        elif action_id == "nvidia_setup":
            self.open_nvidia_welcome(show_guide=False)
        elif action_id == "nvidia_catalog":
            self._open_nvidia_catalog()
        elif action_id == "cycle_routing_policy":
            order = [
                ("free_first", "Free First"),
                ("best_performance", "Best Perf"),
                ("manual", "Manual"),
                ("local_only", "Local Only"),
            ]
            cur = getattr(self.loop.router, "routing_policy", "free_first")
            ids = [k for k, _ in order]
            nxt_idx = (ids.index(cur) + 1) % len(order) if cur in ids else 0
            nxt_id, nxt_label = order[nxt_idx]
            self.loop.router.routing_policy = nxt_id
            self.state.routing_policy_label = nxt_label
            self.state.mascot_caption = f"Policy: {nxt_label}"
            self.state.add_notice(f"Routing policy switched to {nxt_label}.")
        elif action_id == "usage_dashboard":
            self.state.usage_dashboard_data = UsageTracker().format_dashboard()
            self.state.active_popup = "usage"
            self.state.sync_mascot_for_popup()
        elif action_id == "verify_active_model":
            self.state.mission_state = MissionState.TESTING
            self.state.mascot_caption = f"Verifying {self.state.model_name}"
            self.state.add_notice(
                f"Verifying {self.state.provider_name}/{self.state.model_name}..."
            )
            try:
                asyncio.get_running_loop().create_task(
                    self._run_active_model_verification(
                        self.state.provider_name, self.state.model_name
                    )
                )
            except RuntimeError:
                pass
        elif action_id == "save_session":
            sid = self.session_store.save(
                self.loop.memory, self.loop.budget, session_id=self.state.session_id
            )
            self.state.session_id = sid
            self.state.mission_state = MissionState.COMPLETED
            self.state.mascot_caption = f"Saved '{sid}'"
            self.state.add_notice(f"Session saved as '{sid}'.")
        elif action_id == "clear_chat":
            self.state.turns.clear()
            self.state.files_modified.clear()
            self.state.scroll_offset = 0
            self.state.user_scrolled_manually = False
            self.state.conflict_alert = ""
            self.state.courtroom_verdict = ""
            self.state.mission_state = MissionState.IDLE
            self.state.mascot_caption = "Fresh session ready"
            self.state.add_notice("Started a fresh conversation.")
        elif action_id == "show_help":
            self.state.active_popup = "help"
            self.state.sync_mascot_for_popup()
        elif action_id == "show_settings":
            self.state.active_popup = "settings"
            self.state.sync_mascot_for_popup()
        elif action_id == "show_about":
            self.state.active_popup = "about"
            self.state.sync_mascot_for_popup()
        elif action_id == "toggle_motion":
            self.state.reduced_motion = not self.state.reduced_motion
            self.state.mascot_caption = "Reduced motion ON" if self.state.reduced_motion else "Cursor tracking ON"
            self.state.add_notice(
                f"Reduced motion: {'ON' if self.state.reduced_motion else 'OFF'}."
            )
        elif action_id == "view_checkpoints":
            try:
                cps = self.loop.checkpoints.list_checkpoints()
                self.state.checkpoints_summary = [
                    f"{getattr(c, 'checkpoint_id', c)} · {getattr(c, 'label', getattr(c, 'task_id', ''))}"
                    for c in cps
                ]
            except Exception as exc:
                self.state.checkpoints_summary = [f"Error reading checkpoints: {exc}"]
            self.state.active_popup = "checkpoints"
            self.state.sync_mascot_for_popup()
        elif action_id == "view_lessons":
            lines: list[str] = []
            try:
                reqs = self.loop.intent_guardian.list_requirements()
                if reqs:
                    lines.append("Requirements & Constraints:")
                    for r in reqs[:10]:
                        lines.append(f"  [{r.status}] {r.id}: {r.statement}")
            except Exception:
                pass
            try:
                fails = self.loop.failure_dna.find_relevant_failures("")
                if fails:
                    lines.append("Verified Failure Lessons:")
                    for f in fails[:8]:
                        lines.append(f"  • {f.operation}: {f.resolution or f.error_message}")
            except Exception:
                pass
            self.state.lessons_summary = lines or ["(No recorded requirements or failure lessons yet.)"]
            self.state.active_popup = "lessons"
            self.state.sync_mascot_for_popup()
        elif action_id == "reindex_project":
            try:
                self.loop.project_dna.refresh()
                mods = self.loop.project_dna.get_observed_modules()
                self.state.mission_state = MissionState.COMPLETED
                self.state.mascot_caption = f"Indexed {len(mods)} module(s)"
                self.state.add_notice(f"Project DNA re-indexed ({len(mods)} observed module(s)).")
            except Exception as exc:
                self.state.mission_state = MissionState.BLOCKED
                self.state.add_notice(f"Project DNA refresh failed: {exc}")
        elif action_id == "review_changes":
            self._submit_user_text("Review the latest modified files and check for bugs or regressions.")
        elif action_id == "view_map":
            self.state.code_map_text = self.code_map.render_ascii_tree()
            self.state.active_popup = "code_map"
            self.state.sync_mascot_for_popup()
        elif action_id == "view_mission":
            self.state.mission_text = self.missions.format_status()
            self.state.active_popup = "mission"
            self.state.sync_mascot_for_popup()
        elif action_id == "export_chat":
            import time as _time

            export_dir = self.loop.workspace_root / ".agent" / "exports"
            export_dir.mkdir(parents=True, exist_ok=True)
            out_path = export_dir / f"chat_{int(_time.time())}.md"
            lines = ["# HELIOS Conversation Export\n"]
            for t in self.state.turns:
                heading = "You" if t.role == "user" else ("Notice" if t.role == "notice" else f"Helios ({t.provider_model_label or self.state.model_name})")
                lines.append(f"## {heading}\n\n{t.content}\n")
                if t.tools:
                    lines.append("Tools:\n" + "\n".join(f"- [{r.status}] {r.label}" for r in t.tools) + "\n")
            out_path.write_text("\n".join(lines), encoding="utf-8")
            self.state.mission_state = MissionState.COMPLETED
            self.state.mascot_caption = "Chat exported"
            self.state.add_notice(f"Exported conversation to {out_path}")

    async def _run_active_model_verification(self, provider_id: str, model_id: str) -> None:
        try:
            reg = ProviderRegistry()
            rec = await verify_model_live(reg, provider_id, model_id)
            detail = rec.last_error or f"coding={rec.coding_score}, tools={rec.tool_calling_ok}"
            if rec.status in ("verified", "coding_verified", "tool_calling_verified"):
                self.state.mission_state = MissionState.COMPLETED
                self.state.mascot_caption = f"Verified: {rec.status}"
            else:
                self.state.mission_state = MissionState.BLOCKED
                self.state.mascot_caption = f"Verify: {rec.status}"
            self.state.add_notice(f"Verify {rec.provider_id}/{rec.model_id}: {rec.status} ({detail})")
        except Exception as exc:
            self.state.mission_state = MissionState.BLOCKED
            self.state.mascot_caption = "Verification failed"
            self.state.add_notice(f"Verification failed: {exc}")

    async def _refresh_models_dev_picker(self, cat: ModelsDevCatalog, reg: ProviderRegistry) -> None:
        models: list[Any] = []
        try:
            try:
                await reg.discover_free_models(timeout_seconds=2.5)
            except Exception:
                pass
            try:
                _, models = await cat.load_catalog()
            except Exception:
                models = []
            keep_free = self.state.model_picker.free_only
            keep_tab = self.state.model_picker.filter_tab
            keep_query = self.state.model_picker.query
            self.state.model_picker = ModelPickerState.from_registry_and_catalog(
                reg, models, free_only=keep_free
            )
            self.state.model_picker.filter_tab = keep_tab
            self.state.model_picker.query = keep_query
        finally:
            self.state.model_picker.loading = False

    def _apply_model_selection(self, picked: ModelPickerEntry) -> None:
        """Persist and apply a ready model selection to the live router without fabricating pricing."""
        reg = ProviderRegistry()
        try:
            pdef = reg.get(picked.provider_id)
            pkind = _adapter_to_provider_kind(pdef.adapter)
            in_cost = (
                0.0
                if (picked.is_local or picked.pricing_label == "FREE ($0.00)")
                else (picked.input_cost_per_1m or 0.0)
            )
            out_cost = (
                0.0
                if (picked.is_local or picked.pricing_label == "FREE ($0.00)")
                else (picked.output_cost_per_1m or 0.0)
            )
            use_env = (
                pdef.api_key_env
                if (pdef.requires_api_key or (pdef.api_key_env and os.environ.get(pdef.api_key_env, "").strip()))
                else None
            )
            base_url = reg.resolve_base_url(pdef.id)
            if pdef.adapter == "ollama" and not base_url.endswith("/v1"):
                base_url = f"{base_url}/v1"
            new_spec = ModelSpec(
                provider=pkind,
                model=picked.model_id,
                base_url=base_url,
                api_key_env=use_env,
                context_window=picked.context_window,
                is_local=pdef.is_local,
                supports_reasoning=picked.reasoning,
                input_cost_per_1m=in_cost,
                output_cost_per_1m=out_cost,
            )
            for role in list(TaskRole):
                self.loop.router.routes[role] = new_spec
            # Prevent silent fallback to another provider (e.g. OpenAI)
            self.loop.router.fallback_chains = {}
        except Exception as exc:
            self.state.add_notice(f"Failed to switch model '{picked.provider_id}/{picked.model_id}': {exc}")
            return

        self.provider_config_store.set_provider(picked.provider_id)
        for role in list(TaskRole):
            self.provider_config_store.set_role_model(role.value, picked.provider_id, picked.model_id)
        self.state.model_name = picked.model_id
        self.state.provider_name = picked.provider_id
        self.state.pricing_known = picked.pricing_known
        self.state.add_notice(f"Model switched to {picked.provider_id}/{picked.model_id} ({picked.access_category})")

    def _submit_user_text(self, text: str) -> None:
        if not text:
            return
        if text in ("/exit", "/quit"):
            self._should_exit = True
            return
        if text == "/plan":
            self.loop.mode = "plan"
            self.state.mode = "plan"
            self.state.add_notice("Switched to PLAN mode (read-only).")
            return
        if text == "/act":
            self.loop.mode = "act"
            self.state.mode = "act"
            self.state.add_notice("Switched to BUILD mode.")
            return
        if text == "/diff":
            self.execute_palette_action("view_diff")
            return
        if text == "/cost":
            self.execute_palette_action("task_usage")
            return
        if text == "/usage":
            self.execute_palette_action("usage_dashboard")
            return
        if text == "/providers":
            self.execute_palette_action("manage_providers")
            return
        if text == "/policy":
            self.execute_palette_action("cycle_routing_policy")
            return
        if text == "/save":
            self.execute_palette_action("save_session")
            return
        if text == "/clear":
            self.execute_palette_action("clear_chat")
            return
        if text == "/help":
            self.execute_palette_action("show_help")
            return
        if text == "/checkpoints":
            self.execute_palette_action("view_checkpoints")
            return
        if text == "/lessons":
            self.execute_palette_action("view_lessons")
            return
        if text == "/index":
            self.execute_palette_action("reindex_project")
            return
        if text == "/review":
            self.execute_palette_action("review_changes")
            return
        if text == "/motion":
            self.execute_palette_action("toggle_motion")
            return
        if text == "/settings":
            self.execute_palette_action("show_settings")
            return
        if text == "/about":
            self.execute_palette_action("show_about")
            return
        if text == "/dna":
            self.execute_palette_action("project_context")
            return
        if text == "/decisions":
            recs = self.decisions.list_recent(limit=10)
            msg = "\n".join(f"[{r.id}] {r.topic}: {r.decision}" for r in recs) if recs else "No decisions recorded yet."
            self.state.add_notice(msg)
            return
        if text.startswith("/why "):
            self.state.add_notice(self.decisions.why(text[5:].strip()))
            return
        if text == "/learn" or text == "/learning stats":
            self.state.add_notice(f"Learning stats: {self.learning.stats()}")
            return
        if text == "/learning on":
            self.learning.enabled = True
            self.state.add_notice("Adaptive learning enabled (recommendation mode).")
            return
        if text == "/learning off":
            self.learning.enabled = False
            self.state.add_notice("Adaptive learning disabled.")
            return
        if text == "/learning reset":
            self.learning.reset()
            self.state.add_notice("Adaptive learning history cleared.")
            return
        if text.startswith("/predict "):
            pr = self.predictor.analyze(text[9:].strip())
            self.state.add_notice(
                f"Predicted strategy: {pr.selected_strategy} | Files: {', '.join(pr.estimated_files) or 'none'} | {pr.evidence}"
            )
            return
        if text == "/map":
            self.execute_palette_action("view_map")
            return
        if text == "/export":
            self.execute_palette_action("export_chat")
            return
        if text == "/nvidia":
            self.open_nvidia_welcome(show_guide=False)
            return
        if text == "/free-models":
            self._open_nvidia_catalog()
            return
        if text.startswith("/impact "):
            target = text[8:].strip()
            imp = self.code_map.impact_analysis(target)
            self.state.add_notice(f"Impact for {target}: {', '.join(imp) if imp else 'no static dependents found'}")
            return
        if text.startswith("/inspect "):
            self.state.add_notice(self.code_map.inspect_module(text[9:].strip()))
            return
        if text == "/mission status":
            self.execute_palette_action("view_mission")
            return
        if text == "/mission pause":
            self.missions.set_status("paused")
            self.state.add_notice(self.missions.format_status())
            return
        if text == "/mission resume":
            self.missions.set_status("active")
            self.state.add_notice(self.missions.format_status())
            return
        if text == "/mission cancel":
            self.missions.set_status("cancelled")
            self.state.add_notice(self.missions.format_status())
            return
        if text.startswith("/mission "):
            self.missions.create(text[9:].strip())
            self.state.add_notice(self.missions.format_status())
            return
        if text == "/dream on":
            self.dream.enabled = True
            self.dream.analyze()
            self.state.add_notice(self.dream.format_report())
            return
        if text == "/dream off":
            self.dream.enabled = False
            self.state.add_notice("Dream Mode turned OFF.")
            return
        if text == "/dream report":
            self.state.add_notice(self.dream.format_report())
            return
        if text == "/economy":
            self.execute_palette_action("usage_dashboard")
            return

        if self._active_task is not None and not self._active_task.done():
            self.state.add_notice("A task is still running. Press Ctrl+C to cancel it first.")
            return

        self.state.add_user_message(text)
        self._cancel_event = asyncio.Event()
        self._active_task = asyncio.create_task(self._run_agent_turn(text, self._cancel_event))

    async def _run_agent_turn(self, text: str, cancel_event: asyncio.Event) -> None:
        import time as _time

        t0 = _time.monotonic()
        ok = False
        rl = False
        try:
            res = await self.loop.run(text, stream_tokens=True, cancel_event=cancel_event)
            ok = res.status == "done"
            if self.state.turns and self.state.turns[-1].role == "assistant":
                if not self.state.turns[-1].content.strip() and res.final_response:
                    self.state.turns[-1].content = res.final_response
        except Exception as exc:
            rl = "429" in str(exc)
            self.state.add_notice(f"Error: {exc}")
        finally:
            elapsed_ms = (_time.monotonic() - t0) * 1000.0
            try:
                UsageTracker().record_request(
                    provider_id=self.state.provider_name,
                    model_id=self.state.model_name,
                    success=ok,
                    rate_limited=rl,
                    tokens=self.loop.energy.total_tokens,
                    latency_ms=elapsed_ms,
                    cost_usd=self.loop.energy.known_cost_usd or 0.0,
                )
            except Exception:
                pass
            try:
                self.intelligence_db.record_outcome(
                    task_type=self.loop.mode,
                    provider_id=self.state.provider_name,
                    model_id=self.state.model_name,
                    completed=ok,
                    retries=self.loop.energy.retries,
                    tokens_used=self.loop.energy.total_tokens,
                    duration_ms=elapsed_ms,
                )
            except Exception:
                pass
            self.refresh_sidebar_data()

    def _log_input_debug(
        self,
        *,
        raw: str,
        key: str | None,
        scroll_before: int,
        draft_before: str,
        hist_before: int,
    ) -> None:
        if os.environ.get("HELIOS_DEBUG_INPUT") != "1":
            return
        source = "mouse" if key in ("WHEEL_UP", "WHEEL_DOWN") else "keyboard"
        draft_after = self.state.composer.text
        log_path = self.loop.workspace_root / ".agent" / "logs" / "input_debug.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = (
            f"raw={raw!r} decoded={key} source={source} focus={self.state.focus_area} "
            f"scroll={scroll_before}->{self.state.scroll_offset} "
            f"draft_len={len(draft_before)}->{len(draft_after)} draft_changed={draft_before != draft_after} "
            f"hist={hist_before}->{self.state.composer.history_idx}\n"
        )
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(entry)

    def handle_key(self, key: str) -> None:
        """Process a normalized key token (testable without raw terminal I/O)."""
        scroll_before = self.state.scroll_offset
        draft_before = self.state.composer.text
        hist_before = self.state.composer.history_idx
        self._handle_key_inner(key)
        self._log_input_debug(
            raw=key,
            key=key,
            scroll_before=scroll_before,
            draft_before=draft_before,
            hist_before=hist_before,
        )

    def _handle_key_inner(self, key: str) -> None:
        # Popup handling first
        if self.state.active_popup == "approval" and self.state.approval_dialog is not None:
            dlg = self.state.approval_dialog
            if key in ("LEFT", "UP"):
                dlg.cycle_prev()
            elif key in ("RIGHT", "DOWN", "TAB"):
                dlg.cycle_next()
            elif key == "ENTER":
                if dlg.selected_option == "details":
                    dlg.show_details = not dlg.show_details
                elif self._approval_future and not self._approval_future.done():
                    self._approval_future.set_result(dlg.selected_option == "approve")
            elif key == "ESC":
                if self._approval_future and not self._approval_future.done():
                    self._approval_future.set_result(False)
            return

        # Direct sidebar navigation hotkeys (Alt+1..6) work from any non-approval view
        alt_nav = {
            "ALT_1": "chat",
            "ALT_2": "switch_model",
            "ALT_3": "manage_providers",
            "ALT_4": "usage_dashboard",
            "ALT_5": "show_settings",
            "ALT_6": "show_about",
        }
        if key in alt_nav:
            target_action = alt_nav[key]
            if target_action == "chat":
                self.state.active_popup = "none"
                self.state.sync_mascot_for_popup()
            else:
                self.execute_palette_action(target_action)
            return

        if self.state.active_popup == "palette":
            if key in ("ESC", "CTRL_P"):
                self.state.active_popup = "none"
            elif key == "UP":
                self.state.palette.move_up()
            elif key == "DOWN":
                self.state.palette.move_down()
            elif key == "PGUP":
                self.state.palette.page_up()
            elif key == "PGDN":
                self.state.palette.page_down()
            elif key == "HOME":
                self.state.palette.move_home()
            elif key == "END":
                self.state.palette.move_end()
            elif key == "ENTER":
                act = self.state.palette.selected_action()
                if act:
                    self.execute_palette_action(act.id)
            elif key == "BACKSPACE":
                self.state.palette.set_query(self.state.palette.query[:-1])
            elif len(key) == 1 and key.isprintable():
                self.state.palette.set_query(self.state.palette.query + key)
            return

        if self.state.active_popup == "model":
            if key in ("ESC", "CTRL_P"):
                self.state.active_popup = "none"
            elif key == "CTRL_F":
                self.state.model_picker.toggle_free_only()
            elif key == "TAB":
                self.state.model_picker.cycle_filter_tab()
            elif key == "UP":
                self.state.model_picker.move_up()
            elif key == "DOWN":
                self.state.model_picker.move_down()
            elif key == "PGUP":
                self.state.model_picker.page_up()
            elif key == "PGDN":
                self.state.model_picker.page_down()
            elif key == "HOME":
                self.state.model_picker.move_home()
            elif key == "END":
                self.state.model_picker.move_end()
            elif key == "ENTER":
                picked = self.state.model_picker.selected()
                if picked and picked.status_tag == "Local — Not installed":
                    self.state.add_notice(
                        f"{picked.model_id} is not installed locally. Run 'ollama pull {picked.model_id}' first."
                    )
                    self.state.active_popup = "none"
                elif picked and picked.status_tag in ("Not connected", "Free tier — Key"):
                    reg = ProviderRegistry()
                    try:
                        pdef = reg.get(picked.provider_id)
                        env_var = pdef.api_key_env or ""
                        pname = pdef.name
                        surl = pdef.signup_url
                    except KeyError:
                        env_var = picked.api_key_env or ""
                        pname = picked.provider_id
                        surl = picked.signup_url
                    if env_var:
                        self.state.connect_key = ConnectKeyState(
                            provider_id=picked.provider_id,
                            provider_name=pname,
                            model_id=picked.model_id,
                            api_key_env=env_var,
                            signup_url=surl,
                        )
                        self.state.active_popup = "connect_key"
                    else:
                        self.state.add_notice(f"{picked.provider_id} requires configuration.")
                        self.state.active_popup = "none"
                elif picked and picked.adapter_supported:
                    self._apply_model_selection(picked)
                    self.state.active_popup = "none"
                elif picked:
                    self.state.add_notice(f"'{picked.model_id}' is catalog-only (no HELIOS adapter).")
                    self.state.active_popup = "none"
            elif key == "BACKSPACE":
                self.state.model_picker.set_query(self.state.model_picker.query[:-1])
            elif len(key) == 1 and key.isprintable():
                self.state.model_picker.set_query(self.state.model_picker.query + key)
            return

        if self.state.active_popup == "nvidia_welcome":
            nw = self.state.nvidia_welcome
            if key == "ESC":
                self.onboarding_store.mark_dismissed("esc")
                self.state.active_popup = "none"
                self.state.sync_mascot_for_popup()
            elif key == "UP":
                nw.move_up()
            elif key == "DOWN":
                nw.move_down()
            elif key in ("g", "G"):
                nw.show_guide = not nw.show_guide
            elif key == "ENTER":
                aid = nw.selected_action_id()
                if aid == "get_key":
                    try:
                        webbrowser.open(NVIDIA_API_KEY_URL)
                        nw.status_message = "Opened NVIDIA API key page in your default browser."
                    except Exception:
                        nw.status_message = f"Open manually: {NVIDIA_API_KEY_URL}"
                    nw.show_guide = True
                elif aid == "explore":
                    self._open_nvidia_catalog()
                    nw.status_message = "Opened NVIDIA API Catalog in your default browser."
                elif aid == "connect":
                    self.open_nvidia_connect_key()
                elif aid == "later":
                    self.onboarding_store.mark_dismissed("later")
                    self.state.active_popup = "none"
                    self.state.sync_mascot_for_popup()
                elif aid == "dismiss":
                    self.onboarding_store.mark_dismissed("dont_show_again")
                    self.state.active_popup = "none"
                    self.state.sync_mascot_for_popup()
            return

        if self.state.active_popup == "connect_key":
            ck = self.state.connect_key
            if key == "ESC":
                target_back = ck.return_popup or "model"
                self.state.connect_key = ConnectKeyState()
                self.state.active_popup = target_back  # type: ignore[assignment]
                self.state.sync_mascot_for_popup()
            elif key == "TAB":
                ck.remember_key = not ck.remember_key
            elif key == "CTRL_O":
                if ck.signup_url:
                    webbrowser.open(ck.signup_url)
            elif key == "BACKSPACE":
                ck.key_input = ck.key_input[:-1]
                ck.error_message = ""
                ck.verification_status = ""
                ck.verification_message = ""
            elif key == "ENTER":
                secret = ck.key_input.strip()
                if not secret:
                    ck.error_message = "Paste an API key or press Esc to go back."
                    return
                if ck.provider_id == NVIDIA_PROVIDER_ID:
                    ok_fmt, fmt_err = validate_nvidia_key_format(secret)
                    if not ok_fmt:
                        ck.verification_status = "Invalid key"
                        ck.verification_message = ""
                        ck.error_message = fmt_err
                        return
                verify_note = ""
                verify_ok = True
                if ck.provider_id == NVIDIA_PROVIDER_ID:
                    vres: NvidiaVerifyResult = self._nvidia_verifier(secret)
                    ck.verification_status = vres.state
                    ck.verification_message = vres.message
                    verify_ok = vres.ok
                    verify_note = f" | Verification: {vres.state}"
                    if vres.models:
                        self.state.nvidia_welcome.discovered_models = [
                            (m.id, m.access_label) for m in vres.models[:15]
                        ]
                    if not vres.ok and vres.state in ("Invalid key", "Access denied"):
                        ck.key_input = ""
                        ck.error_message = vres.message
                        return
                remember_note = "session only"
                if ck.api_key_env:
                    os.environ[ck.api_key_env] = secret
                    if ck.remember_key:
                        try:
                            if self.credential_store.save_key(ck.api_key_env, secret):
                                remember_note = "saved to Windows Credential Manager"
                            else:
                                remember_note = "session only (credential store unavailable)"
                        except Exception as exc:
                            remember_note = f"session only (save failed: {type(exc).__name__})"
                # Clear sensitive key from UI state immediately
                target_pid = ck.provider_id
                target_mid = ck.model_id
                self.state.connect_key = ConnectKeyState()
                if target_pid == NVIDIA_PROVIDER_ID:
                    self.onboarding_store.mark_dismissed("connected")
                # Refresh picker entries so all models for this provider show Connected
                reg = ProviderRegistry()
                cat = ModelsDevCatalog(workspace_root=self.loop.workspace_root, registry=reg)
                cached: list[Any] = []
                env = cat._read_cache_envelope()
                if env is not None:
                    try:
                        from agent_cli.core.models_dev import _parse_catalog_payload

                        _, cached = _parse_catalog_payload(env["payload"], reg)
                    except Exception:
                        cached = []
                keep_tab = self.state.model_picker.filter_tab
                keep_query = self.state.model_picker.query
                self.state.model_picker = ModelPickerState.from_registry_and_catalog(
                    reg, cached, free_only=(keep_tab == "free")
                )
                self.state.model_picker.filter_tab = keep_tab
                self.state.model_picker.set_query(keep_query)
                matched = next(
                    (e for e in self.state.model_picker.entries if e.provider_id == target_pid and e.model_id == target_mid),
                    None,
                )
                self.refresh_sidebar_data()
                if matched:
                    self._apply_model_selection(matched)
                    self.state.add_notice(f"Credentials for {target_pid}: {remember_note}{verify_note}.")
                elif verify_ok:
                    self.state.add_notice(f"Connected {target_pid} ({remember_note}{verify_note}).")
                else:
                    self.state.add_notice(f"Saved credentials for {target_pid} ({remember_note}{verify_note}).")
                self.state.active_popup = "none"
                self.state.sync_mascot_for_popup()
            elif len(key) == 1 and key.isprintable():
                ck.key_input += key
                ck.error_message = ""
                ck.verification_status = ""
                ck.verification_message = ""
            return

        if self.state.active_popup == "sessions":
            if key in ("ESC", "CTRL_P"):
                self.state.active_popup = "none"
            elif key == "UP":
                self.state.session_picker.move_up()
            elif key == "DOWN":
                self.state.session_picker.move_down()
            elif key == "PGUP":
                self.state.session_picker.page_up()
            elif key == "PGDN":
                self.state.session_picker.page_down()
            elif key == "HOME":
                self.state.session_picker.move_home()
            elif key == "END":
                self.state.session_picker.move_end()
            elif key == "ENTER":
                sess = self.state.session_picker.selected()
                if sess:
                    mem, bud = self.session_store.load(sess.session_id)
                    self.loop.memory = mem
                    self.loop.budget = bud
                    self.state.session_id = sess.session_id
                    self.state.add_notice(f"Resumed session {sess.session_id}: {sess.goal}")
                self.state.active_popup = "none"
            elif key == "BACKSPACE":
                self.state.session_picker.set_query(self.state.session_picker.query[:-1])
            elif len(key) == 1 and key.isprintable():
                self.state.session_picker.set_query(self.state.session_picker.query + key)
            return

        if self.state.active_popup == "providers":
            pm = self.state.provider_manager
            if key in ("ESC", "CTRL_P"):
                self.state.active_popup = "none"
            elif key == "UP":
                pm.move_up()
                self.state.set_mascot_look(0, -1)
            elif key == "DOWN":
                pm.move_down()
                self.state.set_mascot_look(0, 1)
            elif key in ("d", "D"):
                item = pm.selected()
                if item and item.api_key_env and item.status == "connected":
                    removed = self.credential_store.delete_key(item.api_key_env)
                    os.environ.pop(item.api_key_env, None)
                    self.state.provider_manager = ProviderManagerState.from_registry(ProviderRegistry())
                    suffix = " (removed from Windows Credential Manager)" if removed else " (cleared session key)"
                    self.state.add_notice(f"Disconnected {item.name}{suffix}.")
            elif key == "ENTER":
                item = pm.selected()
                if item and item.status == "needs_key" and item.api_key_env:
                    self.state.connect_key = ConnectKeyState(
                        provider_id=item.provider_id,
                        provider_name=item.name,
                        model_id="(all eligible models)",
                        api_key_env=item.api_key_env,
                        signup_url=item.signup_url,
                    )
                    self.state.active_popup = "connect_key"
                elif item:
                    self.state.add_notice(f"{item.name} ({item.provider_id}): {item.status}")
                    self.state.active_popup = "none"
            return

        if self.state.active_popup == "settings":
            if key in ("ESC", "ENTER", "CTRL_P"):
                self.state.active_popup = "none"
                self.state.sync_mascot_for_popup()
            elif key in ("t", "T"):
                self.execute_palette_action("toggle_theme")
                self.state.active_popup = "settings"
                self.state.sync_mascot_for_popup()
            elif key in ("m", "M"):
                self.execute_palette_action("toggle_motion")
                self.state.active_popup = "settings"
                self.state.sync_mascot_for_popup()
            elif key in ("p", "P"):
                self.execute_palette_action("cycle_routing_policy")
                self.state.active_popup = "settings"
                self.state.sync_mascot_for_popup()
            return

        if self.state.active_popup in ("usage", "help", "about", "checkpoints", "lessons", "code_map", "mission"):
            if key in ("ESC", "ENTER", "CTRL_P"):
                self.state.active_popup = "none"
                self.state.sync_mascot_for_popup()
            return

        if self.state.active_popup == "diff":
            if key == "ESC":
                self.state.active_popup = "none"
            return

        # Global keys when no popup is open
        if key == "CTRL_P":
            self.state.palette.query = ""
            self.state.palette.selected_idx = 0
            self.state.active_popup = "palette"
            return
        if key == "CTRL_C":
            if self._active_task is not None and not self._active_task.done() and self._cancel_event:
                self._cancel_event.set()
                self.state.add_notice("Cancelling active task...")
            else:
                self._should_exit = True
            return
        if key == "CTRL_E":
            self.state.toggle_tools_expanded()
            return
        if key == "PGUP":
            page = max(4, (self.console.size.height or 30) // 2)
            self.state.scroll_up(page)
            return
        if key == "PGDN":
            page = max(4, (self.console.size.height or 30) // 2)
            self.state.scroll_down(page)
            return
        if key == "WHEEL_UP":
            self.state.scroll_up(3)
            return
        if key == "WHEEL_DOWN":
            self.state.scroll_down(3)
            return
        if key == "ESC":
            if self.state.focus_area == "conversation":
                self.state.focus_area = "composer"
            else:
                self.state.composer.dismiss_suggestions()
            return
        if key == "TAB":
            if not self.state.composer.accept_suggestion():
                self.state.toggle_focus()
            return
        if key == "CTRL_J":
            self.state.composer.insert_newline()
            return
        if key == "ENTER":
            if self.state.focus_area == "conversation":
                self.state.focus_area = "composer"
                return
            submitted = self.state.composer.submit()
            self._submit_user_text(submitted)
            return
        if self.state.focus_area == "conversation":
            if key == "UP":
                self.state.scroll_up(3)
                self.state.set_mascot_look(0, -1)
                return
            if key == "DOWN":
                self.state.scroll_down(3)
                self.state.set_mascot_look(0, 1)
                return
            if key == "HOME":
                self.state.scroll_up(max(1000, self.state.last_max_scroll))
                return
            if key == "END":
                self.state.jump_to_latest()
                return
            if len(key) == 1 and key.isprintable():
                # Typing returns focus straight to composer without dropping the character
                self.state.focus_area = "composer"
                self.state.composer.insert_char(key, self.loop.workspace_root)
                self.state.update_mascot_cursor_look(
                    self.state.composer.cursor_col,
                    len(self.state.composer.lines[self.state.composer.cursor_row]),
                )
            return
        if key == "BACKSPACE":
            self.state.composer.backspace(self.loop.workspace_root)
            self.state.update_mascot_cursor_look(
                self.state.composer.cursor_col,
                len(self.state.composer.lines[self.state.composer.cursor_row]),
            )
            return
        if key == "LEFT":
            self.state.composer.move_left()
            self.state.set_mascot_look(-1, 0)
            return
        if key == "RIGHT":
            self.state.composer.move_right()
            self.state.set_mascot_look(1, 0)
            return
        if key == "HOME":
            self.state.composer.move_home()
            self.state.set_mascot_look(-1, 0)
            return
        if key == "END":
            self.state.composer.move_end()
            self.state.set_mascot_look(1, 0)
            return
        if key == "ALT_UP":
            self.state.composer.history_prev()
            return
        if key == "ALT_DOWN":
            self.state.composer.history_next()
            return
        if key == "UP":
            if self.state.user_scrolled_manually:
                self.state.scroll_up(3)
            else:
                self.state.composer.move_up()
            self.state.set_mascot_look(0, -1)
            return
        if key == "DOWN":
            if self.state.user_scrolled_manually:
                self.state.scroll_down(3)
            else:
                self.state.composer.move_down()
            self.state.set_mascot_look(0, 1)
            return
        if len(key) == 1 and key.isprintable():
            self.state.composer.insert_char(key, self.loop.workspace_root)
            self.state.update_mascot_cursor_look(
                self.state.composer.cursor_col,
                len(self.state.composer.lines[self.state.composer.cursor_row]),
            )

    def maybe_show_nvidia_welcome(self) -> bool:
        """Show the NVIDIA NIM welcome popup automatically on first launch until dismissed."""
        if not self.onboarding_store.is_dismissed:
            self.open_nvidia_welcome(show_guide=False)
            return True
        return False

    def open_nvidia_welcome(self, *, show_guide: bool = False) -> None:
        self.state.nvidia_welcome = NvidiaWelcomeState(show_guide=show_guide)
        self.state.active_popup = "nvidia_welcome"
        self.state.sync_mascot_for_popup()

    def open_nvidia_connect_key(self) -> None:
        self.state.connect_key = ConnectKeyState(
            provider_id=NVIDIA_PROVIDER_ID,
            provider_name="NVIDIA NIM",
            model_id="(select a Free Endpoint model after connecting)",
            api_key_env=NVIDIA_API_KEY_ENV,
            signup_url=NVIDIA_API_KEY_URL,
            return_popup="nvidia_welcome",
        )
        self.state.active_popup = "connect_key"
        self.state.sync_mascot_for_popup()

    def _open_nvidia_catalog(self) -> None:
        try:
            webbrowser.open(NVIDIA_EXPLORE_URL)
            self.state.add_notice(f"Opened NVIDIA API Catalog: {NVIDIA_EXPLORE_URL}")
        except Exception:
            self.state.add_notice(f"Open NVIDIA API Catalog: {NVIDIA_EXPLORE_URL}")

    async def run(self) -> None:
        """Run the interactive full-screen TUI v2 event loop."""
        self.maybe_show_nvidia_welcome()
        self.mascot_bridge.start_live()
        orig_in_mode: int | None = None
        vt_mouse_enabled = False
        stdin_handle = None
        kernel32 = None
        if sys.platform == "win32" and sys.stdin.isatty():
            try:
                import ctypes

                kernel32 = ctypes.windll.kernel32
                stdin_handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(stdin_handle, ctypes.byref(mode)):
                    orig_in_mode = int(mode.value)
                    # ENABLE_VIRTUAL_TERMINAL_INPUT (0x0200) | ENABLE_EXTENDED_FLAGS (0x0080)
                    kernel32.SetConsoleMode(stdin_handle, orig_in_mode | 0x0200)
            except Exception:
                orig_in_mode = None
        try:
            with Live(
                render_tui_v2(
                    self.state,
                    width=self.console.size.width or 100,
                    height=self.console.size.height or 30,
                ),
                console=self.console,
                screen=True,
                refresh_per_second=8,
            ) as live:
                if sys.platform == "win32" and sys.stdout.isatty():
                    try:
                        sys.stdout.write("\x1b[?1000h\x1b[?1006h")
                        sys.stdout.flush()
                        vt_mouse_enabled = True
                    except Exception:
                        pass
                tick_counter = 0
                while not self._should_exit:
                    if sys.platform == "win32" and sys.stdin.isatty():
                        import msvcrt

                        while msvcrt.kbhit():
                            ch = msvcrt.getwch()
                            key = self._decode_msvcrt_key(ch, msvcrt)
                            if key:
                                self.handle_key(key)
                    else:
                        await asyncio.sleep(0.1)

                    tick_counter += 1
                    if tick_counter % 8 == 0 and not self.state.reduced_motion:
                        self.state.mascot_tick += 1

                    live.update(
                        render_tui_v2(
                            self.state,
                            width=self.console.size.width or 100,
                            height=self.console.size.height or 30,
                        )
                    )
                    await asyncio.sleep(0.05)
        finally:
            if vt_mouse_enabled:
                try:
                    sys.stdout.write("\x1b[?1006l\x1b[?1000l")
                    sys.stdout.flush()
                except Exception:
                    pass
            if orig_in_mode is not None and kernel32 is not None and stdin_handle is not None:
                try:
                    kernel32.SetConsoleMode(stdin_handle, orig_in_mode)
                except Exception:
                    pass
            self.mascot_bridge.stop_live()

    @staticmethod
    def _decode_msvcrt_key(ch: str, msvcrt_mod: Any) -> str | None:
        if ch == "\x10":  # Ctrl+P
            return "CTRL_P"
        if ch == "\x06":  # Ctrl+F
            return "CTRL_F"
        if ch == "\x0f":  # Ctrl+O
            return "CTRL_O"
        if ch == "\x03":  # Ctrl+C
            return "CTRL_C"
        if ch == "\x05":  # Ctrl+E
            return "CTRL_E"
        if ch == "\x0a":  # Ctrl+J (newline)
            return "CTRL_J"
        if ch == "\r":
            return "ENTER"
        if ch == "\x1b":
            if not msvcrt_mod.kbhit():
                return "ESC"
            nxt = msvcrt_mod.getwch()
            if nxt == "[":
                seq = ""
                for _ in range(24):
                    if not msvcrt_mod.kbhit():
                        break
                    c = msvcrt_mod.getwch()
                    seq += c
                    if "@" <= c <= "~":
                        break
                csi_map = {
                    "A": "UP",
                    "B": "DOWN",
                    "C": "RIGHT",
                    "D": "LEFT",
                    "H": "HOME",
                    "F": "END",
                    "1~": "HOME",
                    "4~": "END",
                    "7~": "HOME",
                    "8~": "END",
                    "5~": "PGUP",
                    "6~": "PGDN",
                }
                if seq in csi_map:
                    return csi_map[seq]
                # Handle SGR mouse wheel sequences like "<64;10;10M" (up) or "<65;10;10M" (down)
                if seq.startswith("<") and seq.endswith(("M", "m")):
                    parts = seq[1:-1].split(";")
                    if parts and parts[0] == "64":
                        return "WHEEL_UP"
                    if parts and parts[0] == "65":
                        return "WHEEL_DOWN"
                # Handle Alt+Up / Alt+Down for explicit prompt history recall
                if seq == "1;3A":
                    return "ALT_UP"
                if seq == "1;3B":
                    return "ALT_DOWN"
                # Handle modified CSI navigation sequences like "1;1A", "1;2B"
                if ";" in seq and not seq.startswith("<") and seq[-1] in ("A", "B", "C", "D", "H", "F"):
                    return csi_map.get(seq[-1])
                return None
            if nxt == "O":
                if not msvcrt_mod.kbhit():
                    return None
                code = msvcrt_mod.getwch()
                ss3_map = {
                    "A": "UP",
                    "B": "DOWN",
                    "C": "RIGHT",
                    "D": "LEFT",
                    "H": "HOME",
                    "F": "END",
                }
                return ss3_map.get(code)
            if nxt in ("1", "2", "3", "4", "5", "6"):
                return f"ALT_{nxt}"
            return None
        if ch == "\t":
            return "TAB"
        if ch in ("\x08", "\x7f"):
            return "BACKSPACE"
        if ch in ("\x00", "\xe0"):
            # Extended key prefix is always followed by a scan code; reading it
            # directly avoids kbhit() races that leave 'H'/'P' in the buffer.
            ext = msvcrt_mod.getwch()
            mapping = {
                "H": "UP",
                "P": "DOWN",
                "K": "LEFT",
                "M": "RIGHT",
                "G": "HOME",
                "O": "END",
                "I": "PGUP",
                "Q": "PGDN",
                "\x98": "ALT_UP",
                "\xa0": "ALT_DOWN",
                "x": "ALT_1",
                "y": "ALT_2",
                "z": "ALT_3",
                "{": "ALT_4",
                "|": "ALT_5",
                "}": "ALT_6",
            }
            return mapping.get(ext)
        if ch.isprintable():
            return ch
        return None
