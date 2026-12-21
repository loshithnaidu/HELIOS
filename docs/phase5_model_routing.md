# Phase 5 — Intelligent Model Routing

## Overview
Implemented in `src/agent_cli/core/router.py` and `src/agent_cli/core/profiles.py`.

## Routing Policies & Safety
- `free_first` (default, ₹0), `best_performance`, `manual`, `local_only`.
- Selected provider & model persist across all `TaskRole`s (`planning`, `coding`, etc.) and restarts via `ProviderConfigStore` + `default_router_from_env()`.
- Keyless providers (`ovhcloud`, `ollama`) never inherit `OPENAI_API_KEY` or fall back to `api.openai.com`.
- `ProviderHealthMonitor` tracks timeouts, HTTP 429 `Retry-After` cooldowns, errors, and recoveries; `candidates_for()` skips cooling-down endpoints when healthy alternatives exist.
- Optional fallback (`allow_fallback=True`) emits a `fallback_used` event in `AgentLoop` without silently switching to paid models.
