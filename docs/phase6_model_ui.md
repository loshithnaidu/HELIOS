# Phase 6 — Model Picker & Usage Dashboard

## Overview
Implemented in `src/agent_cli/tui/popups.py`, `src/agent_cli/tui/renderer.py`, `src/agent_cli/tui/app.py`, `src/agent_cli/core/usage_limits.py`, and `src/agent_cli/main.py`.

## Features
- `Ctrl+P` → `Switch model`: keyboard navigation (`Up`/`Down`/`PgUp`/`PgDn`/`Home`/`End`/`Tab`/search/`Enter`/`Esc`), Windows Terminal `msvcrt` + VT escape handling, scrolling window, and in-TUI masked API key onboarding (`connect_key`).
- Filter tabs: `Free`, `Connected`, `Local`, `Verified`, `All`. Non-chat utility models are excluded from coding views.
- Local usage & safety controls: `UsageTracker` & `DailyLimits` (`.agent/cache/usage_stats.json`, `.agent/cache/daily_limits.json`) plus `helios usage` and `helios limits` commands.
