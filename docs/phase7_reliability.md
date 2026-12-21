# Phase 7 — Production Reliability

## Overview
Verified in `tests/test_phases3_7_ecosystem.py`, `tests/test_routing_regression.py`, `tests/test_tui_v2_full.py`, and `tests/test_gateway_phase2.py`.

## Reliability Guarantees
- Secrets are masked in TUI onboarding (`*`), omitted from logs/verification caches, and never sent to keyless providers.
- Corrupted `~/.helios/providers.json` or `.agent/cache/*.json` files fall back cleanly to safe defaults.
- `AgentLoop` enforces tool schema validation, approval gates, loop detection, budget limits, and session save/resume (`SessionStore`).
- Paid inference requires explicit TUI approval (`_on_billable_consent`) with default selection set to Reject.
