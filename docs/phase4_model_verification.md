# Phase 4 — Live Model Verification

## Overview
Implemented in `src/agent_cli/core/verification.py` and exposed via `helios models <provider> --verify <model_id>`.

## Verification Checks
`verify_model_live()` tests:
1. Basic inference & instruction following
2. Multi-turn conversation continuity
3. Structured tool calling (`verify_tool_calling()`)
4. Lightweight 5-task coding benchmark (`run_coding_benchmark()`, without executing untrusted model code on host)

## Statuses & Persistence
Results persist to `.agent/cache/model_verification.json` (no secrets stored) using accurate statuses: `discovered`, `auth_required`, `not_tested`, `verified`, `coding_verified`, `tool_calling_verified`, `rate_limited`, `temporarily_unavailable`, `invalid_model`, `unsupported`, `failed`. Paid verification is blocked at ₹0 unless `--allow-paid` is passed.
