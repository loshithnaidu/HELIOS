# Phase 3 — Free Model Discovery

## Overview
Implemented in `src/agent_cli/core/discovery.py`, `src/agent_cli/core/providers.py`, and `src/agent_cli/core/models_dev.py`.

## Model Categories
`classify_model()` classifies models into:
- `coding`, `reasoning`, `instruct`, `tool_calling` (coding-eligible)
- `embedding`, `translation`, `speech`, `image_generation`, `reranking` (excluded from coding recommendations)

## Structured Metadata
`ModelMetadataRecord` tracks provider, model ID, display name, family (`detect_model_family()`), context window, authentication requirement, pricing status, coding/tool-calling/structured flags, verification status, rate-limit status, availability, and local RAM suitability (`discover_ollama_local_models()` for 16 GB RAM CPU-only Windows 11). Unknown values remain `None` or `"unknown"`.
