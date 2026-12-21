# HELIOS Production & Deployment Guide

## Prerequisites
- **Python 3.11+** (tested on Python 3.12.10, Windows 11)
- **Node.js 20+** *(optional, only for standalone `helios-mascot` package)*
- **Windows Terminal** recommended for full ANSI color, Unicode box borders, and SGR mouse wheel support.

## Clean Install & Editable / Wheel Deployment
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .
```
For standalone wheel distribution:
```powershell
.\.venv\Scripts\pip.exe install build
.\.venv\Scripts\python.exe -m build
```

## Credential & Privacy Checklist
- API keys are **never** stored in `.agent/`, `~/.helios/providers.json`, logs, or source control.
- On Windows, opting into **Remember this key** stores credentials encrypted in **Windows Credential Manager** under `HELIOS:<ENV_VAR>`.
- Shell environment variables (`OPENAI_API_KEY`, `NVIDIA_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, etc.) take precedence over saved credentials.
- `.gitignore` excludes `.agent/`, `.helios/`, `.env`, `*.sqlite`, `*.log`, `.venv/`, `dist/`, `build/`, and `node_modules/`.

## Pre-Release Verification
```powershell
.\.venv\Scripts\python.exe -m compileall -q src tests
.\.venv\Scripts\python.exe -m pytest -q
npm --prefix helios-mascot test
.\.venv\Scripts\helios.exe --help
```

## Optional Diagnostics
- `$env:HELIOS_DEBUG_INPUT="1"` writes sanitized input routing diagnostics (lengths and flags only, never prompt text) to `.agent/logs/input_debug.log`. Unset for normal production runs.
