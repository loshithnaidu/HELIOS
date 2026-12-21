# Changelog

All notable changes to **HELIOS** are documented in this file.

## [0.1.0] — 2026-12-21

### Added
- **3-Column Responsive Terminal Command Center:** Wide (`120+`), medium (`80–119`), and narrow (`<80`) layouts with pinned header, pinned composer, independent line-based conversation scrolling (`PgUp`/`PgDn`, mouse wheel), `Tab` focus toggle (`Focus:Input` / `Focus:Chat`), and `Ctrl+E` collapsible tool history.
- **Direct Sidebar Navigation & TUI Popups:** `Alt+1`–`Alt+6` instant view switching (Chat, Models, Providers, Usage, Settings, About), dedicated **Code Intelligence Map** (`/map`) and **Active Mission** (`/mission status`) popups, and Markdown conversation export (`/export` → `.agent/exports/`).
- **Redesigned Animated Robot Mascot:** Rounded futuristic visor mascot with purple `H` chest badge, glowing antenna beacon, cursor-tracking eyes, state-reactive arms across all mission states, idle hero art, and clean ASCII-only fallback.
- **Universal Model Gateway & Free-First Routing:** Provider registry covering keyless, local (`ollama`, `lmstudio`, `llamacpp`, `vllm`, `localai`), free-tier cloud, and explicit-approval paid models, integrated with the Models.dev catalog cache.
- **Persistent Windows Credential Manager Auth:** Stdlib `ctypes` (`advapi32.dll`) storage with **Remember this key** toggle, session-only mode, disconnect support, and startup restore.
- **Windows PowerShell Safety & Recovery:** CLIXML progress stripping, `$ProgressPreference = 'SilentlyContinue'`, pre-execution command validation, collapsed recovered tool errors, and denied-command loop blocking.
- **HELIOS Intelligence Core (HIC):** Isolated per-repo SQLite database (`.agent/intelligence.sqlite`), Intent Guardian, Project DNA, Failure DNA, Agent Courtroom, Decision Archaeology, Predictive Thinking, Code Intelligence Map, Adaptive Contextual Bandit Learning, Missions, Dream Mode, and Self-Reflection.
- **Standalone Graphical Mascot (`helios-mascot`):** TypeScript package supporting Kitty Graphics Protocol, Sixel, and iTerm2 inline images with automatic capability detection and graceful fallback.
- **Production Packaging & CI:** `LICENSE`, `SECURITY.md`, `CHANGELOG.md`, `docs/deployment.md`, and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
