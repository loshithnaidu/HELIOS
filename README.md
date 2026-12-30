# ✦ HELIOS

### An adaptive AI coding agent built for your terminal.

HELIOS is a local AI coding agent that brings AI-powered development, intelligent model routing, project intelligence, and autonomous engineering workflows into one interactive terminal command center.

**One terminal. Multiple AI providers. Persistent project intelligence. You stay in control.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-555)
![License](https://img.shields.io/badge/License-MIT-22C55E)
![Node](https://img.shields.io/badge/Mascot-Node.js%2020%2B-339933?logo=node.js&logoColor=white)

---

## 🚀 What is HELIOS?

HELIOS is designed to make AI-assisted software development more accessible, adaptable, and reliable.

Instead of locking developers into one AI provider or one model, HELIOS provides a unified environment for working with different AI models, executing development tasks, understanding repositories, and verifying code changes.

It combines an interactive terminal interface with a modular AI execution engine and persistent local project intelligence.

### Why HELIOS?

| Capability | What it does |
|---|---|
| Multi-provider AI | Connect different hosted and local AI providers. |
| Free-first routing | Prioritize eligible free and local models. Never silently switch to paid usage. |
| Project intelligence | Preserve project context, decisions, and engineering history. |
| Agent orchestration | Coordinate specialized agents for development tasks. |
| Safe execution | Validate shell commands and protect workspace operations. |
| Adaptive learning | Track task outcomes and improve model and strategy selection. |
| Interactive TUI | Work through a responsive three-column terminal interface. |
| Persistent memory | Store project intelligence locally using SQLite. |

---

## ✨ Core Features

### 1. Intelligent AI Model Gateway

Use multiple AI providers through a unified interface.

- NVIDIA NIM
- Google Gemini
- Groq
- OpenRouter
- OVHcloud AI Endpoints
- Ollama
- LM Studio
- llama.cpp
- vLLM
- Other configured OpenAI-compatible providers

HELIOS distinguishes between free-tier access, local inference, key-required providers, and paid models.

Paid usage requires explicit authorization. Unknown pricing is never automatically treated as free.

### 2. Interactive Terminal Command Center

A responsive terminal interface designed for everyday development.

- Three-column responsive layout.
- Conversation history with independent scrolling.
- Pinned input composer.
- Command palette and model picker.
- Popup and modal system.
- Collapsible tool execution history.
- Mission and provider information.
- Keyboard-driven navigation.

### 3. Persistent Project Intelligence

HELIOS maintains project-specific knowledge across sessions.

- Project architecture and structure.
- Engineering decisions.
- Previous task outcomes.
- Failure patterns.
- Tool performance history.
- Persistent SQLite storage.

Project information stays isolated between repositories.

### 4. Multi-Agent Engineering

Specialized agents can contribute to different stages of development.

| Agent | Responsibility |
|---|---|
| Architect | Plan implementation and architecture. |
| Builder | Implement approved changes. |
| Reviewer | Inspect code quality and potential problems. |
| Tester | Run verification and inspect results. |
| Judge | Compare proposed solutions using evidence. |

### 5. Intelligent Shell Execution

Built with cross-platform development workflows in mind, including Windows PowerShell.

- PowerShell command validation.
- Unix command compatibility checks.
- Structured execution results.
- CLIXML progress metadata handling.
- Execution timeouts.
- Output truncation.
- Failure summaries.
- Tool error recovery.

### 6. Developer Intelligence Tools

Explore and understand repositories through:

- Code Intelligence Map.
- Dependency and impact analysis.
- Persistent engineering decisions.
- Project memory.
- Checkpoints and workspace recovery.
- Mission management.
- Reusable skills.

### 7. Standalone Animated Mascot

HELIOS includes an optional TypeScript-based graphical mascot.

- Agent lifecycle animations.
- Terminal capability detection.
- Multiple rendering modes.
- Configurable animation behavior.
- Lightweight standalone package.

---

## 🏗️ Architecture

HELIOS uses a modular architecture that separates AI orchestration, model access, execution, project intelligence, and terminal presentation.

```mermaid
flowchart TD
    USER["Developer"]
    TUI["HELIOS Terminal UI"]
    LOOP["Agent Execution Loop"]
    GW["Model Gateway"]
    HIC["Intelligence Core"]
    TOOLS["Tool Execution Engine"]
    DB[("Local SQLite Storage")]
    PROVIDERS["AI Providers"]
    MASCOT["Animated Mascot"]

    USER --> TUI
    TUI --> LOOP
    TUI --> MASCOT
    LOOP --> GW
    LOOP --> HIC
    LOOP --> TOOLS
    GW --> PROVIDERS
    HIC --> DB
    TOOLS --> DB
```

### Repository Structure

```text
HELIOS/
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── docs/
│   ├── deployment.md
│   ├── free_provider_guide.md
│   └── final_gateway_audit.md
│
├── helios-mascot/
│   ├── src/
│   ├── tests/
│   └── package.json
│
├── src/
│   └── agent_cli/
│       ├── core/
│       ├── daemon/
│       ├── mcp/
│       ├── storage/
│       ├── tools/
│       ├── tui/
│       └── main.py
│
├── tests/
├── LICENSE
├── README.md
├── SECURITY.md
└── pyproject.toml
```

---

## ⚡ Installation

### Requirements

- Python 3.11 or newer.
- Git.
- Windows 11, Linux, or macOS.
- Node.js 20 or newer (only for the standalone mascot).

### Windows PowerShell

```powershell
git clone https://github.com/loshithnaidu/HELIOS.git
cd HELIOS

python -m venv .venv

.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

.\.venv\Scripts\helios.exe
```

### Linux / macOS

```bash
git clone https://github.com/loshithnaidu/HELIOS.git
cd HELIOS

python3 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"

helios
```

---

## 🔑 Connect an AI Provider

HELIOS supports multiple hosted and local model providers.

For NVIDIA NIM:

1. Visit [NVIDIA API Catalog](https://build.nvidia.com/).
2. Explore available models.
3. Look for models offering a **Free Endpoint**.
4. Generate an API key through NVIDIA.
5. Configure the NVIDIA provider in HELIOS.
6. Verify the connection.

Free access depends on model availability, provider policies, rate limits, and account eligibility.

See the [Free Provider Guide](docs/free_provider_guide.md) for additional information.

---

## ⌨️ Terminal Shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl + P` | Open command palette / model picker |
| `Tab` | Switch between conversation and composer focus |
| `Page Up` / `Page Down` | Scroll conversation |
| `Mouse Wheel` | Scroll conversation |
| `End` | Jump to latest message |
| `Ctrl + E` | Expand or collapse tool activity |
| `Alt + Up` / `Alt + Down` | Navigate prompt history |
| `Esc` | Close active popup |

---

## 🧰 CLI Commands

| Command | Description |
|---|---|
| `helios` | Launch interactive terminal interface |
| `helios --help` | View available commands |
| `helios run "task"` | Run an AI coding task |
| `helios providers` | Inspect configured providers |
| `helios connect` | Configure an AI provider |
| `helios models` | Discover available models |
| `helios catalog` | Browse the model catalog |
| `helios agents` | List specialized agents |
| `helios skills` | Inspect reusable skills |
| `helios memory` | Manage project memory |
| `helios usage` | View local usage statistics |
| `helios budget` | Inspect budget profiles |
| `helios doctor` | Diagnose the development environment |

For the complete command reference:

```powershell
helios --help
```

---

## 🧪 Testing

Run the Python test suite:

```powershell
.\.venv\Scripts\python.exe -m compileall -q src tests
.\.venv\Scripts\python.exe -m pytest -q
```

Build and test the mascot:

```powershell
npm --prefix helios-mascot ci
npm --prefix helios-mascot run build
npm --prefix helios-mascot test
```

### Latest Local Verification

| Component | Result |
|---|---:|
| Python tests | 142 passed |
| Mascot tests | 6 passed |
| Python compilation | Passed |
| CLI help | Passed |
| CLI run help | Passed |
| TypeScript build | Passed |

These are local verification results. Cross-platform GitHub Actions status should be checked separately.

[View GitHub Actions](https://github.com/loshithnaidu/HELIOS/actions)

---

## 🔒 Security

HELIOS is designed with user-controlled execution and credential protection in mind.

- Explicit approval for potentially risky operations.
- No automatic paid model usage.
- Secret-aware credential handling.
- Workspace-aware execution.
- Shell command validation.
- Execution timeouts and limits.
- Local project intelligence storage.

Read the [Security Policy](SECURITY.md) before reporting security vulnerabilities.

---

## 📚 Documentation

- [Deployment Guide](docs/deployment.md)
- [Free Provider Guide](docs/free_provider_guide.md)
- [Gateway Audit](docs/final_gateway_audit.md)
- [Changelog](CHANGELOG.md)
- [Security Policy](SECURITY.md)

---

## 🛣️ Project Direction

HELIOS is evolving toward an adaptive engineering agent with a focus on:

- More reliable AI model selection.
- Better project understanding.
- Context-aware learning.
- Parallel implementation evaluation.
- Improved autonomous mission execution.
- Reusable engineering skills.
- Stronger cross-platform terminal interaction.

Development priorities are driven by reliability, measurable improvements, and user-controlled autonomy.

---

## 🤝 Contributing

Contributions, bug reports, feature ideas, and testing feedback are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Add appropriate tests.
5. Run the existing test suite.
6. Submit a pull request.

Please keep changes modular and include regression tests for bug fixes.

---

## 📄 License

HELIOS is released under the [MIT License](LICENSE).

---

<p align="center">

**✦ HELIOS**

*Build. Learn. Adapt. Evolve.*

[GitHub Repository](https://github.com/loshithnaidu/HELIOS)

</p>
