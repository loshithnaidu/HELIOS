# helios-mascot

Standalone, animated **graphical** AI robot mascot for CLI tools in Node.js + TypeScript.

Renders transparent RGBA PNG sprites using native terminal graphics protocols (**Kitty Graphics Protocol**, **Sixel**, and **iTerm2** inline images)—never falling back to ASCII art, Unicode art, or emoji.

## Terminal Support (Windows & Cross-Platform)

- **Windows:**
  - **Windows Terminal v1.22+** supports **Sixel** graphics natively.
  - **WezTerm** supports **Kitty**, **iTerm2**, and **Sixel**.
- **macOS / Linux:** Kitty, Ghostty, WezTerm, iTerm2, foot, mlterm.
- When running in an unsupported terminal or non-TTY pipe, `helios-mascot` explains the limitation clearly instead of drawing ASCII art.

## Setup & Usage

```bash
npm install
npm run build
npm test
```

### CLI Commands

```bash
npm run cli -- capabilities
npm run cli -- preview 3000
npm run cli -- state coding 2500
npm run cli -- test-states 1200
npm run cli -- size medium
npm run cli -- speed fast
npm run cli -- enable
npm run cli -- disable
```

### Programmatic Integration with an AI Agent

```ts
import { EventEmitter } from "node:events";
import { createHeliosMascot } from "helios-mascot";

const agentEvents = new EventEmitter();
const mascot = createHeliosMascot();

if (mascot.start()) {
  const detach = mascot.attachAgent(agentEvents);
  agentEvents.emit("turn_started");
  agentEvents.emit("tool_call", { name: "edit_file" });
  agentEvents.emit("done");
  detach();
  mascot.stop();
} else {
  console.log(mascot.renderer.formatUnsupportedMessage());
}
```
