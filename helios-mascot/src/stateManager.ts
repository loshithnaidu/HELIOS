/** Mascot state manager with inactivity sleep timer and AI agent lifecycle hooks. */

import { EventEmitter } from "node:events";
import { MascotStateName } from "./types.js";

export interface AgentLifecycleSource {
  on(event: string, listener: (...args: unknown[]) => void): unknown;
  off?(event: string, listener: (...args: unknown[]) => void): unknown;
  removeListener?(event: string, listener: (...args: unknown[]) => void): unknown;
}

export class MascotStateManager extends EventEmitter {
  private currentState: MascotStateName = "idle";
  private sleepTimer: NodeJS.Timeout | null = null;
  private inactivitySleepMs: number;

  constructor(inactivitySleepMs = 30_000) {
    super();
    this.inactivitySleepMs = inactivitySleepMs;
    this.resetSleepTimer();
  }

  get state(): MascotStateName {
    return this.currentState;
  }

  setInactivitySleepMs(ms: number): void {
    this.inactivitySleepMs = Math.max(1000, ms);
    this.resetSleepTimer();
  }

  setState(next: MascotStateName): void {
    const prev = this.currentState;
    this.currentState = next;
    if (next !== "sleeping") {
      this.resetSleepTimer();
    } else {
      this.clearSleepTimer();
    }
    if (prev !== next) {
      this.emit("stateChanged", next, prev);
    }
  }

  touchActivity(): void {
    if (this.currentState === "sleeping") {
      this.setState("idle");
    } else {
      this.resetSleepTimer();
    }
  }

  /** Map an AI agent tool name to the appropriate graphical mascot state. */
  setFromToolName(toolName: string): void {
    const name = toolName.toLowerCase();
    if (name.includes("read") || name.includes("get_symbol") || name.includes("repo_map")) {
      this.setState("reading");
    } else if (name.includes("search") || name.includes("find_references") || name.includes("explore")) {
      this.setState("searching");
    } else if (name.includes("edit") || name.includes("write") || name.includes("shell")) {
      this.setState("coding");
    } else {
      this.setState("thinking");
    }
  }

  /** Connect to an AI agent EventEmitter lifecycle. Returns a detach function. */
  connectAgentLifecycle(source: AgentLifecycleSource): () => void {
    const handlers: Array<[string, (...args: unknown[]) => void]> = [
      ["turn_started", () => this.setState("thinking")],
      [
        "tool_call",
        (payload?: unknown) => {
          const tool =
            typeof payload === "object" && payload !== null && "name" in payload
              ? String((payload as { name: unknown }).name)
              : "";
          this.setFromToolName(tool);
        },
      ],
      ["approval_requested", () => this.setState("waiting")],
      ["done", () => this.setState("success")],
      ["error", () => this.setState("error")],
      ["budget_exceeded", () => this.setState("error")],
      ["needs_user", () => this.setState("waiting")],
      ["idle", () => this.setState("idle")],
    ];

    for (const [ev, fn] of handlers) {
      source.on(ev, fn);
    }

    return () => {
      for (const [ev, fn] of handlers) {
        if (source.off) source.off(ev, fn);
        else if (source.removeListener) source.removeListener(ev, fn);
      }
    };
  }

  private resetSleepTimer(): void {
    this.clearSleepTimer();
    this.sleepTimer = setTimeout(() => {
      if (this.currentState === "idle" || this.currentState === "success") {
        this.setState("sleeping");
      }
    }, this.inactivitySleepMs);
    this.sleepTimer.unref?.();
  }

  private clearSleepTimer(): void {
    if (this.sleepTimer) {
      clearTimeout(this.sleepTimer);
      this.sleepTimer = null;
    }
  }

  dispose(): void {
    this.clearSleepTimer();
    this.removeAllListeners();
  }
}
