/** Persistent configuration store for helios-mascot. */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { MascotConfig } from "./types.js";

export const DEFAULT_CONFIG: MascotConfig = {
  enabled: true,
  speed: "normal",
  size: "medium",
  preferredProtocol: "auto",
  inactivitySleepMs: 30_000,
};

export function defaultConfigPath(): string {
  return join(homedir(), ".helios-mascot.json");
}

export class ConfigManager {
  readonly filePath: string;

  constructor(filePath: string = defaultConfigPath()) {
    this.filePath = filePath;
  }

  load(): MascotConfig {
    if (!existsSync(this.filePath)) {
      return { ...DEFAULT_CONFIG };
    }
    try {
      const raw = JSON.parse(readFileSync(this.filePath, "utf8")) as Partial<MascotConfig>;
      return {
        enabled: typeof raw.enabled === "boolean" ? raw.enabled : DEFAULT_CONFIG.enabled,
        speed: raw.speed === "slow" || raw.speed === "normal" || raw.speed === "fast" ? raw.speed : DEFAULT_CONFIG.speed,
        size: raw.size === "small" || raw.size === "medium" || raw.size === "large" ? raw.size : DEFAULT_CONFIG.size,
        preferredProtocol:
          raw.preferredProtocol === "kitty" ||
          raw.preferredProtocol === "iterm2" ||
          raw.preferredProtocol === "sixel" ||
          raw.preferredProtocol === "auto"
            ? raw.preferredProtocol
            : DEFAULT_CONFIG.preferredProtocol,
        inactivitySleepMs:
          typeof raw.inactivitySleepMs === "number" && raw.inactivitySleepMs >= 1000
            ? raw.inactivitySleepMs
            : DEFAULT_CONFIG.inactivitySleepMs,
      };
    } catch {
      return { ...DEFAULT_CONFIG };
    }
  }

  save(config: MascotConfig): void {
    mkdirSync(dirname(this.filePath), { recursive: true });
    writeFileSync(this.filePath, JSON.stringify(config, null, 2) + "\n", "utf8");
  }

  update(patch: Partial<MascotConfig>): MascotConfig {
    const next = { ...this.load(), ...patch };
    this.save(next);
    return next;
  }
}
