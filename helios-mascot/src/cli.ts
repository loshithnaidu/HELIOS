#!/usr/bin/env node
/** CLI for previewing, testing, and configuring the Helios graphical robot mascot. */

import { detectTerminalCapabilities } from "./capabilities.js";
import { ConfigManager } from "./config.js";
import { AnimationEngine } from "./engine.js";
import { GraphicsRenderer } from "./renderer.js";
import { SpriteAssetLoader } from "./spriteLoader.js";
import { MascotStateManager } from "./stateManager.js";
import {
  ALL_MASCOT_STATES,
  AnimationSpeed,
  MascotSize,
  MascotStateName,
} from "./types.js";

function printHelp(): void {
  console.log(`helios-mascot — Graphical AI Robot Mascot CLI

Usage:
  helios-mascot preview [durationMs]     Preview the animated mascot in the terminal
  helios-mascot state <name> [ms]        Preview a specific animation state
  helios-mascot test-states [msEach]     Cycle through all 9 animation states
  helios-mascot live                     Run in side-by-side stdin JSON state mode
  helios-mascot enable                   Enable the mascot
  helios-mascot disable                  Disable the mascot
  helios-mascot speed <slow|normal|fast> Set animation speed
  helios-mascot size <small|medium|large> Select mascot size
  helios-mascot capabilities             Display detected terminal graphics capabilities
  helios-mascot help                     Show this help message

States: ${ALL_MASCOT_STATES.join(", ")}`);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function runPreview(states: readonly MascotStateName[], msPerState: number): Promise<void> {
  const cfg = new ConfigManager().load();
  const caps = detectTerminalCapabilities({ preferredProtocol: cfg.preferredProtocol });
  const renderer = new GraphicsRenderer(caps);

  if (!cfg.enabled) {
    console.log("[helios-mascot] Mascot is currently disabled. Run `helios-mascot enable` to turn it on.");
    return;
  }

  if (caps.protocol === "none") {
    console.error(renderer.formatUnsupportedMessage());
    process.exitCode = 1;
    return;
  }

  const stateManager = new MascotStateManager(cfg.inactivitySleepMs);
  const loader = new SpriteAssetLoader();
  const engine = new AnimationEngine({
    stateManager,
    loader,
    renderer,
    size: cfg.size,
    speed: cfg.speed,
  });

  engine.start();
  try {
    for (const st of states) {
      stateManager.setState(st);
      console.log(`[helios-mascot] State: ${st} (protocol=${caps.protocol}, size=${cfg.size}, speed=${cfg.speed})`);
      await sleep(msPerState);
    }
  } finally {
    engine.stop();
    stateManager.dispose();
  }
}

export async function runCli(argv: string[] = process.argv.slice(2)): Promise<void> {
  const [cmd = "help", arg1, arg2] = argv;
  const cfgMgr = new ConfigManager();

  switch (cmd) {
    case "help":
    case "--help":
    case "-h":
      printHelp();
      return;

    case "capabilities": {
      const cfg = cfgMgr.load();
      const caps = detectTerminalCapabilities({ preferredProtocol: cfg.preferredProtocol });
      console.log(JSON.stringify({ ...caps, config: cfg }, null, 2));
      return;
    }

    case "enable": {
      const next = cfgMgr.update({ enabled: true });
      console.log(`Mascot enabled (size=${next.size}, speed=${next.speed}).`);
      return;
    }

    case "disable": {
      cfgMgr.update({ enabled: false });
      console.log("Mascot disabled.");
      return;
    }

    case "speed": {
      if (arg1 !== "slow" && arg1 !== "normal" && arg1 !== "fast") {
        console.error("Invalid speed. Choose: slow, normal, or fast.");
        process.exitCode = 1;
        return;
      }
      cfgMgr.update({ speed: arg1 as AnimationSpeed });
      console.log(`Animation speed set to '${arg1}'.`);
      return;
    }

    case "size": {
      if (arg1 !== "small" && arg1 !== "medium" && arg1 !== "large") {
        console.error("Invalid size. Choose: small, medium, or large.");
        process.exitCode = 1;
        return;
      }
      cfgMgr.update({ size: arg1 as MascotSize });
      console.log(`Mascot size set to '${arg1}'.`);
      return;
    }

    case "preview": {
      const duration = Number(arg1 ?? 3000);
      await runPreview(["idle"], Number.isFinite(duration) && duration > 0 ? duration : 3000);
      return;
    }

    case "state": {
      if (!arg1 || !ALL_MASCOT_STATES.includes(arg1 as MascotStateName)) {
        console.error(`Invalid state '${arg1 ?? ""}'. Choose: ${ALL_MASCOT_STATES.join(", ")}`);
        process.exitCode = 1;
        return;
      }
      const duration = Number(arg2 ?? 2500);
      await runPreview(
        [arg1 as MascotStateName],
        Number.isFinite(duration) && duration > 0 ? duration : 2500
      );
      return;
    }

    case "test-states": {
      const msEach = Number(arg1 ?? 1500);
      await runPreview(
        ALL_MASCOT_STATES,
        Number.isFinite(msEach) && msEach > 0 ? msEach : 1500
      );
      return;
    }

    case "live": {
      const cfg = cfgMgr.load();
      const caps = detectTerminalCapabilities({ preferredProtocol: cfg.preferredProtocol });
      const renderer = new GraphicsRenderer(caps);
      if (!cfg.enabled || caps.protocol === "none") {
        return;
      }
      const stateManager = new MascotStateManager(cfg.inactivitySleepMs);
      const loader = new SpriteAssetLoader();
      const engine = new AnimationEngine({
        stateManager,
        loader,
        renderer,
        size: cfg.size,
        speed: cfg.speed,
      });
      engine.start();

      await new Promise<void>((resolve) => {
        let buf = "";
        process.stdin.setEncoding("utf8");
        process.stdin.on("data", (chunk: string) => {
          buf += chunk;
          const lines = buf.split("\n");
          buf = lines.pop() ?? "";
          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed) continue;
            try {
              const msg = JSON.parse(trimmed) as { state?: string; command?: string };
              if (msg.command === "stop") {
                resolve();
                return;
              }
              if (msg.state && ALL_MASCOT_STATES.includes(msg.state as MascotStateName)) {
                stateManager.setState(msg.state as MascotStateName);
              }
            } catch {
              // Ignore malformed lines
            }
          }
        });
        process.stdin.once("end", () => resolve());
        process.stdin.once("close", () => resolve());
      });

      engine.stop();
      stateManager.dispose();
      return;
    }

    default:
      console.error(`Unknown command: ${cmd}`);
      printHelp();
      process.exitCode = 1;
  }
}

const isDirectRun =
  typeof process.argv[1] === "string" &&
  (process.argv[1].endsWith("cli.ts") || process.argv[1].endsWith("cli.js"));

if (isDirectRun) {
  runCli().catch((err) => {
    console.error(err);
    process.exitCode = 1;
  });
}
