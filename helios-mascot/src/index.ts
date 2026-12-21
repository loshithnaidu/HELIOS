/** Public entry point for the Helios graphical AI robot mascot. */

export { detectTerminalCapabilities, type DetectionEnv } from "./capabilities.js";
export { ConfigManager, DEFAULT_CONFIG, defaultConfigPath } from "./config.js";
export { AnimationEngine } from "./engine.js";
export { encodePng, RgbaCanvas, type RgbaColor } from "./pngEncoder.js";
export {
  encodeITerm2Image,
  encodeKittyImage,
  encodeSixelImage,
  GraphicsRenderer,
  type OutputStreamLike,
  type RenderPlacement,
} from "./renderer.js";
export { SpriteAssetLoader } from "./spriteLoader.js";
export { MascotStateManager, type AgentLifecycleSource } from "./stateManager.js";
export {
  ALL_MASCOT_STATES,
  type AnimationSpeed,
  type GraphicsProtocol,
  type MascotConfig,
  type MascotSize,
  type MascotStateName,
  type RgbaFrame,
  type SpriteSequence,
  type TerminalCapabilities,
} from "./types.js";

import { detectTerminalCapabilities } from "./capabilities.js";
import { ConfigManager } from "./config.js";
import { AnimationEngine } from "./engine.js";
import { GraphicsRenderer, OutputStreamLike } from "./renderer.js";
import { SpriteAssetLoader } from "./spriteLoader.js";
import { AgentLifecycleSource, MascotStateManager } from "./stateManager.js";

export interface HeliosMascotHandle {
  stateManager: MascotStateManager;
  engine: AnimationEngine;
  renderer: GraphicsRenderer;
  capabilities: ReturnType<typeof detectTerminalCapabilities>;
  start(): boolean;
  stop(): void;
  attachAgent(source: AgentLifecycleSource): () => void;
}

/** Convenience factory that wires config, capabilities, sprites, renderer, and animation engine. */
export function createHeliosMascot(opts?: {
  configPath?: string;
  stream?: OutputStreamLike;
}): HeliosMascotHandle {
  const config = new ConfigManager(opts?.configPath).load();
  const capabilities = detectTerminalCapabilities({
    preferredProtocol: config.preferredProtocol,
  });
  const stateManager = new MascotStateManager(config.inactivitySleepMs);
  const loader = new SpriteAssetLoader();
  const renderer = new GraphicsRenderer(capabilities, opts?.stream);
  const engine = new AnimationEngine({
    stateManager,
    loader,
    renderer,
    size: config.size,
    speed: config.speed,
  });

  return {
    stateManager,
    engine,
    renderer,
    capabilities,
    start() {
      if (!config.enabled) return false;
      return engine.start();
    },
    stop() {
      engine.stop();
      stateManager.dispose();
    },
    attachAgent(source: AgentLifecycleSource) {
      return stateManager.connectAgentLifecycle(source);
    },
  };
}
