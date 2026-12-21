/** Frame-diffed animation engine with low CPU overhead and clean pause/stop. */

import { GraphicsRenderer, RenderPlacement } from "./renderer.js";
import { SpriteAssetLoader } from "./spriteLoader.js";
import { MascotStateManager } from "./stateManager.js";
import { AnimationSpeed, MascotSize, MascotStateName } from "./types.js";

const SPEED_MULTIPLIER: Record<AnimationSpeed, number> = {
  slow: 0.6,
  normal: 1.0,
  fast: 1.6,
};

export class AnimationEngine {
  private readonly stateManager: MascotStateManager;
  private readonly loader: SpriteAssetLoader;
  private readonly renderer: GraphicsRenderer;

  private size: MascotSize;
  private speed: AnimationSpeed;
  private placement: RenderPlacement;
  private timer: NodeJS.Timeout | null = null;
  private frameIndex = 0;
  private lastRenderedKey = "";
  private running = false;

  constructor(opts: {
    stateManager: MascotStateManager;
    loader: SpriteAssetLoader;
    renderer: GraphicsRenderer;
    size?: MascotSize;
    speed?: AnimationSpeed;
    placement?: RenderPlacement;
  }) {
    this.stateManager = opts.stateManager;
    this.loader = opts.loader;
    this.renderer = opts.renderer;
    this.size = opts.size ?? "medium";
    this.speed = opts.speed ?? "normal";
    this.placement = opts.placement ?? {};

    this.stateManager.on("stateChanged", () => {
      this.frameIndex = 0;
      this.lastRenderedKey = "";
      if (this.running) {
        this.tick();
        this.reschedule();
      }
    });
  }

  get isRunning(): boolean {
    return this.running;
  }

  setSize(size: MascotSize): void {
    this.size = size;
    this.lastRenderedKey = "";
  }

  setSpeed(speed: AnimationSpeed): void {
    this.speed = speed;
    if (this.running) {
      this.reschedule();
    }
  }

  start(): boolean {
    if (this.renderer.protocol === "none") {
      return false;
    }
    this.running = true;
    this.tick();
    this.reschedule();
    return true;
  }

  stop(): void {
    this.running = false;
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    this.renderer.cleanup();
  }

  /** Render the current frame if it differs from the previous frame. */
  tick(): boolean {
    const state: MascotStateName = this.stateManager.state;
    const seq = this.loader.getSequence(state, this.size);
    const idx = this.frameIndex % seq.frames.length;
    const key = `${state}:${this.size}:${idx}`;
    this.frameIndex = (this.frameIndex + 1) % seq.frames.length;

    if (key === this.lastRenderedKey) {
      return false;
    }
    const ok = this.renderer.renderFrame(seq.frames[idx], this.placement);
    if (ok) {
      this.lastRenderedKey = key;
    }
    return ok;
  }

  private reschedule(): void {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    const seq = this.loader.getSequence(this.stateManager.state, this.size);
    const intervalMs = Math.max(80, Math.round(1000 / (seq.fps * SPEED_MULTIPLIER[this.speed])));
    this.timer = setInterval(() => this.tick(), intervalMs);
    this.timer.unref?.();
  }
}
