/** Shared types for the Helios graphical mascot system. */

export type MascotStateName =
  | "idle"
  | "thinking"
  | "reading"
  | "coding"
  | "searching"
  | "waiting"
  | "success"
  | "error"
  | "sleeping";

export const ALL_MASCOT_STATES: readonly MascotStateName[] = [
  "idle",
  "thinking",
  "reading",
  "coding",
  "searching",
  "waiting",
  "success",
  "error",
  "sleeping",
] as const;

export type MascotSize = "small" | "medium" | "large";

export type AnimationSpeed = "slow" | "normal" | "fast";

export type GraphicsProtocol = "kitty" | "iterm2" | "sixel" | "none";

export interface RgbaFrame {
  width: number;
  height: number;
  /** Raw RGBA pixel buffer (length = width * height * 4). */
  rgba: Uint8Array;
  /** Encoded transparent PNG bytes. */
  png: Buffer;
}

export interface SpriteSequence {
  state: MascotStateName;
  size: MascotSize;
  fps: number;
  frames: RgbaFrame[];
}

export interface TerminalCapabilities {
  isTTY: boolean;
  protocol: GraphicsProtocol;
  supportedProtocols: GraphicsProtocol[];
  terminalName: string;
  platform: NodeJS.Platform;
  columns: number;
  rows: number;
  reason: string;
}

export interface MascotConfig {
  enabled: boolean;
  speed: AnimationSpeed;
  size: MascotSize;
  preferredProtocol: GraphicsProtocol | "auto";
  inactivitySleepMs: number;
}
