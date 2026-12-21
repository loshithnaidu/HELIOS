/** Transparent PNG sprite generator & cache for the Helios companion robot. */

import { encodePng, RgbaCanvas, RgbaColor } from "./pngEncoder.js";
import { MascotSize, MascotStateName, RgbaFrame, SpriteSequence } from "./types.js";

const SIZE_PIXELS: Record<MascotSize, number> = {
  small: 64,
  medium: 96,
  large: 128,
};

const PALETTE = {
  bodyLight: { r: 232, g: 240, b: 248, a: 255 },
  bodyMid: { r: 194, g: 208, b: 224, a: 255 },
  bodyShadow: { r: 126, g: 146, b: 170, a: 255 },
  visor: { r: 15, g: 23, b: 42, a: 255 },
  visorRim: { r: 56, g: 189, b: 248, a: 255 },
  cyanGlow: { r: 34, g: 211, b: 238, a: 255 },
  cyanSoft: { r: 56, g: 189, b: 248, a: 110 },
  emerald: { r: 52, g: 211, b: 153, a: 255 },
  amber: { r: 251, g: 191, b: 36, a: 255 },
  coral: { r: 248, g: 113, b: 113, a: 255 },
  lavender: { r: 167, g: 139, b: 250, a: 255 },
  darkMetal: { r: 51, g: 65, b: 85, a: 255 },
  paper: { r: 248, g: 250, b: 252, a: 245 },
  paperLine: { r: 148, g: 163, b: 184, a: 255 },
} satisfies Record<string, RgbaColor>;

function drawBaseRobot(
  c: RgbaCanvas,
  s: number,
  ox: number,
  oy: number,
  eyeColor: RgbaColor,
  antennaColor: RgbaColor
): void {
  const cx = 0.5 * s + ox;

  // Antenna stem & glowing Helios solar orb
  c.drawLine(cx, 0.14 * s + oy, cx, 0.23 * s + oy, 0.03 * s, PALETTE.darkMetal);
  c.fillCircle(cx, 0.12 * s + oy, 0.065 * s, { ...antennaColor, a: 90 });
  c.fillCircle(cx, 0.12 * s + oy, 0.04 * s, antennaColor);

  // Side ear pods (headphones silhouette)
  c.fillRoundedRect(0.18 * s + ox, 0.34 * s + oy, 0.08 * s, 0.18 * s, 0.035 * s, PALETTE.darkMetal);
  c.fillRoundedRect(0.74 * s + ox, 0.34 * s + oy, 0.08 * s, 0.18 * s, 0.035 * s, PALETTE.darkMetal);

  // Rounded capsule body (outer shadow + main shell)
  c.fillRoundedRect(0.22 * s + ox, 0.22 * s + oy, 0.56 * s, 0.56 * s, 0.22 * s, PALETTE.bodyShadow);
  c.fillRoundedRect(0.23 * s + ox, 0.22 * s + oy, 0.54 * s, 0.53 * s, 0.21 * s, PALETTE.bodyLight);

  // Lower chest trim band
  c.fillRoundedRect(0.32 * s + ox, 0.62 * s + oy, 0.36 * s, 0.08 * s, 0.04 * s, PALETTE.bodyMid);
  c.fillCircle(cx, 0.66 * s + oy, 0.025 * s, eyeColor);

  // Digital visor rim + obsidian screen
  c.fillRoundedRect(0.27 * s + ox, 0.28 * s + oy, 0.46 * s, 0.29 * s, 0.11 * s, PALETTE.visorRim);
  c.fillRoundedRect(0.285 * s + ox, 0.295 * s + oy, 0.43 * s, 0.26 * s, 0.095 * s, PALETTE.visor);
}

function drawEyesNormal(
  c: RgbaCanvas,
  s: number,
  ox: number,
  oy: number,
  eyeDx: number,
  eyeDy: number,
  blink: boolean,
  color: RgbaColor
): void {
  const lx = 0.41 * s + ox + eyeDx * s;
  const rx = 0.59 * s + ox + eyeDx * s;
  const ey = 0.42 * s + oy + eyeDy * s;

  if (blink) {
    c.drawLine(lx - 0.045 * s, ey, lx + 0.045 * s, ey, 0.026 * s, color);
    c.drawLine(rx - 0.045 * s, ey, rx + 0.045 * s, ey, 0.026 * s, color);
    return;
  }

  c.fillCircle(lx, ey, 0.065 * s, { ...color, a: 75 });
  c.fillCircle(rx, ey, 0.065 * s, { ...color, a: 75 });
  c.fillRoundedRect(lx - 0.038 * s, ey - 0.055 * s, 0.076 * s, 0.11 * s, 0.035 * s, color);
  c.fillRoundedRect(rx - 0.038 * s, ey - 0.055 * s, 0.076 * s, 0.11 * s, 0.035 * s, color);
}

function drawArm(
  c: RgbaCanvas,
  s: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  handColor: RgbaColor = PALETTE.bodyMid
): void {
  c.drawLine(x0 * s, y0 * s, x1 * s, y1 * s, 0.055 * s, PALETTE.darkMetal);
  c.fillCircle(x1 * s, y1 * s, 0.045 * s, handColor);
}

function renderFrame(state: MascotStateName, size: MascotSize, frameIdx: number): RgbaFrame {
  const s = SIZE_PIXELS[size];
  const c = new RgbaCanvas(s, s);
  const floatWave = [0, -0.018, -0.028, -0.015][frameIdx % 4];
  const ox = state === "error" ? [-0.02, 0.02, -0.015, 0.015][frameIdx % 4] * s : 0;
  const oy = (state === "sleeping" ? 0.025 + floatWave * 0.4 : floatWave) * s;

  const eyeColor =
    state === "success"
      ? PALETTE.emerald
      : state === "waiting"
        ? PALETTE.amber
        : state === "error"
          ? PALETTE.coral
          : state === "sleeping"
            ? PALETTE.lavender
            : PALETTE.cyanGlow;

  drawBaseRobot(c, s, ox, oy, eyeColor, eyeColor);

  switch (state) {
    case "idle": {
      drawEyesNormal(c, s, ox, oy, 0, 0, frameIdx === 2, eyeColor);
      drawArm(c, s, 0.22, 0.56 + floatWave, 0.13, 0.65 + floatWave);
      drawArm(c, s, 0.78, 0.56 + floatWave, 0.87, 0.65 + floatWave);
      break;
    }
    case "thinking": {
      const lookX = [-0.035, 0.035, 0.02, -0.02][frameIdx % 4];
      const lookY = [-0.025, -0.025, -0.01, -0.01][frameIdx % 4];
      drawEyesNormal(c, s, ox, oy, lookX, lookY, false, eyeColor);
      drawArm(c, s, 0.22, 0.56 + floatWave, 0.15, 0.66 + floatWave);
      drawArm(c, s, 0.78, 0.56 + floatWave, 0.64, 0.58 + floatWave); // hand to chin
      // Floating thought dots
      const dotR = 0.022 * s;
      c.fillCircle((0.72 + (frameIdx % 2) * 0.02) * s, 0.16 * s, dotR, PALETTE.cyanGlow);
      c.fillCircle((0.80 + (frameIdx % 2) * 0.02) * s, 0.10 * s, dotR * 1.25, PALETTE.cyanGlow);
      break;
    }
    case "reading": {
      drawEyesNormal(c, s, ox, oy, 0, 0.02, false, eyeColor);
      drawArm(c, s, 0.22, 0.58 + floatWave, 0.30, 0.72 + floatWave);
      drawArm(c, s, 0.78, 0.58 + floatWave, 0.70, 0.72 + floatWave);
      // Document card + scanning laser line
      c.fillRoundedRect(0.30 * s, 0.68 * s, 0.40 * s, 0.24 * s, 0.03 * s, PALETTE.paper);
      c.drawLine(0.35 * s, 0.75 * s, 0.65 * s, 0.75 * s, 0.018 * s, PALETTE.paperLine);
      c.drawLine(0.35 * s, 0.81 * s, 0.62 * s, 0.81 * s, 0.018 * s, PALETTE.paperLine);
      c.drawLine(0.35 * s, 0.87 * s, 0.58 * s, 0.87 * s, 0.018 * s, PALETTE.paperLine);
      const scanY = [0.72, 0.78, 0.84, 0.89][frameIdx % 4];
      c.drawLine(0.31 * s, scanY * s, 0.69 * s, scanY * s, 0.022 * s, PALETTE.cyanGlow);
      break;
    }
    case "coding": {
      drawEyesNormal(c, s, ox, oy, 0, 0.025, false, eyeColor);
      const leftUp = frameIdx % 2 === 0 ? -0.04 : 0.01;
      const rightUp = frameIdx % 2 === 1 ? -0.04 : 0.01;
      drawArm(c, s, 0.22, 0.56 + floatWave, 0.34, 0.74 + leftUp);
      drawArm(c, s, 0.78, 0.56 + floatWave, 0.66, 0.74 + rightUp);
      // Small mechanical keyboard
      c.fillRoundedRect(0.24 * s, 0.75 * s, 0.52 * s, 0.14 * s, 0.03 * s, PALETTE.darkMetal);
      for (let k = 0; k < 5; k++) {
        const kx = (0.28 + k * 0.095) * s;
        const active = k === (frameIdx % 5);
        c.fillRoundedRect(kx, 0.79 * s, 0.065 * s, 0.055 * s, 0.015 * s, active ? PALETTE.cyanGlow : PALETTE.bodyLight);
      }
      break;
    }
    case "searching": {
      const sweep = [-0.05, 0.0, 0.05, 0.0][frameIdx % 4];
      drawEyesNormal(c, s, ox, oy, sweep * 0.6, 0, false, eyeColor);
      drawArm(c, s, 0.22, 0.56 + floatWave, 0.13, 0.65 + floatWave);
      drawArm(c, s, 0.78, 0.56 + floatWave, 0.74 + sweep, 0.66);
      // Magnifying glass
      const gx = (0.76 + sweep) * s;
      const gy = 0.55 * s;
      c.drawLine(gx + 0.05 * s, gy + 0.05 * s, gx + 0.13 * s, gy + 0.13 * s, 0.035 * s, PALETTE.darkMetal);
      c.fillCircle(gx, gy, 0.095 * s, PALETTE.visorRim);
      c.fillCircle(gx, gy, 0.068 * s, PALETTE.cyanSoft);
      break;
    }
    case "waiting": {
      drawEyesNormal(c, s, ox, oy, 0, 0, frameIdx === 3, eyeColor);
      drawArm(c, s, 0.22, 0.56 + floatWave, 0.13, 0.65 + floatWave);
      drawArm(c, s, 0.78, 0.54 + floatWave, 0.87, 0.38 + floatWave, PALETTE.amber);
      break;
    }
    case "success": {
      // Happy curved ^ ^ eyes
      const ly = 0.43 * s + oy;
      c.drawLine(0.36 * s, ly, 0.41 * s, ly - 0.045 * s, 0.028 * s, eyeColor);
      c.drawLine(0.41 * s, ly - 0.045 * s, 0.46 * s, ly, 0.028 * s, eyeColor);
      c.drawLine(0.54 * s, ly, 0.59 * s, ly - 0.045 * s, 0.028 * s, eyeColor);
      c.drawLine(0.59 * s, ly - 0.045 * s, 0.64 * s, ly, 0.028 * s, eyeColor);
      // Thumbs-up raised arm
      drawArm(c, s, 0.22, 0.56 + floatWave, 0.13, 0.65 + floatWave);
      drawArm(c, s, 0.78, 0.55 + floatWave, 0.86, 0.40 + floatWave, PALETTE.emerald);
      c.drawLine(0.86 * s, 0.40 * s + floatWave * s, 0.86 * s, 0.31 * s + floatWave * s, 0.035 * s, PALETTE.emerald);
      if (frameIdx % 2 === 0) {
        c.fillCircle(0.16 * s, 0.24 * s, 0.022 * s, PALETTE.emerald);
        c.fillCircle(0.88 * s, 0.20 * s, 0.022 * s, PALETTE.emerald);
      }
      break;
    }
    case "error": {
      // Confused / disappointed X + o eyes
      const ey = 0.42 * s + oy;
      const lx = 0.41 * s + ox;
      const rx = 0.59 * s + ox;
      c.drawLine(lx - 0.04 * s, ey - 0.04 * s, lx + 0.04 * s, ey + 0.04 * s, 0.026 * s, eyeColor);
      c.drawLine(lx + 0.04 * s, ey - 0.04 * s, lx - 0.04 * s, ey + 0.04 * s, 0.026 * s, eyeColor);
      c.fillCircle(rx, ey, 0.045 * s, eyeColor);
      c.fillCircle(rx, ey, 0.02 * s, PALETTE.visor);
      drawArm(c, s, 0.22 + ox / s, 0.58, 0.14 + ox / s, 0.70);
      drawArm(c, s, 0.78 + ox / s, 0.58, 0.86 + ox / s, 0.70);
      break;
    }
    case "sleeping": {
      drawEyesNormal(c, s, ox, oy, 0, 0.01, true, eyeColor);
      drawArm(c, s, 0.22, 0.58, 0.14, 0.68);
      drawArm(c, s, 0.78, 0.58, 0.86, 0.68);
      // Floating Z particle
      const zx = 0.76 * s;
      const zy = (0.22 - (frameIdx % 4) * 0.03) * s;
      c.drawLine(zx, zy, zx + 0.07 * s, zy, 0.02 * s, PALETTE.lavender);
      c.drawLine(zx + 0.07 * s, zy, zx, zy + 0.07 * s, 0.02 * s, PALETTE.lavender);
      c.drawLine(zx, zy + 0.07 * s, zx + 0.07 * s, zy + 0.07 * s, 0.02 * s, PALETTE.lavender);
      break;
    }
  }

  return {
    width: s,
    height: s,
    rgba: c.data,
    png: encodePng(s, s, c.data),
  };
}

/** Loads and caches transparent PNG sprite sequences for every mascot state & size. */
export class SpriteAssetLoader {
  private readonly cache = new Map<string, SpriteSequence>();

  getSequence(state: MascotStateName, size: MascotSize): SpriteSequence {
    const key = `${state}:${size}`;
    const existing = this.cache.get(key);
    if (existing) return existing;

    const frames: RgbaFrame[] = [];
    for (let i = 0; i < 4; i++) {
      frames.push(renderFrame(state, size, i));
    }
    const fps = state === "sleeping" ? 2 : state === "coding" ? 6 : 4;
    const seq: SpriteSequence = { state, size, fps, frames };
    this.cache.set(key, seq);
    return seq;
  }

  clearCache(): void {
    this.cache.clear();
  }
}
