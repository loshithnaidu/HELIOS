/** Graphical terminal protocol renderer (Kitty, iTerm2, Sixel) with clean terminal restore. */

import { GraphicsProtocol, RgbaFrame, TerminalCapabilities } from "./types.js";

export interface OutputStreamLike {
  write(chunk: string): boolean;
  columns?: number;
  rows?: number;
  on?(event: string, listener: (...args: unknown[]) => void): unknown;
  off?(event: string, listener: (...args: unknown[]) => void): unknown;
}

export interface RenderPlacement {
  /** 1-based terminal column (defaults to top-right beside CLI output). */
  col?: number;
  /** 1-based terminal row (defaults to 2). */
  row?: number;
  /** Display width in terminal columns. */
  widthCols?: number;
}

const KITTY_IMAGE_ID = 4201;

/** Encode a transparent PNG into a Kitty Graphics Protocol escape sequence (4096-byte chunks). */
export function encodeKittyImage(
  png: Buffer,
  opts: { imageId?: number; cols?: number } = {}
): string {
  const b64 = png.toString("base64");
  const imageId = opts.imageId ?? KITTY_IMAGE_ID;
  const colsParam = opts.cols ? `,c=${opts.cols}` : "";
  const chunkSize = 4096;
  const out: string[] = [];

  for (let offset = 0; offset < b64.length; offset += chunkSize) {
    const chunk = b64.slice(offset, offset + chunkSize);
    const more = offset + chunkSize < b64.length ? 1 : 0;
    if (offset === 0) {
      out.push(`\x1b_Ga=T,f=100,i=${imageId},q=2${colsParam},m=${more};${chunk}\x1b\\`);
    } else {
      out.push(`\x1b_Gm=${more};${chunk}\x1b\\`);
    }
  }
  return out.join("");
}

/** Encode a transparent PNG into an iTerm2 OSC 1337 inline image escape sequence. */
export function encodeITerm2Image(png: Buffer, opts: { cols?: number } = {}): string {
  const b64 = png.toString("base64");
  const width = opts.cols ? `width=${opts.cols};` : "";
  return `\x1b]1337;File=inline=1;${width}preserveAspectRatio=1:${b64}\x07`;
}

/** Encode an RGBA frame into a Sixel DCS sequence with transparent background. */
export function encodeSixelImage(frame: RgbaFrame): string {
  const { width, height, rgba } = frame;
  const paletteMap = new Map<number, number>();
  const paletteRgb: Array<[number, number, number]> = [];
  const indexed = new Int16Array(width * height).fill(-1);

  // Quantize to 5-bit per channel so palette stays compact (<= 256 colors)
  for (let i = 0; i < width * height; i++) {
    const a = rgba[i * 4 + 3];
    if (a < 128) continue; // transparent
    const r = rgba[i * 4] & 0xf0;
    const g = rgba[i * 4 + 1] & 0xf0;
    const b = rgba[i * 4 + 2] & 0xf0;
    const key = (r << 16) | (g << 8) | b;
    let idx = paletteMap.get(key);
    if (idx === undefined) {
      if (paletteRgb.length < 255) {
        idx = paletteRgb.length;
        paletteMap.set(key, idx);
        paletteRgb.push([r, g, b]);
      } else {
        idx = 0;
      }
    }
    indexed[i] = idx;
  }

  const parts: string[] = [`\x1bPq"1;1;${width};${height}`];
  for (let i = 0; i < paletteRgb.length; i++) {
    const [r, g, b] = paletteRgb[i];
    const rp = Math.round((r / 255) * 100);
    const gp = Math.round((g / 255) * 100);
    const bp = Math.round((b / 255) * 100);
    parts.push(`#${i};2;${rp};${gp};${bp}`);
  }

  for (let bandY = 0; bandY < height; bandY += 6) {
    const usedColors = new Set<number>();
    for (let dy = 0; dy < 6 && bandY + dy < height; dy++) {
      const rowOffset = (bandY + dy) * width;
      for (let x = 0; x < width; x++) {
        const c = indexed[rowOffset + x];
        if (c >= 0) usedColors.add(c);
      }
    }

    let firstInBand = true;
    for (const colorIdx of usedColors) {
      if (!firstInBand) parts.push("$");
      firstInBand = false;
      parts.push(`#${colorIdx}`);

      let runChar = "";
      let runLen = 0;
      for (let x = 0; x < width; x++) {
        let mask = 0;
        for (let dy = 0; dy < 6 && bandY + dy < height; dy++) {
          if (indexed[(bandY + dy) * width + x] === colorIdx) {
            mask |= 1 << dy;
          }
        }
        const ch = String.fromCharCode(63 + mask);
        if (ch === runChar) {
          runLen++;
        } else {
          if (runLen > 0) {
            parts.push(runLen > 3 ? `!${runLen}${runChar}` : runChar.repeat(runLen));
          }
          runChar = ch;
          runLen = 1;
        }
      }
      if (runLen > 0) {
        parts.push(runLen > 3 ? `!${runLen}${runChar}` : runChar.repeat(runLen));
      }
    }
    if (bandY + 6 < height) {
      parts.push("-");
    }
  }

  parts.push("\x1b\\");
  return parts.join("");
}

export class GraphicsRenderer {
  private readonly stream: OutputStreamLike;
  private capabilities: TerminalCapabilities;
  private cleanupRegistered = false;
  private resizeHandler: (() => void) | null = null;
  private exitHandler: (() => void) | null = null;
  private hasRendered = false;

  constructor(
    capabilities: TerminalCapabilities,
    stream: OutputStreamLike = process.stdout
  ) {
    this.capabilities = capabilities;
    this.stream = stream;
  }

  get protocol(): GraphicsProtocol {
    return this.capabilities.protocol;
  }

  updateCapabilities(capabilities: TerminalCapabilities): void {
    this.capabilities = capabilities;
  }

  /** Format a clear, honest explanation when graphical rendering is unsupported. */
  formatUnsupportedMessage(): string {
    return (
      `[helios-mascot] Graphical rendering is unavailable (${this.capabilities.reason})\n` +
      "No ASCII/Unicode fallback is shown. To view the graphical robot mascot, run in:\n" +
      "  - Windows Terminal v1.22+ (Sixel)\n" +
      "  - WezTerm, Kitty, Ghostty, or iTerm2 (Kitty / iTerm2 / Sixel)"
    );
  }

  /** Render a single transparent PNG/RGBA frame without clearing the entire terminal. */
  renderFrame(frame: RgbaFrame, placement: RenderPlacement = {}): boolean {
    if (this.capabilities.protocol === "none") {
      return false;
    }

    this.ensureLifecycleHooks();

    const cols = this.stream.columns ?? this.capabilities.columns ?? 80;
    const widthCols = placement.widthCols ?? 12;
    const targetCol = placement.col ?? Math.max(1, cols - widthCols - 1);
    const targetRow = placement.row ?? 2;

    let payload = "";
    if (this.capabilities.protocol === "kitty") {
      payload = encodeKittyImage(frame.png, { imageId: KITTY_IMAGE_ID, cols: widthCols });
    } else if (this.capabilities.protocol === "iterm2") {
      payload = encodeITerm2Image(frame.png, { cols: widthCols });
    } else if (this.capabilities.protocol === "sixel") {
      payload = encodeSixelImage(frame);
    }

    // Save cursor (DECSC), move to target position, write image, restore cursor (DECRC)
    this.stream.write(`\x1b7\x1b[${targetRow};${targetCol}H${payload}\x1b8`);
    this.hasRendered = true;
    return true;
  }

  /** Clear any placed Kitty image and restore terminal cursor visibility. */
  cleanup(): void {
    if (this.hasRendered && this.capabilities.protocol === "kitty") {
      this.stream.write(`\x1b_Ga=d,d=I,i=${KITTY_IMAGE_ID},q=2\x1b\\`);
    }
    if (this.hasRendered) {
      this.stream.write("\x1b[?25h");
    }
    this.hasRendered = false;
    this.detachLifecycleHooks();
  }

  private ensureLifecycleHooks(): void {
    if (this.cleanupRegistered) return;
    this.cleanupRegistered = true;

    this.resizeHandler = () => {
      if (this.stream.columns && this.stream.rows) {
        this.capabilities = {
          ...this.capabilities,
          columns: this.stream.columns,
          rows: this.stream.rows,
        };
      }
    };
    this.stream.on?.("resize", this.resizeHandler);

    this.exitHandler = () => {
      this.cleanup();
    };
    process.once("exit", this.exitHandler);
    process.once("SIGINT", this.exitHandler);
    process.once("SIGTERM", this.exitHandler);
  }

  private detachLifecycleHooks(): void {
    if (!this.cleanupRegistered) return;
    this.cleanupRegistered = false;
    if (this.resizeHandler) {
      this.stream.off?.("resize", this.resizeHandler);
      this.resizeHandler = null;
    }
    if (this.exitHandler) {
      process.off("exit", this.exitHandler);
      process.off("SIGINT", this.exitHandler);
      process.off("SIGTERM", this.exitHandler);
      this.exitHandler = null;
    }
  }
}
