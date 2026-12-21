/** Pure-TypeScript RGBA canvas and transparent PNG encoder (zero native deps). */

import { deflateSync } from "node:zlib";

export interface RgbaColor {
  r: number;
  g: number;
  b: number;
  a: number;
}

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type: string, data: Uint8Array): Buffer {
  const typeBytes = Buffer.from(type, "ascii");
  const lenBuf = Buffer.allocUnsafe(4);
  lenBuf.writeUInt32BE(data.length, 0);

  const crcInput = Buffer.concat([typeBytes, data]);
  const crcBuf = Buffer.allocUnsafe(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);

  return Buffer.concat([lenBuf, typeBytes, data, crcBuf]);
}

/** Encode an RGBA buffer (width * height * 4) into a transparent PNG. */
export function encodePng(width: number, height: number, rgba: Uint8Array): Buffer {
  if (rgba.length !== width * height * 4) {
    throw new Error(`Invalid RGBA buffer length: expected ${width * height * 4}, got ${rgba.length}`);
  }

  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

  const ihdr = Buffer.allocUnsafe(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type: RGBA
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const stride = width * 4;
  const raw = Buffer.allocUnsafe(height * (1 + stride));
  for (let y = 0; y < height; y++) {
    const rowStart = y * (1 + stride);
    raw[rowStart] = 0; // filter type 0 (None)
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), rowStart + 1);
  }

  const idat = deflateSync(raw, { level: 6 });

  return Buffer.concat([
    signature,
    makeChunk("IHDR", ihdr),
    makeChunk("IDAT", idat),
    makeChunk("IEND", Buffer.alloc(0)),
  ]);
}

/** Lightweight software RGBA rasterizer for crisp, anti-aliased robot sprites. */
export class RgbaCanvas {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8Array;

  constructor(width: number, height: number) {
    this.width = width;
    this.height = height;
    this.data = new Uint8Array(width * height * 4);
  }

  blendPixel(x: number, y: number, color: RgbaColor, coverage = 1): void {
    const xi = Math.round(x);
    const yi = Math.round(y);
    if (xi < 0 || xi >= this.width || yi < 0 || yi >= this.height) {
      return;
    }
    const srcA = (color.a / 255) * Math.max(0, Math.min(1, coverage));
    if (srcA <= 0) return;

    const idx = (yi * this.width + xi) * 4;
    const dstA = this.data[idx + 3] / 255;
    const outA = srcA + dstA * (1 - srcA);
    if (outA <= 0) return;

    this.data[idx] = Math.round((color.r * srcA + this.data[idx] * dstA * (1 - srcA)) / outA);
    this.data[idx + 1] = Math.round(
      (color.g * srcA + this.data[idx + 1] * dstA * (1 - srcA)) / outA
    );
    this.data[idx + 2] = Math.round(
      (color.b * srcA + this.data[idx + 2] * dstA * (1 - srcA)) / outA
    );
    this.data[idx + 3] = Math.round(outA * 255);
  }

  fillCircle(cx: number, cy: number, radius: number, color: RgbaColor): void {
    const minX = Math.floor(cx - radius - 1);
    const maxX = Math.ceil(cx + radius + 1);
    const minY = Math.floor(cy - radius - 1);
    const maxY = Math.ceil(cy + radius + 1);
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const dist = Math.hypot(x - cx, y - cy);
        const cov = Math.max(0, Math.min(1, radius + 0.5 - dist));
        if (cov > 0) this.blendPixel(x, y, color, cov);
      }
    }
  }

  fillRoundedRect(
    x: number,
    y: number,
    w: number,
    h: number,
    radius: number,
    color: RgbaColor
  ): void {
    const r = Math.min(radius, w / 2, h / 2);
    const x0 = Math.floor(x - 1);
    const x1 = Math.ceil(x + w + 1);
    const y0 = Math.floor(y - 1);
    const y1 = Math.ceil(y + h + 1);
    const innerLeft = x + r;
    const innerRight = x + w - r;
    const innerTop = y + r;
    const innerBottom = y + h - r;

    for (let py = y0; py <= y1; py++) {
      for (let px = x0; px <= x1; px++) {
        const clampedX = Math.max(innerLeft, Math.min(innerRight, px));
        const clampedY = Math.max(innerTop, Math.min(innerBottom, py));
        const dist = Math.hypot(px - clampedX, py - clampedY);
        const cov = Math.max(0, Math.min(1, r + 0.5 - dist));
        if (cov > 0) this.blendPixel(px, py, color, cov);
      }
    }
  }

  drawLine(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    thickness: number,
    color: RgbaColor
  ): void {
    const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) * 2));
    const r = thickness / 2;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      this.fillCircle(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, color);
    }
  }
}
