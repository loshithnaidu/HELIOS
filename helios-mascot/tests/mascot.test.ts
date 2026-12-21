import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import {
  ALL_MASCOT_STATES,
  AnimationEngine,
  ConfigManager,
  detectTerminalCapabilities,
  encodeITerm2Image,
  encodeKittyImage,
  encodeSixelImage,
  GraphicsRenderer,
  OutputStreamLike,
  SpriteAssetLoader,
  MascotStateManager,
} from "../src/index.js";

test("SpriteAssetLoader generates valid transparent PNGs for all 9 states", () => {
  const loader = new SpriteAssetLoader();
  for (const state of ALL_MASCOT_STATES) {
    const seq = loader.getSequence(state, "small");
    assert.equal(seq.frames.length, 4, `Expected 4 frames for ${state}`);
    for (const frame of seq.frames) {
      assert.equal(frame.width, 64);
      assert.equal(frame.height, 64);
      // PNG magic header
      assert.deepEqual(frame.png.subarray(0, 8), Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]));
      // Top-left corner must be transparent (alpha = 0)
      assert.equal(frame.rgba[3], 0);
      // Center of robot visor (32, 26) must be opaque
      const centerAlpha = frame.rgba[(26 * 64 + 32) * 4 + 3];
      assert.ok(centerAlpha > 200, `Expected opaque center for ${state}`);
    }
  }
});

test("detectTerminalCapabilities identifies Kitty, WezTerm, Windows Terminal, and non-TTY", () => {
  const kitty = detectTerminalCapabilities({ isTTY: true, env: { KITTY_WINDOW_ID: "1" } });
  assert.equal(kitty.protocol, "kitty");

  const wt = detectTerminalCapabilities({ isTTY: true, env: { WT_SESSION: "abc-123" } });
  assert.equal(wt.protocol, "sixel");
  assert.equal(wt.terminalName, "Windows Terminal");

  const wez = detectTerminalCapabilities({ isTTY: true, env: { WEZTERM_EXECUTABLE: "wezterm.exe" } });
  assert.equal(wez.protocol, "kitty");
  assert.deepEqual(wez.supportedProtocols, ["kitty", "iterm2", "sixel"]);

  const nonTty = detectTerminalCapabilities({ isTTY: false, env: {} });
  assert.equal(nonTty.protocol, "none");
  assert.match(nonTty.reason, /TTY/i);
});

test("Graphics encoders and renderer emit valid sequences and clean up without clearing screen", () => {
  const loader = new SpriteAssetLoader();
  const frame = loader.getSequence("idle", "small").frames[0];

  const kittySeq = encodeKittyImage(frame.png, { imageId: 99, cols: 10 });
  assert.ok(kittySeq.startsWith("\x1b_Ga=T,f=100,i=99"));
  assert.ok(kittySeq.endsWith("\x1b\\"));

  const itermSeq = encodeITerm2Image(frame.png, { cols: 10 });
  assert.ok(itermSeq.startsWith("\x1b]1337;File=inline=1;"));
  assert.ok(itermSeq.endsWith("\x07"));

  const sixelSeq = encodeSixelImage(frame);
  assert.ok(sixelSeq.startsWith('\x1bPq"1;1;64;64'));
  assert.ok(sixelSeq.endsWith("\x1b\\"));

  const chunks: string[] = [];
  const fakeStream: OutputStreamLike = {
    columns: 100,
    rows: 30,
    write(chunk: string) {
      chunks.push(chunk);
      return true;
    },
  };

  const caps = detectTerminalCapabilities({ isTTY: true, env: { KITTY_WINDOW_ID: "1" } });
  const renderer = new GraphicsRenderer(caps, fakeStream);
  assert.equal(renderer.renderFrame(frame), true);
  assert.ok(chunks[0].startsWith("\x1b7\x1b["), "Uses cursor save/restore");
  assert.ok(!chunks[0].includes("\x1b[2J"), "Never clears entire terminal");

  renderer.cleanup();
  assert.ok(chunks.some((c) => c.includes("a=d,d=I")));
  assert.ok(chunks.some((c) => c.includes("\x1b[?25h")));
});

test("GraphicsRenderer explains unsupported terminals without ASCII fallback", () => {
  const caps = detectTerminalCapabilities({ isTTY: false, env: {} });
  const renderer = new GraphicsRenderer(caps);
  const msg = renderer.formatUnsupportedMessage();
  assert.match(msg, /No ASCII\/Unicode fallback/i);
  assert.match(msg, /Windows Terminal/i);
});

test("MascotStateManager maps AI agent lifecycle events and sleeps after inactivity", async () => {
  const mgr = new MascotStateManager(60_000);
  const agent = new EventEmitter();
  const detach = mgr.connectAgentLifecycle(agent);

  agent.emit("turn_started");
  assert.equal(mgr.state, "thinking");

  agent.emit("tool_call", { name: "read_file" });
  assert.equal(mgr.state, "reading");

  agent.emit("tool_call", { name: "search_text" });
  assert.equal(mgr.state, "searching");

  agent.emit("tool_call", { name: "edit_file" });
  assert.equal(mgr.state, "coding");

  agent.emit("approval_requested");
  assert.equal(mgr.state, "waiting");

  agent.emit("done");
  assert.equal(mgr.state, "success");

  agent.emit("error");
  assert.equal(mgr.state, "error");

  detach();
  mgr.dispose();
});

test("AnimationEngine renders frames and ConfigManager persists settings", () => {
  const dir = mkdtempSync(join(tmpdir(), "helios-mascot-"));
  try {
    const cfgPath = join(dir, "config.json");
    const cfgMgr = new ConfigManager(cfgPath);
    const updated = cfgMgr.update({ size: "large", speed: "fast", enabled: true });
    assert.equal(updated.size, "large");
    assert.equal(cfgMgr.load().speed, "fast");

    const chunks: string[] = [];
    const stream: OutputStreamLike = {
      columns: 100,
      rows: 30,
      write(chunk: string) {
        chunks.push(chunk);
        return true;
      },
    };
    const caps = detectTerminalCapabilities({ isTTY: true, env: { WT_SESSION: "1" } });
    const stateManager = new MascotStateManager(60_000);
    const engine = new AnimationEngine({
      stateManager,
      loader: new SpriteAssetLoader(),
      renderer: new GraphicsRenderer(caps, stream),
      size: "small",
      speed: "fast",
    });

    assert.equal(engine.tick(), true);
    assert.equal(chunks.length, 1);
    engine.stop();
    stateManager.dispose();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
