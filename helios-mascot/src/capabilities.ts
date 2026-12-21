/** Automatic terminal graphics capability detection (Kitty, iTerm2, Sixel). */

import { GraphicsProtocol, TerminalCapabilities } from "./types.js";

export interface DetectionEnv {
  env?: NodeJS.ProcessEnv;
  isTTY?: boolean;
  columns?: number;
  rows?: number;
  platform?: NodeJS.Platform;
  preferredProtocol?: GraphicsProtocol | "auto";
}

/**
 * Detect which graphical terminal image protocol is supported in the current session.
 * Never silently falls back to ASCII art; returns ``protocol: "none"`` with a clear reason.
 */
export function detectTerminalCapabilities(opts: DetectionEnv = {}): TerminalCapabilities {
  const env = opts.env ?? process.env;
  const isTTY = opts.isTTY ?? Boolean(process.stdout.isTTY);
  const columns = opts.columns ?? process.stdout.columns ?? 80;
  const rows = opts.rows ?? process.stdout.rows ?? 24;
  const platform = opts.platform ?? process.platform;

  const term = (env.TERM ?? "").toLowerCase();
  const termProgram = (env.TERM_PROGRAM ?? "").toLowerCase();
  const hasKitty = Boolean(env.KITTY_WINDOW_ID) || term.includes("kitty");
  const hasWezTerm = Boolean(env.WEZTERM_EXECUTABLE) || termProgram === "wezterm";
  const hasITerm2 = termProgram === "iterm.app";
  const hasWindowsTerminal = Boolean(env.WT_SESSION);
  const hasGhostty = termProgram === "ghostty" || term.includes("ghostty");
  const hasSixelTerm =
    term.includes("sixel") ||
    term.includes("mlterm") ||
    term.includes("foot") ||
    termProgram === "vscode" ||
    termProgram === "mintty";

  if (!isTTY) {
    return {
      isTTY: false,
      protocol: "none",
      supportedProtocols: [],
      terminalName: termProgram || term || "non-tty",
      platform,
      columns,
      rows,
      reason:
        "stdout is not an interactive TTY (piped/captured output or TERM=dumb). " +
        "Graphical terminal protocols require an interactive TTY.",
    };
  }

  const supported: GraphicsProtocol[] = [];
  let terminalName = termProgram || term || "unknown";

  if (hasKitty) {
    terminalName = "Kitty";
    supported.push("kitty");
  } else if (hasGhostty) {
    terminalName = "Ghostty";
    supported.push("kitty");
  } else if (hasWezTerm) {
    terminalName = "WezTerm";
    supported.push("kitty", "iterm2", "sixel");
  } else if (hasITerm2) {
    terminalName = "iTerm2";
    supported.push("iterm2", "sixel");
  } else if (hasWindowsTerminal) {
    terminalName = "Windows Terminal";
    supported.push("sixel");
  } else if (hasSixelTerm) {
    terminalName = termProgram || term;
    supported.push("sixel");
  }

  if (opts.preferredProtocol && opts.preferredProtocol !== "auto") {
    if (supported.includes(opts.preferredProtocol)) {
      return {
        isTTY: true,
        protocol: opts.preferredProtocol,
        supportedProtocols: supported,
        terminalName,
        platform,
        columns,
        rows,
        reason: `Using configured protocol '${opts.preferredProtocol}' on ${terminalName}.`,
      };
    }
    return {
      isTTY: true,
      protocol: "none",
      supportedProtocols: supported,
      terminalName,
      platform,
      columns,
      rows,
      reason:
        `Preferred protocol '${opts.preferredProtocol}' is not supported by ${terminalName}. ` +
        `Supported: ${supported.length ? supported.join(", ") : "none"}.`,
    };
  }

  if (supported.length > 0) {
    return {
      isTTY: true,
      protocol: supported[0],
      supportedProtocols: supported,
      terminalName,
      platform,
      columns,
      rows,
      reason: `Detected ${terminalName} supporting ${supported.join(", ")}.`,
    };
  }

  return {
    isTTY: true,
    protocol: "none",
    supportedProtocols: [],
    terminalName,
    platform,
    columns,
    rows,
    reason:
      `Terminal '${terminalName}' does not advertise Kitty, iTerm2, or Sixel graphics support. ` +
      "On Windows, use Windows Terminal v1.22+ (Sixel) or WezTerm (Kitty/iTerm2/Sixel).",
  };
}
