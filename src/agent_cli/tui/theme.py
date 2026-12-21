"""HELIOS TUI v2 design system (HELIOS Dark & terminal-native fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ThemeName = Literal["helios-dark", "terminal-native"]


@dataclass(frozen=True)
class HeliosTheme:
    """Consistent, restrained color tokens for HELIOS TUI v2."""

    name: ThemeName
    primary: str
    secondary: str
    mint: str
    purple: str
    plan_accent: str
    build_accent: str
    text: str
    muted: str
    success: str
    warning: str
    error: str
    border: str
    user_bar: str

    def mode_accent(self, mode: str) -> str:
        return self.plan_accent if mode.lower() == "plan" else self.build_accent


HELIOS_DARK = HeliosTheme(
    name="helios-dark",
    primary="cyan",
    secondary="bright_blue",
    mint="bright_green",
    purple="medium_purple1",
    plan_accent="blue",
    build_accent="cyan",
    text="white",
    muted="bright_black",
    success="bright_green",
    warning="yellow",
    error="red",
    border="bright_black",
    user_bar="cyan",
)

TERMINAL_NATIVE = HeliosTheme(
    name="terminal-native",
    primary="cyan",
    secondary="blue",
    mint="green",
    purple="magenta",
    plan_accent="blue",
    build_accent="cyan",
    text="default",
    muted="dim",
    success="green",
    warning="yellow",
    error="red",
    border="dim",
    user_bar="cyan",
)

THEMES: dict[ThemeName, HeliosTheme] = {
    "helios-dark": HELIOS_DARK,
    "terminal-native": TERMINAL_NATIVE,
}


def get_theme(name: ThemeName = "helios-dark") -> HeliosTheme:
    return THEMES.get(name, HELIOS_DARK)
