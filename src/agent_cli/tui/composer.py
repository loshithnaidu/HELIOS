"""Multiline input composer with history, @mention autocomplete, and popup text preservation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from agent_cli.tools.files import _DEFAULT_IGNORE_DIRS


@dataclass
class InputComposer:
    """Pure-Python multiline composer state (Enter=submit, Shift+Enter/Alt+Enter/Ctrl+J=newline)."""

    lines: list[str] = field(default_factory=lambda: [""])
    cursor_row: int = 0
    cursor_col: int = 0
    history: list[str] = field(default_factory=list)
    history_idx: int = -1
    draft_before_history: str = ""
    suggestions: list[str] = field(default_factory=list)
    suggestion_idx: int = 0
    max_visible_lines: int = 6

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def set_text(self, value: str) -> None:
        self.lines = value.split("\n") if value else [""]
        self.cursor_row = len(self.lines) - 1
        self.cursor_col = len(self.lines[self.cursor_row])

    def insert_char(self, ch: str, workspace_root: Path | None = None) -> None:
        line = self.lines[self.cursor_row]
        self.lines[self.cursor_row] = line[: self.cursor_col] + ch + line[self.cursor_col :]
        self.cursor_col += len(ch)
        self._refresh_suggestions(workspace_root)

    def insert_newline(self) -> None:
        line = self.lines[self.cursor_row]
        left = line[: self.cursor_col]
        right = line[self.cursor_col :]
        self.lines[self.cursor_row] = left
        self.lines.insert(self.cursor_row + 1, right)
        self.cursor_row += 1
        self.cursor_col = 0
        self.dismiss_suggestions()

    def backspace(self, workspace_root: Path | None = None) -> None:
        if self.cursor_col > 0:
            line = self.lines[self.cursor_row]
            self.lines[self.cursor_row] = line[: self.cursor_col - 1] + line[self.cursor_col :]
            self.cursor_col -= 1
        elif self.cursor_row > 0:
            prev = self.lines[self.cursor_row - 1]
            cur = self.lines.pop(self.cursor_row)
            self.cursor_row -= 1
            self.cursor_col = len(prev)
            self.lines[self.cursor_row] = prev + cur
        self._refresh_suggestions(workspace_root)

    def move_left(self) -> None:
        if self.cursor_col > 0:
            self.cursor_col -= 1
        elif self.cursor_row > 0:
            self.cursor_row -= 1
            self.cursor_col = len(self.lines[self.cursor_row])

    def move_right(self) -> None:
        line = self.lines[self.cursor_row]
        if self.cursor_col < len(line):
            self.cursor_col += 1
        elif self.cursor_row < len(self.lines) - 1:
            self.cursor_row += 1
            self.cursor_col = 0

    def move_home(self) -> None:
        self.cursor_col = 0

    def move_end(self) -> None:
        self.cursor_col = len(self.lines[self.cursor_row])

    def move_up(self) -> None:
        if self.suggestions:
            self.suggestion_idx = (self.suggestion_idx - 1) % len(self.suggestions)
            return
        if self.cursor_row > 0:
            self.cursor_row -= 1
            self.cursor_col = min(self.cursor_col, len(self.lines[self.cursor_row]))

    def move_down(self) -> None:
        if self.suggestions:
            self.suggestion_idx = (self.suggestion_idx + 1) % len(self.suggestions)
            return
        if self.cursor_row < len(self.lines) - 1:
            self.cursor_row += 1
            self.cursor_col = min(self.cursor_col, len(self.lines[self.cursor_row]))

    def history_prev(self) -> None:
        """Explicitly recall the previous submitted prompt (Alt+Up)."""
        if not self.history:
            return
        if self.history_idx == -1:
            self.draft_before_history = self.text
            self.history_idx = len(self.history) - 1
        elif self.history_idx > 0:
            self.history_idx -= 1
        self.set_text(self.history[self.history_idx])

    def history_next(self) -> None:
        """Explicitly step forward through submitted prompt history (Alt+Down)."""
        if self.history_idx == -1:
            return
        if self.history_idx < len(self.history) - 1:
            self.history_idx += 1
            self.set_text(self.history[self.history_idx])
        else:
            self.history_idx = -1
            self.set_text(self.draft_before_history)

    def accept_suggestion(self) -> bool:
        if not self.suggestions:
            return False
        chosen = self.suggestions[self.suggestion_idx]
        line = self.lines[self.cursor_row]
        prefix = line[: self.cursor_col]
        at_idx = prefix.rfind("@")
        slash_idx = prefix.rfind("/")
        if at_idx >= 0 and at_idx > slash_idx:
            new_prefix = prefix[: at_idx + 1] + chosen + " "
        elif slash_idx == 0:
            new_prefix = chosen + " "
        else:
            return False
        self.lines[self.cursor_row] = new_prefix + line[self.cursor_col :]
        self.cursor_col = len(new_prefix)
        self.dismiss_suggestions()
        return True

    def dismiss_suggestions(self) -> None:
        self.suggestions = []
        self.suggestion_idx = 0

    def submit(self) -> str:
        submitted = self.text.strip()
        if submitted:
            self.history.append(self.text)
        self.history_idx = -1
        self.draft_before_history = ""
        self.lines = [""]
        self.cursor_row = 0
        self.cursor_col = 0
        self.dismiss_suggestions()
        return submitted

    def _refresh_suggestions(self, workspace_root: Path | None) -> None:
        prefix = self.lines[self.cursor_row][: self.cursor_col]
        if prefix.startswith("/") and " " not in prefix:
            cmds = ["/plan", "/act", "/diff", "/rewind", "/compact", "/cost", "/state", "/sessions", "/exit"]
            self.suggestions = [c for c in cmds if c.startswith(prefix.lower())][:6]
            self.suggestion_idx = 0
            return

        at_idx = prefix.rfind("@")
        if at_idx >= 0 and (at_idx == 0 or prefix[at_idx - 1].isspace()):
            needle = prefix[at_idx + 1 :].lower()
            if needle.startswith("symbol:"):
                self.suggestions = []
                return
            if workspace_root is not None and workspace_root.is_dir():
                matches: list[str] = []
                for p in sorted(workspace_root.rglob("*")):
                    if any(part in _DEFAULT_IGNORE_DIRS or part == ".agent" for part in p.parts):
                        continue
                    if p.is_file():
                        rel = p.relative_to(workspace_root).as_posix()
                        if needle in rel.lower():
                            matches.append(rel)
                            if len(matches) >= 6:
                                break
                self.suggestions = matches
                self.suggestion_idx = 0
                return
        self.dismiss_suggestions()
