"""Integrated unified & side-by-side diff viewer for HELIOS TUI v2."""

from __future__ import annotations

from dataclasses import dataclass

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent_cli.tui.theme import HeliosTheme


@dataclass(frozen=True)
class DiffHunk:
    header: str
    lines: list[str]


@dataclass(frozen=True)
class FileDiff:
    path: str
    additions: int
    removals: int
    hunks: list[DiffHunk]


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse unified diff text into structured per-file hunks."""
    files: list[FileDiff] = []
    cur_path = ""
    cur_hunks: list[DiffHunk] = []
    cur_hunk_hdr = ""
    cur_lines: list[str] = []
    adds = 0
    rems = 0

    def _flush_hunk() -> None:
        nonlocal cur_hunk_hdr, cur_lines
        if cur_hunk_hdr or cur_lines:
            cur_hunks.append(DiffHunk(header=cur_hunk_hdr, lines=list(cur_lines)))
            cur_hunk_hdr = ""
            cur_lines = []

    def _flush_file() -> None:
        nonlocal cur_path, cur_hunks, adds, rems
        _flush_hunk()
        if cur_path:
            files.append(FileDiff(path=cur_path, additions=adds, removals=rems, hunks=list(cur_hunks)))
            cur_path = ""
            cur_hunks = []
            adds = 0
            rems = 0

    for line in diff_text.splitlines():
        if line.startswith("--- "):
            continue
        if line.startswith("+++ "):
            _flush_file()
            raw = line[4:].strip()
            cur_path = raw.removeprefix("working/").removeprefix("b/")
            continue
        if line.startswith("@@"):
            _flush_hunk()
            cur_hunk_hdr = line
            continue
        if line.startswith("+"):
            adds += 1
        elif line.startswith("-"):
            rems += 1
        cur_lines.append(line)

    _flush_file()
    return files


def render_diff_viewer(
    diff_text: str,
    theme: HeliosTheme,
    *,
    width: int = 100,
    expanded: bool = True,
) -> RenderableType:
    """Render unified diff on narrow terminals (<120 cols) or side-by-side on wide terminals."""
    parsed = parse_unified_diff(diff_text)
    if not parsed:
        return Panel(Text(diff_text or "(no changes)", style=theme.muted), title="Diff Viewer", border_style=theme.border)

    blocks: list[RenderableType] = []
    for fdiff in parsed:
        hdr = Text()
        hdr.append(f"  {fdiff.path}  ", style=f"bold {theme.text}")
        hdr.append(f"+{fdiff.additions} ", style=theme.success)
        hdr.append(f"-{fdiff.removals}", style=theme.error)
        blocks.append(hdr)

        if not expanded:
            continue

        if width >= 120:
            tbl = Table.grid(expand=True)
            tbl.add_column(ratio=1)
            tbl.add_column(ratio=1)
            for hunk in fdiff.hunks:
                for ln in hunk.lines[:60]:
                    if ln.startswith("-"):
                        tbl.add_row(Text(f"- {ln[1:]}", style=theme.error), Text("", style=theme.muted))
                    elif ln.startswith("+"):
                        tbl.add_row(Text("", style=theme.muted), Text(f"+ {ln[1:]}", style=theme.success))
                    else:
                        ctx = ln[1:] if ln.startswith(" ") else ln
                        tbl.add_row(Text(f"  {ctx}", style=theme.muted), Text(f"  {ctx}", style=theme.muted))
            blocks.append(tbl)
        else:
            txt = Text()
            for hunk in fdiff.hunks:
                if hunk.header:
                    txt.append(f"  {hunk.header}\n", style=theme.secondary)
                for ln in hunk.lines[:60]:
                    if ln.startswith("-"):
                        txt.append(f"  - {ln[1:]}\n", style=theme.error)
                    elif ln.startswith("+"):
                        txt.append(f"  + {ln[1:]}\n", style=theme.success)
                    else:
                        ctx = ln[1:] if ln.startswith(" ") else ln
                        txt.append(f"    {ctx}\n", style=theme.muted)
            blocks.append(txt)

    return Panel(Group(*blocks), title="Diff Viewer (Esc Close)", border_style=theme.border, padding=(0, 1))
