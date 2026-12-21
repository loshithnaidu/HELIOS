"""Tests for @mentions expansion and custom slash commands."""

from __future__ import annotations

from pathlib import Path

from agent_cli.core.commands import load_slash_commands
from agent_cli.core.mentions import expand_mentions


def test_expand_mentions_file_dir_and_symbol(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "util.py").write_text("def helper(x: int) -> int:\n    return x + 1\n", encoding="utf-8")

    expanded = expand_mentions(
        "Inspect @pkg/util.py and @pkg and @symbol:helper",
        tmp_path,
    )
    assert '<mention file="pkg/util.py">' in expanded
    assert "def helper" in expanded
    assert '<mention dir="pkg">' in expanded
    assert "util.py" in expanded
    assert '<mention symbol="helper">' in expanded


def test_load_and_render_custom_slash_commands(tmp_path: Path) -> None:
    cmd_dir = tmp_path / ".agent" / "commands"
    cmd_dir.mkdir(parents=True)
    (cmd_dir / "review.md").write_text(
        "Review the following target carefully: $ARGUMENTS",
        encoding="utf-8",
    )

    cmds = load_slash_commands(tmp_path)
    assert "review" in cmds
    rendered = cmds["review"].render("src/app.py")
    assert rendered == "Review the following target carefully: src/app.py"
