"""Tests for file reading, searching, and atomic edit-with-verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_cli.tools.files import edit_file, read_file, search_text


def test_read_file_line_range_and_truncation(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_text("\n".join(f"x_{i} = {i}" for i in range(1, 21)), encoding="utf-8")

    res = read_file(target, start_line=5, end_line=10, workspace_root=tmp_path)
    assert res.start_line == 5
    assert res.end_line == 10
    assert res.truncated is False
    assert "5: x_5 = 5" in res.content
    assert "10: x_10 = 10" in res.content
    assert "11: x_11" not in res.content


def test_edit_file_reports_only_newly_introduced_errors(tmp_path: Path) -> None:
    target = tmp_path / "broken.py"
    # Pre-existing syntax error on line 1
    target.write_text("def broken(:\n    pass\n\ndef ok():\n    return 1\n", encoding="utf-8")

    # Edit ok() cleanly -> pre-existing error is suppressed, 0 new errors
    res_clean = edit_file(
        target,
        old_text="def ok():\n    return 1",
        new_text="def ok():\n    return 2",
        run_linter=False,
        workspace_root=tmp_path,
    )
    assert res_clean.ok is True
    assert res_clean.new_errors == []
    assert res_clean.preexisting_error_count >= 1

    # Now introduce a new syntax error in ok() -> only the new error is reported
    res_bad = edit_file(
        target,
        old_text="def ok():\n    return 2",
        new_text="def ok():\n    return (2 +",
        run_linter=False,
        workspace_root=tmp_path,
    )
    assert res_bad.ok is False
    assert len(res_bad.new_errors) >= 1


def test_edit_file_create_and_ambiguity_guard(tmp_path: Path) -> None:
    target = tmp_path / "new_mod.py"
    created = edit_file(
        target,
        old_text="",
        new_text="a = 1\na = 1\n",
        create_if_missing=True,
        run_linter=False,
        workspace_root=tmp_path,
    )
    assert created.created is True
    assert created.ok is True

    with pytest.raises(ValueError, match="matched 2 times"):
        edit_file(
            target,
            old_text="a = 1",
            new_text="a = 2",
            run_linter=False,
            workspace_root=tmp_path,
        )


def test_search_text_skips_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("needle", encoding="utf-8")
    (tmp_path / "app.py").write_text("def find_needle():\n    return 'needle'\n", encoding="utf-8")

    matches = search_text("needle", root=tmp_path, workspace_root=tmp_path)
    assert len(matches) == 2
    assert all(".git" not in m.path for m in matches)


def test_edit_file_whitespace_and_ast_fallback_anchoring(tmp_path: Path) -> None:
    target = tmp_path / "anchored.py"
    target.write_text("def greet(name):\n    return f'hi {name}'\n", encoding="utf-8")

    # Whitespace-normalized fallback
    res_ws = edit_file(
        target,
        old_text="  def greet(name):\nreturn f'hi {name}'",
        new_text="def greet(name):\n    return f'hello {name}'",
        run_linter=False,
        workspace_root=tmp_path,
    )
    assert res_ws.ok is True
    assert res_ws.patch_strategy == "whitespace_normalized"

    # AST symbol fallback
    res_ast = edit_file(
        target,
        old_text="",
        new_text="def greet(name):\n    return f'hey {name}'",
        symbol_name="greet",
        run_linter=False,
        workspace_root=tmp_path,
    )
    assert res_ast.ok is True
    assert res_ast.patch_strategy == "ast_symbol"
    assert "hey" in target.read_text(encoding="utf-8")
