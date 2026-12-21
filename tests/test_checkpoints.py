"""Tests for shadow checkpoints (/diff and /rewind)."""

from __future__ import annotations

from pathlib import Path

from agent_cli.storage.checkpoints import CheckpointManager


def test_checkpoint_diff_and_rewind(tmp_path: Path) -> None:
    existing = tmp_path / "mod.py"
    existing.write_text("x = 1\n", encoding="utf-8")
    created = tmp_path / "brand_new.py"

    mgr = CheckpointManager(tmp_path)
    cp = mgr.create_checkpoint("before edit", [existing, created])

    # Mutate existing and create new file
    existing.write_text("x = 42\n", encoding="utf-8")
    created.write_text("y = 99\n", encoding="utf-8")

    diff_text = mgr.diff_checkpoint(cp.id)
    assert "-x = 1" in diff_text
    assert "+x = 42" in diff_text
    assert "+y = 99" in diff_text

    restored = mgr.rewind_checkpoint(cp.id)
    assert "mod.py" in restored
    assert "brand_new.py" in restored
    assert existing.read_text(encoding="utf-8") == "x = 1\n"
    assert not created.exists()
