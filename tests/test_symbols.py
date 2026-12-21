"""Tests for incremental SQLite + tree-sitter symbol index."""

from __future__ import annotations

from pathlib import Path

from agent_cli.tools.symbols import SymbolIndex


def test_symbol_index_incremental_lookup_and_references(tmp_path: Path) -> None:
    (tmp_path / "math_ops.py").write_text(
        "class Calculator:\n"
        "    def multiply(self, a: int, b: int) -> int:\n"
        "        return a * b\n",
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text(
        "from math_ops import Calculator\n\n"
        "def run():\n"
        "    calc = Calculator()\n"
        "    return calc.multiply(3, 4)\n",
        encoding="utf-8",
    )

    idx = SymbolIndex(tmp_path)
    stats1 = idx.index_workspace()
    assert stats1["indexed"] == 2
    assert stats1["skipped"] == 0

    # Second run with no changes should skip both files
    stats2 = idx.index_workspace()
    assert stats2["indexed"] == 0
    assert stats2["skipped"] == 2

    syms = idx.get_symbol("multiply")
    assert len(syms) == 1
    assert syms[0].name == "Calculator.multiply"
    assert syms[0].kind == "method"
    assert syms[0].path == "math_ops.py"

    refs = idx.find_references("multiply")
    assert any(r.path == "app.py" and "calc.multiply(3, 4)" in r.context for r in refs)

    rmap = idx.repo_map()
    assert "math_ops.py:" in rmap
    assert "Calculator.multiply" in rmap
