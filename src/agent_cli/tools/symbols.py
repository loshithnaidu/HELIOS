"""Incremental SQLite + tree-sitter symbol and reference index."""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    import tree_sitter
    import tree_sitter_python as tspython

    _PY_LANGUAGE = tree_sitter.Language(tspython.language())
except Exception:  # pragma: no cover
    _PY_LANGUAGE = None

from agent_cli.tools.files import _DEFAULT_IGNORE_DIRS, resolve_workspace_path


@dataclass(frozen=True)
class SymbolRecord:
    """Indexed symbol definition."""

    name: str
    kind: str
    path: str
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""

    def format_for_llm(self) -> str:
        doc = f"\n  doc: {self.docstring}" if self.docstring else ""
        return (
            f"{self.kind} {self.name} ({self.path}:{self.start_line}-{self.end_line})\n"
            f"  sig: {self.signature}{doc}"
        )


@dataclass(frozen=True)
class ReferenceRecord:
    """Indexed symbol reference/call site."""

    symbol: str
    path: str
    line: int
    context: str

    def format_for_llm(self) -> str:
        return f"{self.path}:{self.line}: {self.context}"


class SymbolIndex:
    """Incremental SQLite-backed code symbol and reference index."""

    def __init__(self, workspace_root: str | Path, db_path: str | Path | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        default_db = self.workspace_root / ".agent" / "index.sqlite"
        self.db_path = Path(db_path).resolve() if db_path else default_db
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS files (
                    path TEXT PRIMARY KEY,
                    mtime_ns INTEGER NOT NULL,
                    size INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS symbols (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    path TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    signature TEXT NOT NULL,
                    docstring TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
                CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(path);

                CREATE TABLE IF NOT EXISTS refs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    path TEXT NOT NULL,
                    line INTEGER NOT NULL,
                    context TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_refs_symbol ON refs(symbol);
                CREATE INDEX IF NOT EXISTS idx_refs_path ON refs(path);
                """
            )

    def _iter_source_files(self) -> Iterable[Path]:
        for dirpath, dirnames, filenames in os.walk(self.workspace_root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _DEFAULT_IGNORE_DIRS and d != ".agent"
            )
            for fname in sorted(filenames):
                p = Path(dirpath) / fname
                if p.suffix.lower() in (".py",):
                    yield p

    def _extract_python_symbols_and_refs(
        self, rel_path: str, content: str
    ) -> tuple[list[SymbolRecord], list[ReferenceRecord]]:
        lines = content.splitlines()
        symbols: list[SymbolRecord] = []
        refs: list[ReferenceRecord] = []

        if _PY_LANGUAGE is not None:
            parser = tree_sitter.Parser(_PY_LANGUAGE)
            tree = parser.parse(content.encode("utf-8"))
            src_bytes = content.encode("utf-8")

            def _node_text(node: tree_sitter.Node) -> str:
                return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

            def _walk(node: tree_sitter.Node, current_class: str | None = None) -> None:
                if node.type in ("function_definition", "class_definition"):
                    name_node = node.child_by_field_name("name")
                    if name_node is not None:
                        raw_name = _node_text(name_node)
                        kind = "class" if node.type == "class_definition" else (
                            "method" if current_class else "function"
                        )
                        qual_name = f"{current_class}.{raw_name}" if (current_class and kind == "method") else raw_name
                        start_line = node.start_point[0] + 1
                        end_line = node.end_point[0] + 1
                        sig_line = lines[start_line - 1].strip() if start_line - 1 < len(lines) else raw_name
                        symbols.append(
                            SymbolRecord(
                                name=qual_name,
                                kind=kind,
                                path=rel_path,
                                start_line=start_line,
                                end_line=end_line,
                                signature=sig_line[:200],
                            )
                        )
                        next_class = raw_name if node.type == "class_definition" else current_class
                        for child in node.children:
                            _walk(child, next_class)
                        return
                elif node.type == "identifier":
                    ident = _node_text(node)
                    line_no = node.start_point[0] + 1
                    ctx = lines[line_no - 1].strip()[:200] if line_no - 1 < len(lines) else ident
                    refs.append(
                        ReferenceRecord(
                            symbol=ident,
                            path=rel_path,
                            line=line_no,
                            context=ctx,
                        )
                    )
                for child in node.children:
                    _walk(child, current_class)

            _walk(tree.root_node)
        else:
            # Regex fallback if tree-sitter is unavailable
            for idx, line in enumerate(lines, start=1):
                m = re.match(r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)", line)
                if m:
                    kind = "class" if m.group(1) == "class" else "function"
                    symbols.append(
                        SymbolRecord(
                            name=m.group(2),
                            kind=kind,
                            path=rel_path,
                            start_line=idx,
                            end_line=idx,
                            signature=line.strip()[:200],
                        )
                    )
        return symbols, refs

    def index_workspace(self) -> dict[str, int]:
        """Incrementally index changed/new files and prune deleted files."""
        indexed = 0
        skipped = 0
        removed = 0

        current_files: dict[str, Path] = {}
        for p in self._iter_source_files():
            rel = p.relative_to(self.workspace_root).as_posix()
            current_files[rel] = p

        with self._connect() as conn:
            existing = {
                row["path"]: (row["mtime_ns"], row["size"])
                for row in conn.execute("SELECT path, mtime_ns, size FROM files").fetchall()
            }

            for stale_path in set(existing) - set(current_files):
                conn.execute("DELETE FROM files WHERE path = ?", (stale_path,))
                conn.execute("DELETE FROM symbols WHERE path = ?", (stale_path,))
                conn.execute("DELETE FROM refs WHERE path = ?", (stale_path,))
                removed += 1

            for rel, p in current_files.items():
                stat = p.stat()
                prev = existing.get(rel)
                if prev == (stat.st_mtime_ns, stat.st_size):
                    skipped += 1
                    continue

                content = p.read_text(encoding="utf-8", errors="replace")
                symbols, refs = self._extract_python_symbols_and_refs(rel, content)

                conn.execute("DELETE FROM symbols WHERE path = ?", (rel,))
                conn.execute("DELETE FROM refs WHERE path = ?", (rel,))
                conn.execute(
                    "INSERT OR REPLACE INTO files(path, mtime_ns, size) VALUES (?, ?, ?)",
                    (rel, stat.st_mtime_ns, stat.st_size),
                )
                conn.executemany(
                    "INSERT INTO symbols(name, kind, path, start_line, end_line, signature, docstring) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (s.name, s.kind, s.path, s.start_line, s.end_line, s.signature, s.docstring)
                        for s in symbols
                    ],
                )
                conn.executemany(
                    "INSERT INTO refs(symbol, path, line, context) VALUES (?, ?, ?, ?)",
                    [(r.symbol, r.path, r.line, r.context) for r in refs],
                )
                indexed += 1

        return {"indexed": indexed, "skipped": skipped, "removed": removed}

    def get_symbol(self, name: str, *, limit: int = 20) -> list[SymbolRecord]:
        """Look up symbol definitions matching ``name`` (exact or suffix/substring)."""
        self.index_workspace()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name, kind, path, start_line, end_line, signature, docstring "
                "FROM symbols WHERE name = ? OR name LIKE ? ORDER BY path, start_line LIMIT ?",
                (name, f"%{name}%", limit),
            ).fetchall()
        return [
            SymbolRecord(
                name=r["name"],
                kind=r["kind"],
                path=r["path"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                signature=r["signature"],
                docstring=r["docstring"],
            )
            for r in rows
        ]

    def find_references(self, symbol: str, *, limit: int = 50) -> list[ReferenceRecord]:
        """Find call sites and identifier references for ``symbol``."""
        self.index_workspace()
        short_name = symbol.split(".")[-1]
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT symbol, path, line, context FROM refs "
                "WHERE symbol = ? ORDER BY path, line LIMIT ?",
                (short_name, limit),
            ).fetchall()
        return [
            ReferenceRecord(
                symbol=r["symbol"],
                path=r["path"],
                line=r["line"],
                context=r["context"],
            )
            for r in rows
        ]

    def repo_map(self, *, max_chars: int = 2400) -> str:
        """Return a compact, token-budgeted outline of files and key symbols."""
        self.index_workspace()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path, kind, name, start_line FROM symbols "
                "ORDER BY path, start_line"
            ).fetchall()
        if not rows:
            return "(no indexed symbols)"

        by_file: dict[str, list[str]] = {}
        for r in rows:
            by_file.setdefault(r["path"], []).append(f"{r['kind']} {r['name']}:{r['start_line']}")

        lines: list[str] = []
        used = 0
        for path, entries in by_file.items():
            line = f"{path}: " + ", ".join(entries[:12])
            if len(entries) > 12:
                line += f" (+{len(entries) - 12} more)"
            if used + len(line) + 1 > max_chars:
                lines.append("... [repo map truncated]")
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)
