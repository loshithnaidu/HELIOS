"""Living Code Intelligence Map: static Python AST import graph, impact analysis, and ASCII tree."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModuleNode:
    rel_path: str
    imports: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)


class CodeIntelligenceMap:
    """Lightweight CPU-only static AST dependency map for /map, /impact, and /inspect."""

    _SKIP = frozenset({".venv", "__pycache__", ".pytest_cache", ".git", "node_modules"})

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.nodes: dict[str, ModuleNode] = {}

    def build(self) -> dict[str, ModuleNode]:
        self.nodes.clear()
        for p in sorted(self.workspace_root.rglob("*.py")):
            if any(part in self._SKIP for part in p.parts):
                continue
            rel = str(p.relative_to(self.workspace_root)).replace("\\", "/")
            try:
                tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=rel)
            except SyntaxError:
                continue
            node = ModuleNode(rel_path=rel)
            for item in ast.walk(tree):
                if isinstance(item, ast.Import):
                    for alias in item.names:
                        node.imports.append(alias.name)
                elif isinstance(item, ast.ImportFrom) and item.module:
                    node.imports.append(item.module)
                elif isinstance(item, ast.ClassDef):
                    node.classes.append(item.name)
                elif isinstance(item, ast.FunctionDef):
                    node.functions.append(item.name)
            node.imports = sorted(set(node.imports))
            self.nodes[rel] = node
        return self.nodes

    def impact_analysis(self, target_file: str) -> list[str]:
        if not self.nodes:
            self.build()
        stem = Path(target_file).stem
        impacted: list[str] = []
        norm = target_file.replace("\\", "/")
        for rel, node in self.nodes.items():
            if rel == norm:
                continue
            if any(stem in imp for imp in node.imports):
                impacted.append(rel)
        return sorted(impacted)

    def inspect_module(self, module_query: str) -> str:
        if not self.nodes:
            self.build()
        needle = module_query.lower()
        matches = [n for rel, n in self.nodes.items() if needle in rel.lower()]
        if not matches:
            return f"No module matched '{module_query}'."
        m = matches[0]
        return (
            f"Module: {m.rel_path}\n"
            f"  Classes ({len(m.classes)}): {', '.join(m.classes[:12]) or '(none)'}\n"
            f"  Functions ({len(m.functions)}): {', '.join(m.functions[:12]) or '(none)'}\n"
            f"  Imports ({len(m.imports)}): {', '.join(m.imports[:12]) or '(none)'}"
        )

    def render_ascii_tree(self, *, max_entries: int = 24) -> str:
        if not self.nodes:
            self.build()
        lines = [f"HELIOS REPOSITORY ({len(self.nodes)} Python modules)"]
        grouped: dict[str, list[str]] = {}
        for rel in sorted(self.nodes):
            parts = rel.split("/")
            bucket = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
            grouped.setdefault(bucket, []).append(parts[-1])
        shown = 0
        for bucket, files in sorted(grouped.items()):
            lines.append(f"  ├── {bucket}/ ({len(files)} file(s))")
            for f in files[:3]:
                if shown >= max_entries:
                    break
                lines.append(f"  │   └── {f}")
                shown += 1
        return "\n".join(lines)
