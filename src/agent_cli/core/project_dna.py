"""Project DNA: incremental deterministic AST architecture, entry points, dependencies, and tests."""

from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agent_cli.storage.brain import ProjectBrain
from agent_cli.tools.files import _DEFAULT_IGNORE_DIRS
from agent_cli.tools.symbols import SymbolIndex


@dataclass
class ModuleDNA:
    """Observed deterministic metadata for a single source module."""

    rel_path: str
    mtime_ns: int
    size: int
    responsibility: str = ""
    imports: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    is_entrypoint: bool = False
    is_test: bool = False


class ProjectDNA:
    """Incremental deterministic codebase understanding built on SymbolIndex & ProjectBrain."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        symbol_index: SymbolIndex | None = None,
        brain: ProjectBrain | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.symbol_index = symbol_index or SymbolIndex(self.workspace_root)
        self.brain = brain or ProjectBrain(self.workspace_root)
        self.cache_path = self.workspace_root / ".agent" / "dna_cache.json"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_cache(self) -> dict[str, ModuleDNA]:
        if not self.cache_path.is_file():
            return {}
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            mods = raw.get("modules") if isinstance(raw, dict) else {}
            return {k: ModuleDNA(**v) for k, v in mods.items() if isinstance(v, dict)}
        except Exception:
            return {}

    def _save_cache(self, modules: dict[str, ModuleDNA]) -> None:
        payload = {
            "version": self.SCHEMA_VERSION,
            "modules": {k: asdict(v) for k, v in modules.items()},
        }
        self.cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _analyze_python_file(self, rel_path: str, path: Path, mtime_ns: int, size: int) -> ModuleDNA:
        text = path.read_text(encoding="utf-8", errors="replace")
        is_test = rel_path.startswith("tests/") or Path(rel_path).name.startswith("test_")
        is_entry = Path(rel_path).name in ("main.py", "cli.py", "__main__.py")
        responsibility = ""
        imports: list[str] = []
        symbols: list[str] = []

        try:
            tree = ast.parse(text, filename=rel_path)
            doc = ast.get_docstring(tree)
            if doc:
                responsibility = doc.splitlines()[0].strip()[:140]
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module.split(".")[0])
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    symbols.append(node.name)
                elif isinstance(node, ast.If):
                    # Detect `if __name__ == "__main__":`
                    src_seg = ast.get_source_segment(text, node.test) or ""
                    if "__main__" in src_seg:
                        is_entry = True
        except SyntaxError:
            responsibility = "(syntax error during AST scan)"

        return ModuleDNA(
            rel_path=rel_path,
            mtime_ns=mtime_ns,
            size=size,
            responsibility=responsibility,
            imports=sorted(set(imports)),
            symbols=symbols[:20],
            is_entrypoint=is_entry,
            is_test=is_test,
        )

    def refresh(self) -> dict[str, int]:
        """Incrementally update observed ModuleDNA for changed Python files."""
        cached = self._load_cache()
        current_paths: dict[str, Path] = {}
        for dirpath, dirnames, filenames in os.walk(self.workspace_root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _DEFAULT_IGNORE_DIRS and d != ".agent"
            )
            for fname in sorted(filenames):
                p = Path(dirpath) / fname
                if p.suffix.lower() == ".py":
                    rel = p.relative_to(self.workspace_root).as_posix()
                    current_paths[rel] = p

        updated = 0
        skipped = 0
        removed = 0

        for stale in set(cached) - set(current_paths):
            del cached[stale]
            removed += 1

        for rel, p in current_paths.items():
            st = p.stat()
            prev = cached.get(rel)
            if prev is not None and prev.mtime_ns == st.st_mtime_ns and prev.size == st.st_size:
                skipped += 1
                continue
            cached[rel] = self._analyze_python_file(rel, p, st.st_mtime_ns, st.st_size)
            updated += 1

        self._save_cache(cached)
        return {"updated": updated, "skipped": skipped, "removed": removed}

    def get_observed_modules(self) -> list[ModuleDNA]:
        self.refresh()
        return sorted(self._load_cache().values(), key=lambda m: m.rel_path)

    def relevant_context_for(self, query: str, *, max_chars: int = 1600) -> str:
        """Return targeted observed architecture, entry points, and test paths for ``query``."""
        modules = self.get_observed_modules()
        if not modules:
            return ""

        tokens = {t for t in re.findall(r"[A-Za-z0-9_]+", query.lower()) if len(t) >= 3}
        entrypoints = [m.rel_path for m in modules if m.is_entrypoint]
        tests = [m.rel_path for m in modules if m.is_test]

        scored: list[tuple[int, ModuleDNA]] = []
        for m in modules:
            haystack = f"{m.rel_path} {m.responsibility} {' '.join(m.symbols)}".lower()
            score = sum(1 for tok in tokens if tok in haystack)
            if score > 0:
                scored.append((score, m))
        scored.sort(key=lambda item: (-item[0], item[1].rel_path))

        lines = ["<project_dna observed='true'>"]
        if entrypoints:
            lines.append(f"Entrypoints: {', '.join(entrypoints[:6])}")
        if tests:
            lines.append(f"Test files ({len(tests)}): {', '.join(tests[:6])}")
        if scored:
            lines.append("Relevant modules:")
            for _, m in scored[:8]:
                sym_str = f" symbols=[{', '.join(m.symbols[:6])}]" if m.symbols else ""
                resp_str = f" — {m.responsibility}" if m.responsibility else ""
                lines.append(f"- {m.rel_path}{resp_str}{sym_str}")

        # Include inferred architectural decisions from ProjectBrain clearly marked as inferred/recorded
        brain_ctx = self.brain.render_context(limit=5)
        if brain_ctx:
            lines.append(brain_ctx)

        lines.append("</project_dna>")
        text = "\n".join(lines)
        return text[:max_chars] if len(text) > max_chars else text
