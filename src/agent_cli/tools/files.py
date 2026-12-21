"""Line-ranged file reading, text search, and atomic edit-with-verification."""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    import tree_sitter
    import tree_sitter_python as tspython

    _PY_LANGUAGE = tree_sitter.Language(tspython.language())
    _HAS_TREE_SITTER_PY = True
except Exception:  # pragma: no cover - fallback to stdlib ast if tree-sitter unavailable
    _PY_LANGUAGE = None
    _HAS_TREE_SITTER_PY = False


_DEFAULT_IGNORE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)


@dataclass(frozen=True)
class Diagnostic:
    """A single syntax or lint diagnostic."""

    source: str
    line: int
    column: int
    message: str
    line_text: str = ""

    @property
    def signature(self) -> tuple[str, str, str]:
        """Location-independent signature for diffing pre-existing vs new errors."""
        return (self.source, self.message, self.line_text.strip())

    def format(self) -> str:
        return f"[{self.source}] line {self.line}, col {self.column}: {self.message}"


@dataclass(frozen=True)
class ReadResult:
    """Result of reading a file range."""

    path: str
    start_line: int
    end_line: int
    total_lines: int
    truncated: bool
    content: str

    def format_for_llm(self) -> str:
        header = f"FILE: {self.path} (lines {self.start_line}-{self.end_line} of {self.total_lines})"
        if self.truncated:
            header += " [truncated; pass start_line/end_line to read more]"
        return f"{header}\n{self.content}"


@dataclass(frozen=True)
class EditResult:
    """Result of an atomic edit + verification pass."""

    path: str
    created: bool
    replacements: int
    diff: str
    new_errors: list[Diagnostic]
    preexisting_error_count: int
    patch_strategy: str = "exact"

    @property
    def ok(self) -> bool:
        return len(self.new_errors) == 0

    def format_for_llm(self) -> str:
        action = (
            "Created"
            if self.created
            else f"Edited ({self.replacements} replacement(s), strategy={self.patch_strategy})"
        )
        parts = [f"{action}: {self.path}"]
        if self.diff:
            parts.append(f"--- diff ---\n{self.diff}")
        if self.new_errors:
            parts.append("--- NEWLY INTRODUCED ERRORS ---")
            parts.extend(err.format() for err in self.new_errors)
        else:
            parts.append("Verification: OK (0 newly introduced errors)")
        if self.preexisting_error_count > 0:
            parts.append(
                f"Note: {self.preexisting_error_count} pre-existing diagnostic(s) in untouched code were suppressed."
            )
        return "\n".join(parts)


@dataclass(frozen=True)
class SearchMatch:
    """Single text search match."""

    path: str
    line: int
    text: str


def resolve_workspace_path(path: str | Path, workspace_root: str | Path | None = None) -> Path:
    """Resolve ``path`` relative to ``workspace_root`` (or cwd) and guard against traversal."""
    root = Path(workspace_root).resolve() if workspace_root else Path.cwd().resolve()
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path '{resolved}' escapes workspace root '{root}'.") from exc
    return resolved


def read_file(
    path: str | Path,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    max_lines: int = 300,
    workspace_root: str | Path | None = None,
) -> ReadResult:
    """Read a line-numbered slice of a text file."""
    if start_line < 1:
        raise ValueError("start_line must be >= 1")
    target = resolve_workspace_path(path, workspace_root)
    if target.is_dir():
        entries = sorted(
            f"{p.name}/" if p.is_dir() else p.name
            for p in target.iterdir()
            if p.name not in _DEFAULT_IGNORE_DIRS
        )
        listing = "\n".join(entries[:max_lines]) or "(empty directory)"
        return ReadResult(
            path=str(target),
            start_line=1,
            end_line=len(entries[:max_lines]),
            total_lines=len(entries),
            truncated=len(entries) > max_lines,
            content=f"(directory listing)\n{listing}",
        )
    if not target.is_file():
        raise FileNotFoundError(f"File not found: {target}")

    raw = target.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    total = len(lines)
    if total == 0:
        return ReadResult(
            path=str(target),
            start_line=1,
            end_line=0,
            total_lines=0,
            truncated=False,
            content="(empty file)",
        )

    start_idx = min(start_line - 1, total - 1)
    if end_line is None:
        end_idx = min(start_idx + max_lines, total)
        truncated = end_idx < total
    else:
        if end_line < start_line:
            raise ValueError("end_line must be >= start_line")
        end_idx = min(end_line, total)
        if end_idx - start_idx > max_lines:
            end_idx = start_idx + max_lines
            truncated = True
        else:
            truncated = False

    numbered = [f"{idx + 1}: {lines[idx]}" for idx in range(start_idx, end_idx)]
    return ReadResult(
        path=str(target),
        start_line=start_idx + 1,
        end_line=end_idx,
        total_lines=total,
        truncated=truncated,
        content="\n".join(numbered),
    )


def _collect_tree_sitter_python_errors(content: str, lines: list[str]) -> list[Diagnostic]:
    if not _HAS_TREE_SITTER_PY or _PY_LANGUAGE is None:
        return []
    parser = tree_sitter.Parser(_PY_LANGUAGE)
    tree = parser.parse(content.encode("utf-8"))
    diagnostics: list[Diagnostic] = []

    stack: list[tree_sitter.Node] = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.is_error or node.is_missing:
            row, col = node.start_point
            line_no = row + 1
            line_text = lines[row] if 0 <= row < len(lines) else ""
            msg = "Missing syntax element" if node.is_missing else f"Syntax error near '{node.type}'"
            diagnostics.append(
                Diagnostic(
                    source="tree-sitter",
                    line=line_no,
                    column=col + 1,
                    message=msg,
                    line_text=line_text,
                )
            )
        else:
            stack.extend(reversed(node.children))
    return diagnostics


def collect_diagnostics(path: Path, content: str) -> list[Diagnostic]:
    """Run lightweight, fast syntax/structure checks on ``content`` for ``path``."""
    suffix = path.suffix.lower()
    lines = content.splitlines()
    diagnostics: list[Diagnostic] = []

    if suffix == ".py":
        try:
            ast.parse(content, filename=str(path))
        except SyntaxError as exc:
            line_no = exc.lineno or 1
            col_no = exc.offset or 1
            line_text = lines[line_no - 1] if 0 <= line_no - 1 < len(lines) else ""
            diagnostics.append(
                Diagnostic(
                    source="python-ast",
                    line=line_no,
                    column=col_no,
                    message=exc.msg,
                    line_text=line_text,
                )
            )
        ts_errors = _collect_tree_sitter_python_errors(content, lines)
        # Only add tree-sitter errors if ast.parse didn't already report the exact same line,
        # or if tree-sitter found additional syntax errors.
        ast_lines = {d.line for d in diagnostics}
        for err in ts_errors:
            if err.line not in ast_lines:
                diagnostics.append(err)

    elif suffix == ".json":
        try:
            json.loads(content)
        except json.JSONDecodeError as exc:
            line_text = lines[exc.lineno - 1] if 0 <= exc.lineno - 1 < len(lines) else ""
            diagnostics.append(
                Diagnostic(
                    source="json",
                    line=exc.lineno,
                    column=exc.colno,
                    message=exc.msg,
                    line_text=line_text,
                )
            )

    elif suffix == ".toml":
        try:
            tomllib.loads(content)
        except tomllib.TOMLDecodeError as exc:
            diagnostics.append(
                Diagnostic(
                    source="toml",
                    line=1,
                    column=1,
                    message=str(exc),
                )
            )

    return diagnostics


def _run_optional_ruff(path: Path) -> list[Diagnostic]:
    """Run ruff if installed on PATH for Python files; silently skip otherwise."""
    if path.suffix.lower() != ".py":
        return []
    ruff = shutil.which("ruff")
    if not ruff:
        return []
    try:
        proc = subprocess.run(
            [ruff, "check", "--output-format=json", "--quiet", str(path)],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return []
    if not proc.stdout.strip():
        return []
    try:
        items = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    results: list[Diagnostic] = []
    for item in items:
        loc = item.get("location", {})
        row = int(loc.get("row", 1))
        col = int(loc.get("column", 1))
        code = item.get("code", "RUFF")
        msg = item.get("message", "")
        line_text = lines[row - 1] if 0 <= row - 1 < len(lines) else ""
        results.append(
            Diagnostic(
                source=f"ruff:{code}",
                line=row,
                column=col,
                message=msg,
                line_text=line_text,
            )
        )
    return results


def diff_diagnostics(
    before: Iterable[Diagnostic],
    after: Iterable[Diagnostic],
) -> tuple[list[Diagnostic], int]:
    """Return ``(newly_introduced, preexisting_count)`` using multiset signature diffing."""
    before_counts: dict[tuple[str, str, str], int] = {}
    for item in before:
        sig = item.signature
        before_counts[sig] = before_counts.get(sig, 0) + 1

    newly_introduced: list[Diagnostic] = []
    suppressed = 0
    for item in after:
        sig = item.signature
        if before_counts.get(sig, 0) > 0:
            before_counts[sig] -= 1
            suppressed += 1
        else:
            newly_introduced.append(item)
    return newly_introduced, suppressed


def _whitespace_normalized_replace(
    content: str,
    old_text: str,
    new_text: str,
) -> tuple[str, int] | None:
    """Fallback 1: match lines ignoring leading/trailing whitespace differences."""
    src_lines = content.splitlines(keepends=True)
    old_lines = [ln.strip() for ln in old_text.splitlines()]
    while old_lines and not old_lines[0]:
        old_lines.pop(0)
    while old_lines and not old_lines[-1]:
        old_lines.pop()
    if not old_lines:
        return None

    n = len(old_lines)
    matches: list[int] = []
    for i in range(len(src_lines) - n + 1):
        window = [src_lines[i + j].strip() for j in range(n)]
        if window == old_lines:
            matches.append(i)

    if len(matches) != 1:
        return None

    start = matches[0]
    replacement_block = new_text if new_text.endswith("\n") else new_text + "\n"
    updated = "".join(src_lines[:start]) + replacement_block + "".join(src_lines[start + n :])
    return updated, 1


def _ast_symbol_replace(
    content: str,
    symbol_name: str,
    new_text: str,
) -> tuple[str, int] | None:
    """Fallback 2: replace a Python function/class definition by symbol name via AST."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return None

    short = symbol_name.split(".")[-1]
    target_node: ast.AST | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == short and getattr(node, "end_lineno", None) is not None:
                target_node = node
                break
    if target_node is None:
        return None

    lines = content.splitlines(keepends=True)
    start_idx = target_node.lineno - 1
    end_idx = int(target_node.end_lineno)  # type: ignore[arg-type]
    replacement_block = new_text if new_text.endswith("\n") else new_text + "\n"
    updated = "".join(lines[:start_idx]) + replacement_block + "".join(lines[end_idx:])
    return updated, 1


def edit_file(
    path: str | Path,
    old_text: str,
    new_text: str,
    *,
    symbol_name: str | None = None,
    create_if_missing: bool = False,
    allow_multiple: bool = False,
    run_linter: bool = True,
    workspace_root: str | Path | None = None,
) -> EditResult:
    """Atomically patch ``path`` (exact -> whitespace-normalized -> AST symbol) and verify."""
    target = resolve_workspace_path(path, workspace_root)
    created = False
    patch_strategy = "exact"

    if not target.exists():
        if not create_if_missing:
            raise FileNotFoundError(f"File not found: {target}")
        if old_text:
            raise ValueError("old_text must be empty when creating a new file")
        target.parent.mkdir(parents=True, exist_ok=True)
        before_content = ""
        after_content = new_text
        replacements = 1
        created = True
        patch_strategy = "create"
    else:
        before_content = target.read_text(encoding="utf-8", errors="replace")
        if symbol_name and not old_text:
            ast_res = _ast_symbol_replace(before_content, symbol_name, new_text)
            if ast_res is None:
                raise ValueError(f"Symbol '{symbol_name}' not found in {target}")
            after_content, replacements = ast_res
            patch_strategy = "ast_symbol"
        else:
            if not old_text:
                raise ValueError("old_text cannot be empty when editing an existing file")
            count = before_content.count(old_text)
            if count > 1 and not allow_multiple:
                raise ValueError(
                    f"old_text matched {count} times in {target}; "
                    "provide more surrounding context or set allow_multiple=True."
                )
            if count >= 1:
                after_content = (
                    before_content.replace(old_text, new_text)
                    if allow_multiple
                    else before_content.replace(old_text, new_text, 1)
                )
                replacements = count if allow_multiple else 1
                patch_strategy = "exact"
            else:
                ws_res = _whitespace_normalized_replace(before_content, old_text, new_text)
                if ws_res is not None:
                    after_content, replacements = ws_res
                    patch_strategy = "whitespace_normalized"
                elif symbol_name:
                    ast_res = _ast_symbol_replace(before_content, symbol_name, new_text)
                    if ast_res is not None:
                        after_content, replacements = ast_res
                        patch_strategy = "ast_symbol"
                    else:
                        raise ValueError(f"old_text and symbol '{symbol_name}' not found in {target}")
                else:
                    raise ValueError(f"old_text not found in {target}")

    before_diags = collect_diagnostics(target, before_content) if not created else []
    if run_linter and not created:
        before_diags.extend(_run_optional_ruff(target))

    # Atomic write via temporary sibling file
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(after_content, encoding="utf-8")
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    after_diags = collect_diagnostics(target, after_content)
    if run_linter:
        after_diags.extend(_run_optional_ruff(target))

    new_errors, preexisting_count = diff_diagnostics(before_diags, after_diags)

    diff_lines = list(
        difflib.unified_diff(
            before_content.splitlines(),
            after_content.splitlines(),
            fromfile=f"a/{target.name}",
            tofile=f"b/{target.name}",
            lineterm="",
            n=2,
        )
    )
    diff_preview = "\n".join(diff_lines[:80])
    if len(diff_lines) > 80:
        diff_preview += f"\n... [diff truncated: {len(diff_lines) - 80} more lines]"

    return EditResult(
        path=str(target),
        created=created,
        replacements=replacements,
        diff=diff_preview,
        new_errors=new_errors,
        preexisting_error_count=preexisting_count,
        patch_strategy=patch_strategy,
    )


def search_text(
    pattern: str,
    *,
    root: str | Path = ".",
    file_glob: str | None = None,
    case_sensitive: bool = False,
    regex: bool = False,
    max_matches: int = 50,
    workspace_root: str | Path | None = None,
) -> list[SearchMatch]:
    """Search text across workspace files while skipping build/VCS/venv directories."""
    search_root = resolve_workspace_path(root, workspace_root)
    if not search_root.exists():
        raise FileNotFoundError(f"Search root does not exist: {search_root}")

    flags = 0 if case_sensitive else re.IGNORECASE
    compiled = re.compile(pattern if regex else re.escape(pattern), flags)
    matches: list[SearchMatch] = []

    files_iter: Iterable[Path]
    if search_root.is_file():
        files_iter = [search_root]
    else:
        def _walk() -> Iterable[Path]:
            for dirpath, dirnames, filenames in os.walk(search_root):
                dirnames[:] = sorted(d for d in dirnames if d not in _DEFAULT_IGNORE_DIRS)
                for fname in sorted(filenames):
                    p = Path(dirpath) / fname
                    if file_glob and not p.match(file_glob):
                        continue
                    yield p

        files_iter = _walk()

    for file_path in files_iter:
        try:
            text = file_path.read_text(encoding="utf-8", errors="strict")
        except (UnicodeDecodeError, OSError):
            continue
        for idx, line in enumerate(text.splitlines(), start=1):
            if compiled.search(line):
                matches.append(
                    SearchMatch(
                        path=str(file_path),
                        line=idx,
                        text=line[:300],
                    )
                )
                if len(matches) >= max_matches:
                    return matches
    return matches
