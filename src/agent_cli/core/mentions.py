"""Expand @file, @dir/, and @symbol:Name mentions in user prompts (Cline/KiloCode style)."""

from __future__ import annotations

import re
from pathlib import Path

from agent_cli.tools.files import read_file, resolve_workspace_path
from agent_cli.tools.symbols import SymbolIndex

_MENTION_RE = re.compile(r"(?<!\S)@([A-Za-z0-9_./\\:-]+)")


def expand_mentions(
    prompt: str,
    workspace_root: str | Path,
    *,
    max_file_lines: int = 120,
    max_total_chars: int = 12_000,
) -> str:
    """Resolve ``@path``, ``@dir/``, and ``@symbol:Name`` mentions into inline context blocks."""
    root = Path(workspace_root).resolve()
    matches = _MENTION_RE.findall(prompt)
    if not matches:
        return prompt

    context_blocks: list[str] = []
    seen: set[str] = set()
    used_chars = 0

    for token in matches:
        if token in seen or used_chars >= max_total_chars:
            continue
        seen.add(token)

        if token.startswith("symbol:"):
            sym_name = token[len("symbol:") :]
            if sym_name:
                syms = SymbolIndex(root).get_symbol(sym_name, limit=5)
                if syms:
                    block = f"<mention symbol=\"{sym_name}\">\n" + "\n".join(
                        s.format_for_llm() for s in syms
                    ) + "\n</mention>"
                    context_blocks.append(block)
                    used_chars += len(block)
            continue

        try:
            target = resolve_workspace_path(token, root)
        except ValueError:
            continue

        if target.is_file():
            res = read_file(target, start_line=1, end_line=max_file_lines, workspace_root=root)
            block = f"<mention file=\"{token}\">\n{res.format_for_llm()}\n</mention>"
            context_blocks.append(block)
            used_chars += len(block)
        elif target.is_dir():
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())[:50]
            block = f"<mention dir=\"{token}\">\n" + "\n".join(entries) + "\n</mention>"
            context_blocks.append(block)
            used_chars += len(block)

    if not context_blocks:
        return prompt
    return f"{prompt}\n\n" + "\n\n".join(context_blocks)
