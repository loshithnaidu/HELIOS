"""Parallel Reality Engine: isolated workspace experiments, measurable comparison, and gated adoption."""

from __future__ import annotations

import gc
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_cli.core.energy import AgentEnergyManager, EnergyBudget
from agent_cli.core.loop import AgentLoop
from agent_cli.core.router import ModelRouter
from agent_cli.storage.checkpoints import CheckpointManager
from agent_cli.tools.files import _DEFAULT_IGNORE_DIRS
from agent_cli.tools.shell import run_shell


@dataclass(frozen=True)
class RealityOption:
    """An alternative implementation approach to evaluate in isolation."""

    id: str
    label: str
    prompt: str


@dataclass(frozen=True)
class RealityOutcome:
    """Measurable outcome of a single isolated reality experiment."""

    id: str
    label: str
    status: str
    files_changed: list[str]
    lines_changed: int
    elapsed_ms: int
    tests_passed: bool | None
    tokens_used: int
    cost_usd: float
    summary: str
    staged_files: dict[str, bytes | None] = field(default_factory=dict)


@dataclass(frozen=True)
class RealityComparisonReport:
    """Comparison table and trade-off summary across evaluated realities."""

    outcomes: list[RealityOutcome]
    recommended_id: str | None
    summary: str

    def format_for_user(self) -> str:
        lines = ["Parallel Reality Comparison (original workspace untouched):"]
        for o in self.outcomes:
            test_str = "PASS" if o.tests_passed is True else ("FAIL" if o.tests_passed is False else "NOT_RUN")
            rec_tag = " [RECOMMENDED]" if o.id == self.recommended_id else ""
            lines.append(
                f"- {o.id} ({o.label}){rec_tag}: status={o.status} tests={test_str} "
                f"files={len(o.files_changed)} lines={o.lines_changed} "
                f"time={o.elapsed_ms}ms tokens={o.tokens_used}"
            )
        if self.recommended_id:
            lines.append("Approval required before adopting any experimental implementation.")
        return "\n".join(lines)


def _copy_workspace_isolated(src: Path, dst: Path) -> None:
    ignore = shutil.ignore_patterns(*_DEFAULT_IGNORE_DIRS, ".agent")
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def _count_changed_lines(orig: bytes | None, new: bytes | None) -> int:
    o_lines = (orig or b"").decode("utf-8", errors="replace").splitlines()
    n_lines = (new or b"").decode("utf-8", errors="replace").splitlines()
    return abs(len(n_lines) - len(o_lines)) + sum(1 for a, b in zip(o_lines, n_lines) if a != b)


class RealityEngine:
    """Runs bounded, isolated implementation experiments without mutating the user's workspace."""

    def __init__(
        self,
        *,
        router: ModelRouter,
        workspace_root: str | Path,
        max_turns_per_reality: int = 6,
    ) -> None:
        self.router = router
        self.workspace_root = Path(workspace_root).resolve()
        self.max_turns_per_reality = max_turns_per_reality

    async def evaluate(
        self,
        options: list[RealityOption],
        *,
        test_command: str | None = None,
        budget: EnergyBudget | None = None,
    ) -> RealityComparisonReport:
        """Execute each ``RealityOption`` in an isolated temp directory and compare measurable metrics."""
        outcomes: list[RealityOutcome] = []

        for opt in options:
            started = time.monotonic()
            with tempfile.TemporaryDirectory(
                prefix=f"helios_reality_{opt.id}_",
                ignore_cleanup_errors=True,
            ) as tmp_dir:
                tmp_root = Path(tmp_dir).resolve()
                _copy_workspace_isolated(self.workspace_root, tmp_root)

                energy = AgentEnergyManager(budget=budget or EnergyBudget(max_model_calls=8, max_cost_usd=0.0))
                loop = AgentLoop(
                    router=self.router,
                    workspace_root=tmp_root,
                    approval_policy="auto",
                    energy=energy,
                    max_turns=self.max_turns_per_reality,
                    expand_user_mentions=False,
                )
                res = await loop.run(opt.prompt, stream_tokens=False)

                tests_passed: bool | None = None
                if test_command:
                    sh_res = await run_shell(test_command, cwd=tmp_root, timeout_seconds=30.0)
                    tests_passed = sh_res.exit_code == 0 and not sh_res.timed_out

                staged: dict[str, bytes | None] = {}
                lines_changed = 0
                for rel in res.files_touched:
                    norm_rel = rel.replace("\\", "/").lstrip("./")
                    tmp_file = tmp_root / norm_rel
                    orig_file = self.workspace_root / norm_rel
                    orig_bytes = orig_file.read_bytes() if orig_file.is_file() else None
                    new_bytes = tmp_file.read_bytes() if tmp_file.is_file() else None
                    staged[norm_rel] = new_bytes
                    lines_changed += _count_changed_lines(orig_bytes, new_bytes)

                elapsed_ms = int((time.monotonic() - started) * 1000)
                outcomes.append(
                    RealityOutcome(
                        id=opt.id,
                        label=opt.label,
                        status=res.status,
                        files_changed=list(staged.keys()),
                        lines_changed=lines_changed,
                        elapsed_ms=elapsed_ms,
                        tests_passed=tests_passed,
                        tokens_used=energy.total_tokens,
                        cost_usd=energy.known_cost_usd,
                        summary=res.final_response[:240],
                        staged_files=staged,
                    )
                )
                del loop
                gc.collect()

        # Rank by: tests_passed (True > None > False), status == "done", fewest lines_changed, fewest tokens
        def _rank(o: RealityOutcome) -> tuple[int, int, int, int]:
            t_score = 0 if o.tests_passed is True else (1 if o.tests_passed is None else 2)
            s_score = 0 if o.status == "done" else 1
            return (t_score, s_score, o.lines_changed, o.tokens_used)

        ranked = sorted(outcomes, key=_rank)
        recommended = ranked[0].id if ranked else None
        report = RealityComparisonReport(
            outcomes=outcomes,
            recommended_id=recommended,
            summary=f"Evaluated {len(outcomes)} realities in isolated temp workspaces.",
        )
        return report

    def adopt(
        self,
        outcome: RealityOutcome,
        *,
        approved: bool,
        checkpoints: CheckpointManager | None = None,
    ) -> list[str]:
        """Apply ``outcome.staged_files`` to the real workspace ONLY with explicit user approval."""
        if not approved:
            raise PermissionError("Explicit user approval is required before adopting an experimental reality.")

        cp_mgr = checkpoints or CheckpointManager(self.workspace_root)
        targets = list(outcome.staged_files.keys())
        if targets:
            cp_mgr.create_checkpoint(f"adopt-{outcome.id}", targets, task_id=f"reality:{outcome.id}")

        applied: list[str] = []
        for rel, content in outcome.staged_files.items():
            dest = (self.workspace_root / rel).resolve()
            dest.relative_to(self.workspace_root)
            if content is None:
                if dest.exists():
                    dest.unlink()
                    applied.append(rel)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
                applied.append(rel)
        return applied
