"""Multi-agent orchestration: 9 specialized agents, DAG scheduling, write locks, and cancellation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from agent_cli.core.guardrails import BudgetGuard
from agent_cli.core.loop import AgentLoop, AgentRunResult, ApprovalPolicy
from agent_cli.core.memory import WorkingMemory
from agent_cli.core.router import ModelRouter, TaskRole


class AgentRoleName(str, Enum):
    ARCHITECT = "architect"
    PLANNER = "planner"
    EXPLORER = "explorer"
    CODER = "coder"
    REVIEWER = "reviewer"
    TESTER = "tester"
    DEBUGGER = "debugger"
    DOCUMENTER = "documenter"
    COORDINATOR = "coordinator"


@dataclass(frozen=True)
class AgentProfile:
    """Definition of a specialized agent role."""

    role: AgentRoleName
    task_role: TaskRole
    can_write: bool
    system_prompt: str


BUILTIN_AGENT_PROFILES: dict[AgentRoleName, AgentProfile] = {
    AgentRoleName.ARCHITECT: AgentProfile(
        role=AgentRoleName.ARCHITECT,
        task_role=TaskRole.ARCHITECTURE,
        can_write=False,
        system_prompt="You are the Architect agent. Design module boundaries, interfaces, and data flows.",
    ),
    AgentRoleName.PLANNER: AgentProfile(
        role=AgentRoleName.PLANNER,
        task_role=TaskRole.PLANNING,
        can_write=False,
        system_prompt="You are the Planner agent. Produce concise, verifiable implementation steps.",
    ),
    AgentRoleName.EXPLORER: AgentProfile(
        role=AgentRoleName.EXPLORER,
        task_role=TaskRole.EXPLORATION,
        can_write=False,
        system_prompt="You are the Explorer agent. Search files/symbols and return concise findings.",
    ),
    AgentRoleName.CODER: AgentProfile(
        role=AgentRoleName.CODER,
        task_role=TaskRole.CODING,
        can_write=True,
        system_prompt="You are the Coder agent. Implement clean, modular, type-annotated changes.",
    ),
    AgentRoleName.REVIEWER: AgentProfile(
        role=AgentRoleName.REVIEWER,
        task_role=TaskRole.REVIEW,
        can_write=False,
        system_prompt="You are the Reviewer agent. Audit diffs for bugs, edge cases, and regressions.",
    ),
    AgentRoleName.TESTER: AgentProfile(
        role=AgentRoleName.TESTER,
        task_role=TaskRole.TESTING,
        can_write=True,
        system_prompt="You are the Tester agent. Write and run focused unit/integration tests.",
    ),
    AgentRoleName.DEBUGGER: AgentProfile(
        role=AgentRoleName.DEBUGGER,
        task_role=TaskRole.DEBUGGING,
        can_write=True,
        system_prompt="You are the Debugger agent. Isolate root causes from failing tests/logs and fix them.",
    ),
    AgentRoleName.DOCUMENTER: AgentProfile(
        role=AgentRoleName.DOCUMENTER,
        task_role=TaskRole.DOCUMENTATION,
        can_write=True,
        system_prompt="You are the Documenter agent. Write clear docstrings, READMEs, and usage guides.",
    ),
    AgentRoleName.COORDINATOR: AgentProfile(
        role=AgentRoleName.COORDINATOR,
        task_role=TaskRole.PLANNING,
        can_write=False,
        system_prompt="You are the Coordinator agent. Synthesize sub-agent results into a final report.",
    ),
}


@dataclass
class AgentTask:
    """A single node in a dependency-aware multi-agent task graph."""

    id: str
    role: AgentRoleName
    prompt: str
    depends_on: list[str] = field(default_factory=list)
    owned_paths: list[str] = field(default_factory=list)
    max_turns: int = 8
    max_retries: int = 1


@dataclass(frozen=True)
class AgentTaskOutcome:
    """Result of executing a single ``AgentTask``."""

    task_id: str
    role: AgentRoleName
    status: Literal["done", "failed", "cancelled", "skipped"]
    output: str
    files_touched: list[str] = field(default_factory=list)
    attempts: int = 1


@dataclass(frozen=True)
class OrchestrationResult:
    """Consolidated result of running an ``AgentOrchestrator`` task graph."""

    status: Literal["done", "partial", "cancelled", "failed"]
    outcomes: dict[str, AgentTaskOutcome]
    consolidated_summary: str
    total_tokens: int
    total_cost_usd: float


class WriteLockManager:
    """Prevents conflicting simultaneous edits across concurrent write-capable agents."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._held: dict[str, str] = {}  # normalized_path -> task_id

    async def acquire(self, task_id: str, paths: list[str]) -> bool:
        targets = [p.strip() for p in paths if p.strip()] or ["__workspace__"]
        async with self._lock:
            for p in targets:
                owner = self._held.get(p)
                if owner is not None and owner != task_id:
                    return False
            for p in targets:
                self._held[p] = task_id
            return True

    async def release(self, task_id: str) -> None:
        async with self._lock:
            to_remove = [p for p, owner in self._held.items() if owner == task_id]
            for p in to_remove:
                del self._held[p]


ProgressCallback = Callable[[str, AgentRoleName, str], Awaitable[None] | None]


class AgentOrchestrator:
    """Coordinates specialized agents with DAG dependencies, write locks, and cancellation."""

    def __init__(
        self,
        *,
        router: ModelRouter,
        workspace_root: str | Path,
        approval_policy: ApprovalPolicy = "auto",
        shared_budget: BudgetGuard | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.router = router
        self.workspace_root = Path(workspace_root).resolve()
        self.approval_policy = approval_policy
        self.shared_budget = shared_budget or BudgetGuard()
        self.on_progress = on_progress
        self.write_locks = WriteLockManager()
        self.shared_facts: list[str] = []

    async def _notify(self, task_id: str, role: AgentRoleName, status: str) -> None:
        if self.on_progress is None:
            return
        res = self.on_progress(task_id, role, status)
        if res is not None:
            await res

    async def _run_single_task(
        self,
        task: AgentTask,
        outcomes: dict[str, AgentTaskOutcome],
        cancel_event: asyncio.Event,
    ) -> AgentTaskOutcome:
        if cancel_event.is_set():
            return AgentTaskOutcome(task.id, task.role, "cancelled", "Cancelled before start.")

        for dep_id in task.depends_on:
            dep = outcomes.get(dep_id)
            if dep is None or dep.status != "done":
                return AgentTaskOutcome(
                    task.id,
                    task.role,
                    "skipped",
                    f"Skipped because dependency '{dep_id}' did not succeed.",
                )

        profile = BUILTIN_AGENT_PROFILES[task.role]
        acquired = False
        if profile.can_write:
            # Wait briefly for write lock ownership if another writer holds the same path
            for _ in range(40):
                if cancel_event.is_set():
                    return AgentTaskOutcome(task.id, task.role, "cancelled", "Cancelled waiting for write lock.")
                if await self.write_locks.acquire(task.id, task.owned_paths):
                    acquired = True
                    break
                await asyncio.sleep(0.05)
            if not acquired:
                return AgentTaskOutcome(
                    task.id,
                    task.role,
                    "failed",
                    f"Write lock conflict on {task.owned_paths or ['__workspace__']}.",
                )

        try:
            dep_context = "\n".join(
                f"[{d}]: {outcomes[d].output[:400]}" for d in task.depends_on if d in outcomes
            )
            full_prompt = f"{task.prompt}\n\nShared context:\n{dep_context}" if dep_context else task.prompt
            attempts = 0
            last_err = ""

            for attempt in range(task.max_retries + 1):
                attempts = attempt + 1
                if cancel_event.is_set():
                    return AgentTaskOutcome(task.id, task.role, "cancelled", "Cancelled during execution.", attempts=attempts)

                await self._notify(task.id, task.role, f"running (attempt {attempts})")
                memory = WorkingMemory(goal=task.prompt)
                for fact in self.shared_facts[-10:]:
                    memory.state.add_fact(fact)

                loop = AgentLoop(
                    router=self.router,
                    workspace_root=self.workspace_root,
                    memory=memory,
                    budget=self.shared_budget,
                    approval_policy=self.approval_policy if profile.can_write else "read_only",
                    mode="act" if profile.can_write else "plan",
                    max_turns=task.max_turns,
                    system_prompt=profile.system_prompt,
                    expand_user_mentions=False,
                )
                res: AgentRunResult = await loop.run(full_prompt, stream_tokens=False)
                if res.status == "done":
                    self.shared_facts.append(f"{task.role.value}({task.id}): {res.final_response[:160]}")
                    await self._notify(task.id, task.role, "done")
                    return AgentTaskOutcome(
                        task_id=task.id,
                        role=task.role,
                        status="done",
                        output=res.final_response,
                        files_touched=res.files_touched,
                        attempts=attempts,
                    )
                last_err = f"{res.status}: {res.final_response}"

            await self._notify(task.id, task.role, "failed")
            return AgentTaskOutcome(task.id, task.role, "failed", last_err, attempts=attempts)
        finally:
            if acquired:
                await self.write_locks.release(task.id)

    async def run_dag(
        self,
        tasks: list[AgentTask],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> OrchestrationResult:
        """Execute ``tasks`` respecting dependencies, running ready tasks in parallel."""
        cancel = cancel_event or asyncio.Event()
        pending: dict[str, AgentTask] = {t.id: t for t in tasks}
        outcomes: dict[str, AgentTaskOutcome] = {}

        while pending:
            if cancel.is_set():
                for tid, t in list(pending.items()):
                    outcomes[tid] = AgentTaskOutcome(tid, t.role, "cancelled", "Cancelled.")
                pending.clear()
                break

            ready = [
                t for t in pending.values() if all(dep in outcomes for dep in t.depends_on)
            ]
            if not ready:
                # Cycle or unresolved dependency
                for tid, t in list(pending.items()):
                    outcomes[tid] = AgentTaskOutcome(tid, t.role, "failed", "Unresolved/cyclic dependencies.")
                pending.clear()
                break

            batch_results = await asyncio.gather(
                *[self._run_single_task(t, outcomes, cancel) for t in ready]
            )
            for out in batch_results:
                outcomes[out.task_id] = out
                pending.pop(out.task_id, None)

        all_done = all(o.status == "done" for o in outcomes.values())
        any_cancelled = any(o.status == "cancelled" for o in outcomes.values())
        any_done = any(o.status == "done" for o in outcomes.values())

        status: Literal["done", "partial", "cancelled", "failed"] = (
            "cancelled"
            if any_cancelled
            else ("done" if all_done else ("partial" if any_done else "failed"))
        )

        summary_lines = [
            f"- {tid} ({o.role.value}): [{o.status}] {o.output[:200]}"
            for tid, o in outcomes.items()
        ]
        return OrchestrationResult(
            status=status,
            outcomes=outcomes,
            consolidated_summary="\n".join(summary_lines),
            total_tokens=self.shared_budget.total_tokens,
            total_cost_usd=self.shared_budget.total_cost_usd,
        )
