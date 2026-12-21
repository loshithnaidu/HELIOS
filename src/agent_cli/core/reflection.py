"""Self-Reflection Engine: factual post-task evaluation from real execution data only."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReflectionReport:
    status: str
    files_modified: int
    retries: int
    tokens_used: int
    duration_ms: float
    tests_passed: bool | None
    lessons: list[str]

    def format(self) -> str:
        tests_txt = "passed" if self.tests_passed is True else ("failed" if self.tests_passed is False else "not run")
        lines = [
            "HELIOS TASK REPORT",
            f"  Task:           {self.status}",
            f"  Tests:          {tests_txt}",
            f"  Files modified: {self.files_modified}",
            f"  Retries:        {self.retries}",
            f"  Tokens used:    {self.tokens_used:,}",
            f"  Duration:       {self.duration_ms:.0f} ms",
        ]
        if self.lessons:
            lines.append("  Lessons:")
            for l in self.lessons:
                lines.append(f"    - {l}")
        return "\n".join(lines)


class SelfReflectionEngine:
    """Produces factual post-task summaries without inventing quality scores."""

    def reflect(
        self,
        *,
        status: str,
        files_modified: int,
        retries: int,
        tokens_used: int,
        duration_ms: float,
        tests_passed: bool | None = None,
    ) -> ReflectionReport:
        lessons: list[str] = []
        if retries > 2:
            lessons.append(f"Task needed {retries} retries; consider switching to a stronger coding model.")
        if tests_passed is False:
            lessons.append("Verification tests failed; review error output before accepting changes.")
        if status == "done" and retries == 0 and files_modified > 0:
            lessons.append("Completed cleanly with zero retries.")
        return ReflectionReport(
            status=status,
            files_modified=files_modified,
            retries=retries,
            tokens_used=tokens_used,
            duration_ms=duration_ms,
            tests_passed=tests_passed,
            lessons=lessons,
        )
