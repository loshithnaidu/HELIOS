"""Tiered working memory: pinned structured state + turn-aware history compaction."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, Field


def estimate_tokens(text: str) -> int:
    """Fast character-based token estimate (~4 chars per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class WorkingState(BaseModel):
    """Structured state pinned on every turn to prevent context rot."""

    goal: str = ""
    constraints: list[str] = Field(default_factory=list)
    files_touched: list[str] = Field(default_factory=list)
    verified_facts: list[str] = Field(default_factory=list)
    open_errors: list[str] = Field(default_factory=list)

    def add_constraint(self, constraint: str) -> None:
        cleaned = constraint.strip()
        if cleaned and cleaned not in self.constraints:
            self.constraints.append(cleaned)

    def record_file(self, path: str) -> None:
        cleaned = path.strip()
        if cleaned and cleaned not in self.files_touched:
            self.files_touched.append(cleaned)

    def add_fact(self, fact: str) -> None:
        cleaned = fact.strip()
        if cleaned and cleaned not in self.verified_facts:
            self.verified_facts.append(cleaned)
            if len(self.verified_facts) > 25:
                self.verified_facts = self.verified_facts[-25:]

    def add_error(self, error: str) -> None:
        cleaned = error.strip()
        if cleaned and cleaned not in self.open_errors:
            self.open_errors.append(cleaned)

    def resolve_error(self, substring: str) -> None:
        needle = substring.lower()
        self.open_errors = [e for e in self.open_errors if needle not in e.lower()]

    def clear_errors(self) -> None:
        self.open_errors.clear()

    def render_pinned_block(self) -> str:
        """Render a compact, deterministic state block for system prompt pinning."""
        sections = [f"Goal: {self.goal or '(unspecified)'}"]
        if self.constraints:
            sections.append("Constraints:\n" + "\n".join(f"- {c}" for c in self.constraints))
        if self.files_touched:
            sections.append("Files touched:\n" + "\n".join(f"- {f}" for f in self.files_touched))
        if self.verified_facts:
            sections.append("Verified facts:\n" + "\n".join(f"- {f}" for f in self.verified_facts))
        if self.open_errors:
            sections.append("Open errors:\n" + "\n".join(f"- {e}" for e in self.open_errors))
        else:
            sections.append("Open errors: none")
        return "<working_state>\n" + "\n".join(sections) + "\n</working_state>"


class ChatMessage(BaseModel):
    """Normalized conversation message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    turn_index: int = 0
    compacted: bool = False

    def to_provider_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls is not None:
            payload["tool_calls"] = self.tool_calls
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        return payload

    def token_estimate(self) -> int:
        total = estimate_tokens(self.content) + 4
        if self.tool_calls:
            total += estimate_tokens(str(self.tool_calls))
        return total


SummarizerFn = Callable[[list[ChatMessage]], Awaitable[str]]


class WorkingMemory:
    """Manages pinned working state and tiered compaction of chat history."""

    def __init__(
        self,
        *,
        goal: str = "",
        max_history_tokens: int = 24_000,
        keep_recent_turns: int = 4,
        stale_tool_char_limit: int = 240,
    ) -> None:
        self.state = WorkingState(goal=goal)
        self.history: list[ChatMessage] = []
        self.max_history_tokens = max_history_tokens
        self.keep_recent_turns = keep_recent_turns
        self.stale_tool_char_limit = stale_tool_char_limit
        self.current_turn = 0
        self._compacted_summary: str = ""

    def next_turn(self) -> int:
        self.current_turn += 1
        return self.current_turn

    def append(self, message: ChatMessage) -> None:
        if message.turn_index == 0:
            message.turn_index = self.current_turn
        self.history.append(message)

    def total_history_tokens(self) -> int:
        return sum(m.token_estimate() for m in self.history) + estimate_tokens(self._compacted_summary)

    def _prune_stale_tool_outputs(self) -> int:
        """Shrink bulky tool outputs from older turns while keeping recent turns verbatim."""
        cutoff_turn = max(0, self.current_turn - self.keep_recent_turns)
        pruned_count = 0
        for msg in self.history:
            if msg.role == "tool" and not msg.compacted and msg.turn_index <= cutoff_turn:
                if len(msg.content) > self.stale_tool_char_limit:
                    orig_len = len(msg.content)
                    first_line = msg.content.splitlines()[0][:120] if msg.content else ""
                    tool_label = msg.name or "tool"
                    msg.content = (
                        f"[compacted {tool_label} output ({orig_len} chars): {first_line} ...]"
                    )
                    msg.compacted = True
                    pruned_count += 1
        return pruned_count

    def _group_by_turn(self) -> list[list[ChatMessage]]:
        """Group messages by turn_index so tool_calls and their tool results move together."""
        groups: list[list[ChatMessage]] = []
        for msg in self.history:
            if not groups or groups[-1][0].turn_index != msg.turn_index:
                groups.append([msg])
            else:
                groups[-1].append(msg)
        return groups

    def _extractive_summary(self, dropped_messages: list[ChatMessage]) -> str:
        bullets: list[str] = []
        for msg in dropped_messages:
            if msg.role == "user" and msg.content.strip():
                bullets.append(f"User: {msg.content.strip()[:140]}")
            elif msg.role == "assistant" and msg.content.strip():
                bullets.append(f"Assistant: {msg.content.strip()[:140]}")
        if not bullets:
            return f"Earlier turns ({len(dropped_messages)} messages) compacted."
        return "\n".join(bullets[-8:])

    async def compact(self, summarizer: SummarizerFn | None = None) -> dict[str, int]:
        """Apply tiered compaction: prune stale tool outputs, then compact oldest turns if needed."""
        pruned_tools = self._prune_stale_tool_outputs()
        dropped_turns = 0

        if self.total_history_tokens() <= self.max_history_tokens:
            return {"pruned_tools": pruned_tools, "dropped_turns": 0}

        groups = self._group_by_turn()
        # Keep at least the most recent turn(s) intact
        min_keep = min(len(groups), max(1, self.keep_recent_turns // 2))
        dropped_messages: list[ChatMessage] = []

        while len(groups) > min_keep and self.total_history_tokens() > self.max_history_tokens:
            oldest = groups.pop(0)
            dropped_messages.extend(oldest)
            self.history = [m for grp in groups for m in grp]
            dropped_turns += 1

        if dropped_messages:
            new_summary = (
                await summarizer(dropped_messages)
                if summarizer is not None
                else self._extractive_summary(dropped_messages)
            )
            if self._compacted_summary:
                self._compacted_summary = f"{self._compacted_summary}\n{new_summary}".strip()
            else:
                self._compacted_summary = new_summary
            # Cap compacted summary size
            if len(self._compacted_summary) > 2000:
                self._compacted_summary = self._compacted_summary[-2000:]

        return {"pruned_tools": pruned_tools, "dropped_turns": dropped_turns}

    def build_messages(
        self,
        system_prompt: str,
        *,
        static_rules: str = "",
    ) -> list[dict[str, Any]]:
        """Assemble provider-ready messages with a byte-stable cacheable prefix.

        Order:
        1. Static system prompt + repo rules (cacheable prefix — byte-for-byte stable).
        2. Dynamic working state + compacted summary (changes per turn).
        3. Recent conversation history.
        """
        static_prefix = system_prompt.rstrip()
        if static_rules.strip():
            static_prefix = f"{static_prefix}\n\n{static_rules.strip()}"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": static_prefix, "cache_control": {"type": "ephemeral"}},
            {"role": "system", "content": self.state.render_pinned_block()},
        ]
        if self._compacted_summary:
            messages.append(
                {
                    "role": "system",
                    "content": f"<compacted_history>\n{self._compacted_summary}\n</compacted_history>",
                }
            )
        messages.extend(msg.to_provider_dict() for msg in self.history)
        return messages
