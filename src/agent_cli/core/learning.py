"""Adaptive Reinforcement Learning Engine (contextual Beta/Thompson sampling bandit over SQLite)."""

from __future__ import annotations

import random
from dataclasses import dataclass

from agent_cli.storage.intelligence_db import IntelligenceDB, TaskOutcome


def compute_reward(outcome: TaskOutcome) -> float:
    """Compute a normalized [0.0, 1.0] reward from measurable execution outcomes."""
    score = 0.0
    if outcome.completed:
        score += 0.5
    if outcome.tests_passed is True:
        score += 0.3
    elif outcome.tests_passed is False:
        score -= 0.2
    # Penalize excessive retries gently
    score -= min(0.25, outcome.retries * 0.05)
    # Incorporate explicit user feedback when provided
    if outcome.user_feedback is not None:
        score += 0.2 * outcome.user_feedback
    return max(0.0, min(1.0, score))


@dataclass(frozen=True)
class ModelRecommendation:
    model_id: str
    estimated_reward: float | None
    sample_count: int
    confidence: str
    reason: str


class AdaptiveLearningEngine:
    """Lightweight CPU-only contextual bandit recommending models from real task outcomes."""

    def __init__(
        self,
        db: IntelligenceDB,
        *,
        enabled: bool = True,
        min_samples: int = 3,
        seed: int | None = None,
    ) -> None:
        self.db = db
        self.enabled = enabled
        self.min_samples = min_samples
        self.auto_route = False  # Recommendation mode by default
        self._rng = random.Random(seed)

    def _arm_stats(self, task_type: str) -> dict[str, tuple[float, float, int]]:
        """Return {provider/model: (alpha, beta, count)} for a task type."""
        arms: dict[str, tuple[float, float, int]] = {}
        for o in self.db.list_outcomes(task_type=task_type, limit=500):
            key = f"{o.provider_id}/{o.model_id}"
            a, b, n = arms.get(key, (1.0, 1.0, 0))
            r = compute_reward(o)
            arms[key] = (a + r, b + (1.0 - r), n + 1)
        return arms

    def recommend(self, task_type: str, candidates: list[str]) -> ModelRecommendation | None:
        """Recommend a model from candidates using Thompson sampling (never overrides permissions)."""
        if not self.enabled or not candidates:
            return None
        arms = self._arm_stats(task_type)
        best_id = candidates[0]
        best_sample = -1.0
        for cid in candidates:
            a, b, _ = arms.get(cid, (1.0, 1.0, 0))
            sample = self._rng.betavariate(a, b)
            if sample > best_sample:
                best_sample = sample
                best_id = cid
        a, b, n = arms.get(best_id, (1.0, 1.0, 0))
        if n < self.min_samples:
            return ModelRecommendation(
                model_id=best_id,
                estimated_reward=None,
                sample_count=n,
                confidence="insufficient_data",
                reason=f"Needs {self.min_samples} samples (currently {n}) for '{task_type}'.",
            )
        mean_r = a / (a + b)
        conf = "high" if n >= 10 else "medium"
        return ModelRecommendation(
            model_id=best_id,
            estimated_reward=round(mean_r, 3),
            sample_count=n,
            confidence=conf,
            reason=f"Mean measured reward {mean_r:.2f} over {n} '{task_type}' run(s).",
        )

    def feedback(self, outcome_id: str, rating: float) -> bool:
        return self.db.update_feedback(outcome_id, rating)

    def stats(self) -> dict[str, object]:
        outcomes = self.db.list_outcomes(limit=500)
        by_model: dict[str, list[float]] = {}
        for o in outcomes:
            key = f"{o.provider_id}/{o.model_id}"
            by_model.setdefault(key, []).append(compute_reward(o))
        summary = {
            k: {
                "samples": len(vs),
                "mean_reward": round(sum(vs) / len(vs), 3),
            }
            for k, vs in by_model.items()
        }
        return {
            "enabled": self.enabled,
            "mode": "auto_route" if self.auto_route else "recommendation_only",
            "total_outcomes": len(outcomes),
            "models": summary,
        }

    def reset(self) -> None:
        self.db.clear_outcomes()
