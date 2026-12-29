"""Auto-reject and retry (FR-LCK-04, docs/08 §4).

Policy: render with the requested seed; score; while CLS < threshold and retries remain,
re-render with a new deterministic seed. Keep the best-scoring take. Every attempt's seed,
score and cost is logged. Model errors (``VideoError`` with ``retryable=False``) propagate —
they are reported, never retried silently (NFR-REL-01); infrastructure errors are already
retried once inside the executor.

Metrics: re-roll rate = renders per approved shot; cost per approved shot = Σ cost of all
renders + scoring ÷ approved shots.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from app.scoring.camera_lock import REJECT_THRESHOLD, ScoreResult
from app.video.base import RenderResult

SEED_STRIDE = 1_000_003
DEFAULT_MAX_RETRIES = 2


def next_seed(base_seed: int, attempt: int) -> int:
    """Deterministic seed for attempt k (0 = the requested seed)."""
    return (base_seed + attempt * SEED_STRIDE) % (2**31 - 1)


class Attempt(BaseModel):
    attempt: int
    seed: int
    camera_lock_score: float
    passed: bool
    render_cost_usd: float
    score_cost_usd: float
    gpu_seconds: float
    video_path: str


class RetryOutcome(BaseModel):
    attempts: list[Attempt] = Field(default_factory=list)
    best_index: int = 0
    approved: bool = False
    threshold: float = REJECT_THRESHOLD
    max_retries: int = DEFAULT_MAX_RETRIES

    @property
    def best(self) -> Attempt:
        return self.attempts[self.best_index]

    @property
    def rerolls(self) -> int:
        return max(0, len(self.attempts) - 1)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(a.render_cost_usd + a.score_cost_usd for a in self.attempts), 6)


def render_until_pass(
    render_fn: Callable[[int], RenderResult],
    score_fn: Callable[[RenderResult], ScoreResult],
    *,
    seed: int,
    max_retries: int = DEFAULT_MAX_RETRIES,
    threshold: float = REJECT_THRESHOLD,
    log: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[RetryOutcome, RenderResult, ScoreResult]:
    """Best-of-N with new seeds. Returns (outcome log, best render, best score)."""
    if max_retries < 0:
        raise ValueError("max_retries must be ≥ 0")
    outcome = RetryOutcome(threshold=threshold, max_retries=max_retries)
    best: tuple[RenderResult, ScoreResult] | None = None
    for k in range(max_retries + 1):
        s = next_seed(seed, k)
        render = render_fn(s)
        score = score_fn(render)
        passed = score.camera_lock_score >= threshold
        att = Attempt(
            attempt=k,
            seed=s,
            camera_lock_score=round(score.camera_lock_score, 3),
            passed=passed,
            render_cost_usd=render.gpu.cost_estimate_usd,
            score_cost_usd=score.cost_estimate_usd,
            gpu_seconds=render.gpu.seconds + score.gpu_seconds,
            video_path=str(render.video_path),
        )
        outcome.attempts.append(att)
        if log:
            log({"event": "render_attempt", **att.model_dump(), "threshold": threshold})
        if best is None or score.camera_lock_score > best[1].camera_lock_score:
            best = (render, score)
            outcome.best_index = k
        if passed:
            break
    assert best is not None
    outcome.approved = best[1].camera_lock_score >= threshold
    if log:
        log(
            {
                "event": "render_retry_summary",
                "approved": outcome.approved,
                "attempts": len(outcome.attempts),
                "best_seed": outcome.best.seed,
                "best_score": outcome.best.camera_lock_score,
                "total_cost_usd": outcome.total_cost_usd,
            }
        )
    return outcome, best[0], best[1]


def reroll_rate(outcomes: Sequence[RetryOutcome]) -> float | None:
    """Renders per approved shot (goal ≤ 1.5, docs/08 §1)."""
    approved = sum(1 for o in outcomes if o.approved)
    if approved == 0:
        return None
    return sum(len(o.attempts) for o in outcomes) / approved


def cost_per_approved_shot(outcomes: Sequence[RetryOutcome]) -> float | None:
    """Σ cost of all renders + scoring ÷ approved shots (None when nothing was approved)."""
    approved = sum(1 for o in outcomes if o.approved)
    if approved == 0:
        return None
    return round(sum(o.total_cost_usd for o in outcomes) / approved, 6)
