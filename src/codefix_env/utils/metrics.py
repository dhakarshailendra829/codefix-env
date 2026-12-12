
"""
Metrics & Scoring
==================
All reward and score computation for CodeFix-Env.

Design:
- Base reward = fraction of tests passing
- Shaped reward = dense signal per step (partial credit)
- Penalties  = hint usage, extra steps, time
- Neural reward model (optional) = learned reward via PyTorch MLP,
  see reward_model.py (kept separate so importing this file never
  requires torch).
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass


# ─────────────────────────────────────────────
# Score Config
# ─────────────────────────────────────────────


@dataclass
class ScoringConfig:
    """Hyper-parameters for reward computation."""

    max_steps: int = 20
    hint_penalty: float = 0.05  # per hint used
    step_penalty: float = 0.01  # per extra step beyond min
    solve_bonus: float = 0.20  # bonus for solving all tests
    partial_credit_alpha: float = 0.5  # weight of partial progress in shaped reward
    time_decay_gamma: float = 0.99  # exponential decay per step
    ast_quality_weight: float = 0.05
    execution_efficiency_weight: float = 0.05


# ─────────────────────────────────────────────
# Rule-Based Rewards
# ─────────────────────────────────────────────


def compute_test_score(tests_passed: int, tests_total: int) -> float:
    """Fraction of tests passing. Core task signal."""
    if tests_total == 0:
        return 0.0
    return tests_passed / tests_total


def compute_ast_quality(
    original: str,
    current: str,
    language: str = "python",
) -> float:
    """Quality signal: 1.0 for valid Python AST, 0.0 for syntax errors."""

    del original  # Reserved for future structural-quality analysis.

    if language.lower() != "python":
        return 0.5

    try:
        tree = ast.parse(current)
    except (SyntaxError, TypeError, ValueError):
        return 0.0

    if not isinstance(tree, ast.Module):
        return 0.0

    # A syntactically valid AST is useful even if still semantically wrong.
    # Test outcomes remain the primary correctness signal.
    return 1.0


def compute_execution_efficiency(
    runtime_ms_values: list[float],
    timeout_ms: float = 5000.0,
) -> float:
    """Return execution speed score, or zero when no test ran."""

    if not runtime_ms_values:
        return 0.0

    valid_runtimes = [
        runtime for runtime in runtime_ms_values if runtime >= 0
    ]

    if not valid_runtimes:
        return 0.0

    average_runtime_ms = sum(valid_runtimes) / len(valid_runtimes)
    ratio = average_runtime_ms / timeout_ms
    return float(max(0.0, 1.0 - min(ratio, 1.0)))


def compute_shaped_reward(
    prev_passed: int,
    curr_passed: int,
    tests_total: int,
    step_count: int,
    hints_used: int,
    action_type: str,
    cfg: ScoringConfig | None = None,
    ast_quality: float = 0.0,
    execution_efficiency: float = 0.0,
) -> float:
    """
    Dense, shaped reward for a single step.

    Positive signal:
    - Progress: new tests passing → reward proportional to delta
    - Solve bonus: all tests pass

    Negative signal:
    - Regression: tests were broken
    - Hint penalty
    - Step penalty for idle actions (run_tests without changes)
    """
    if cfg is None:
        cfg = ScoringConfig()

    reward = 0.0

    if tests_total > 0:
        delta = (curr_passed - prev_passed) / tests_total
        # Progress signal with partial credit
        reward += delta * (1.0 + cfg.partial_credit_alpha)

    # Solve bonus
    if curr_passed == tests_total and tests_total > 0:
        reward += cfg.solve_bonus

    # Hint penalty
    reward -= hints_used * cfg.hint_penalty

    # AST quality and execution efficiency bonuses
    reward += ast_quality * cfg.ast_quality_weight
    reward += execution_efficiency * cfg.execution_efficiency_weight

    # Time decay: later steps get slightly less reward
    reward *= cfg.time_decay_gamma**step_count

    return float(reward)


def compute_final_score(
    tests_passed: int,
    tests_total: int,
    step_count: int,
    hints_used: int,
    cfg: ScoringConfig | None = None,
) -> float:
    """
    Final episode score in [0, 1].

    Full solution at minimum steps = 1.0
    Partial solutions penalised by steps and hints.
    """
    if cfg is None:
        cfg = ScoringConfig()

    if tests_total == 0:
        return 0.0

    base = tests_passed / tests_total

    # Step efficiency: solved in fewer steps → higher score
    # Normalised to [0, 1]: 1.0 if solved in 1 step, 0.5 at max_steps/2
    step_factor = math.exp(-cfg.step_penalty * max(0, step_count - 1))

    hint_deduction = hints_used * cfg.hint_penalty

    score = base * step_factor - hint_deduction
    return float(max(0.0, min(1.0, score)))


def compute_diff_score(original: str, current: str) -> float:
    """
    Compute how much the code has changed from the original.
    Returns 0.0 (unchanged) to 1.0 (completely different).
    Used as a signal to detect agent activity.
    """
    orig_lines = set(original.strip().splitlines())
    curr_lines = set(current.strip().splitlines())
    if not orig_lines:
        return 0.0
    jaccard = len(orig_lines & curr_lines) / len(orig_lines | curr_lines)
    return 1.0 - jaccard


@dataclass
class EpisodeMetrics:
    """Summary metrics for a completed episode — logged to W&B / stdout."""

    task_id: str
    solved: bool
    final_score: float
    total_steps: int
    hints_used: int
    tests_passed: int
    tests_total: int
    total_reward: float
    efficiency: float = 0.0  # solved? then steps_used / max_steps, else 0

    def __post_init__(self):
        if self.solved and self.total_steps > 0:
            self.efficiency = 1.0 - (self.total_steps / 20.0)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "solved": self.solved,
            "final_score": round(self.final_score, 4),
            "total_steps": self.total_steps,
            "hints_used": self.hints_used,
            "tests_passed": self.tests_passed,
            "tests_total": self.tests_total,
            "total_reward": round(self.total_reward, 4),
            "efficiency": round(self.efficiency, 4),
        }
