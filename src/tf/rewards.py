"""Scoring rule, rescaled training reward, and the RL+Bonus agreement bonus.

Outcomes are encoded as strings: ``"correct"``, ``"wrong"``, ``"abstain"``.

* Scoring rule: +1 correct, 0 abstain, -t/(1-t) wrong. Answering has expected value
  (p - t)/(1 - t), i.e. normalized expected value p - t.
* Rescaled (bounded) reward used in training: (1 - t) times the scoring rule,
  i.e. 1-t correct, 0 abstain, -t wrong.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

Outcome = Literal["correct", "wrong", "abstain"]
_VALID = ("correct", "wrong", "abstain")


def _check(outcome: str, t: float) -> None:
    if outcome not in _VALID:
        raise ValueError(f"unknown outcome {outcome!r}; expected one of {_VALID}")
    if not 0.0 < t < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {t}")


def scoring_rule(outcome: Outcome, t: float) -> float:
    """Unnormalized scoring rule: +1 correct, 0 abstain, -t/(1-t) wrong."""
    _check(outcome, t)
    if outcome == "correct":
        return 1.0
    if outcome == "abstain":
        return 0.0
    return -t / (1.0 - t)


def rescaled_reward(outcome: Outcome, t: float) -> float:
    """Bounded training reward: 1-t correct, 0 abstain, -t wrong."""
    _check(outcome, t)
    if outcome == "correct":
        return 1.0 - t
    if outcome == "abstain":
        return 0.0
    return -t


def accuracy_reward(correct: bool) -> float:
    """Accuracy-only reward used for TAPS training (forced-answer prompt)."""
    return 1.0 if correct else 0.0


def agreement_bonus(answered: bool, label: int, delta: float) -> float:
    """RL+Bonus term: +delta if the decision matches label y (1=answer, 0=abstain), else -delta."""
    if label not in (0, 1):
        raise ValueError(f"label must be 0 or 1, got {label}")
    return delta if int(answered) == label else -delta


def expected_normalized_value(p: float | np.ndarray, t: float | np.ndarray) -> np.ndarray:
    """Normalized expected value of answering, p - t (equals (1-t) * E[scoring rule])."""
    return np.asarray(p, dtype=float) - np.asarray(t, dtype=float)
