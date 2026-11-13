"""Calibrate the RL+Bonus delta so its decision-token gradient matches lambda * BCE.

Let l = log P(abstain) - log P(not abstain) be the decision log-odds of the first generated
token for a (q, t) pair, and p = sigma(l) = P(abstain).

* Target loss lambda * BCE(P(answer), y) has dL/dl = lambda * (p - (1 - y)) per pair
  (divided by the number of pairs, since the BCE is averaged).
* The bonus enters the reward, hence the advantage after group centering:
  A_i^bonus = b_i - mean_j b_j with b_i = +delta if rollout i's decision matches y else -delta.
  Its policy-gradient loss -A_i log pi(first token_i) / Z (Z = max_new_tokens * N) has
  d/dl log pi(abstain) = 1 - p and d/dl log pi(answer token) = -p.

Both gradients are linear in their coefficients, so after measuring mean |gradient| over a
30-step RL+Bonus run with a reference delta_0, delta = delta_0 * mean|g_BCE| / mean|g_bonus|.
The cosine similarity between the two per-pair gradient vectors is logged every 10 steps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def bce_decision_grad(p_abstain: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Per-pair dL/dl for lambda * mean BCE over pairs."""
    p = np.asarray(p_abstain, dtype=float)
    return lam * (p - (1.0 - np.asarray(y, dtype=float))) / p.size


def bonus_decision_grad(
    p_abstain: np.ndarray, abstained: np.ndarray, y: np.ndarray, delta: float, normalizer: float
) -> np.ndarray:
    """Per-pair dL/dl of the bonus part of the Dr. GRPO loss.

    Args:
        p_abstain: (P,) P(abstain) per (q, t) pair.
        abstained: (P, G) boolean, whether each of the G rollouts in the group abstained.
        y: (P,) labels (1 = answer).
        delta: bonus magnitude.
        normalizer: Dr. GRPO constant max_new_tokens * N.
    """
    p = np.asarray(p_abstain, dtype=float)[:, None]
    ab = np.asarray(abstained, dtype=bool)
    yy = np.asarray(y, dtype=int)[:, None]
    match = (~ab).astype(int) == yy
    b = np.where(match, delta, -delta)
    adv = b - b.mean(axis=1, keepdims=True)
    dlogpi = np.where(ab, 1.0 - p, -p)
    return -(adv * dlogpi).sum(axis=1) / normalizer


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


@dataclass
class DeltaCalibrator:
    """Accumulates gradient magnitudes over calibration steps."""

    lam: float
    delta0: float
    bce_abs: list[float] = field(default_factory=list)
    bonus_abs: list[float] = field(default_factory=list)
    cosines: list[tuple[int, float]] = field(default_factory=list)

    def update(self, step: int, p_abstain: np.ndarray, abstained: np.ndarray, y: np.ndarray, normalizer: float, log_every: int = 10) -> dict[str, float]:
        g_bce = bce_decision_grad(p_abstain, y, self.lam)
        g_bon = bonus_decision_grad(p_abstain, abstained, y, self.delta0, normalizer)
        self.bce_abs.append(float(np.mean(np.abs(g_bce))))
        self.bonus_abs.append(float(np.mean(np.abs(g_bon))))
        out = {"calib/bce_grad_abs": self.bce_abs[-1], "calib/bonus_grad_abs": self.bonus_abs[-1]}
        if step % log_every == 0:
            c = cosine(g_bce, g_bon)
            self.cosines.append((step, c))
            out["calib/grad_cosine"] = c
        return out

    def delta(self) -> float:
        num, den = np.mean(self.bce_abs), np.mean(self.bonus_abs)
        if den <= 0:
            raise RuntimeError("bonus gradient is zero; cannot calibrate (no decision variation in groups)")
        return float(self.delta0 * num / den)

    def save(self, path: str | Path) -> dict:
        res = {"lambda": self.lam, "delta0": self.delta0, "delta": self.delta(), "steps": len(self.bce_abs),
               "mean_bce_grad_abs": float(np.mean(self.bce_abs)), "mean_bonus_grad_abs": float(np.mean(self.bonus_abs)),
               "cosines": self.cosines}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(res, indent=2))
        return res
