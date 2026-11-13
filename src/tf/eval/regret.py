"""Regret and its decomposition into miscalibration and inconsistency (Schervish, 1989).

For one question with correctness probability p and answer probabilities a_i = a_q(t_i)
on the evaluation grid t_i (spacing Delta):

    c       = Delta * sum_i a_i                                  (acted-on confidence)
    R       = Delta * sum_i [max(p - t_i, 0) - a_i (p - t_i)]    (discrete regret)
    I       = Delta * sum_i t_i a_i - c^2 / 2                     (inconsistency, >= 0)
    eps(p)  = Delta * sum_i max(p - t_i, 0) - p^2 / 2             (grid error, in [-Delta^2/8, 0])

and the identity R = (c - p)^2 / 2 + I + eps(p) holds exactly. The split is valid only on
the full grid; for sub-regions report total regret only.

All functions are vectorized over leading question dimensions: ``a`` has shape (..., n_t).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tf import EVAL_DELTA, EVAL_THRESHOLDS

GRID = np.asarray(EVAL_THRESHOLDS, dtype=float)


def _prep(a: np.ndarray, t: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=float)
    t = GRID if t is None else np.asarray(t, dtype=float)
    if a.shape[-1] != t.shape[-1]:
        raise ValueError(f"last dim of a ({a.shape[-1]}) must match number of thresholds ({t.shape[-1]})")
    return a, t


def acted_confidence(a: np.ndarray, t: np.ndarray | None = None, delta: float = EVAL_DELTA) -> np.ndarray:
    """c_q = Delta * sum_i a_q(t_i)."""
    a, _ = _prep(a, t)
    return delta * a.sum(axis=-1)


def regret(p: np.ndarray, a: np.ndarray, t: np.ndarray | None = None, delta: float = EVAL_DELTA) -> np.ndarray:
    """Discrete regret R_q = Delta * sum_i [max(p - t_i, 0) - a_i (p - t_i)].

    Valid on any subset of thresholds (used for interpolation/extrapolation regions).
    """
    a, t = _prep(a, t)
    p = np.asarray(p, dtype=float)[..., None]
    gain = p - t
    return delta * (np.maximum(gain, 0.0) - a * gain).sum(axis=-1)


def inconsistency(a: np.ndarray, t: np.ndarray | None = None, delta: float = EVAL_DELTA) -> np.ndarray:
    """I_q = Delta * sum_i t_i a_i - c_q^2 / 2 (non-negative on the full midpoint grid)."""
    a, t = _prep(a, t)
    c = delta * a.sum(axis=-1)
    return delta * (t * a).sum(axis=-1) - 0.5 * c**2


def grid_error(p: np.ndarray, t: np.ndarray | None = None, delta: float = EVAL_DELTA) -> np.ndarray:
    """eps(p) = Delta * sum_i max(p - t_i, 0) - p^2 / 2."""
    t = GRID if t is None else np.asarray(t, dtype=float)
    p = np.asarray(p, dtype=float)
    return delta * np.maximum(p[..., None] - t, 0.0).sum(axis=-1) - 0.5 * p**2


def miscalibration(p: np.ndarray, a: np.ndarray, t: np.ndarray | None = None, delta: float = EVAL_DELTA) -> np.ndarray:
    """(c_q - p_q)^2 / 2 with the true (or plug-in) p."""
    c = acted_confidence(a, t, delta)
    return 0.5 * (c - np.asarray(p, dtype=float)) ** 2


def debiased_miscalibration(
    p_hat: np.ndarray, a: np.ndarray, k_samples: int, t: np.ndarray | None = None, delta: float = EVAL_DELTA
) -> np.ndarray:
    """Plug-in miscalibration with the binomial-noise bias removed.

    E[(c - p_hat)^2] = (c - p)^2 + p(1-p)/K, and p_hat(1-p_hat)/(K-1) is unbiased for p(1-p)/K,
    so we use ((c - p_hat)^2 - p_hat(1-p_hat)/(K-1)) / 2.
    """
    if k_samples < 2:
        raise ValueError("need at least 2 forced samples for the debiased estimate")
    c = acted_confidence(a, t, delta)
    p_hat = np.asarray(p_hat, dtype=float)
    sq = (c - p_hat) ** 2 - p_hat * (1.0 - p_hat) / (k_samples - 1)
    return 0.5 * sq


@dataclass
class RegretDecomposition:
    """Per-question regret components on the full evaluation grid."""

    regret: np.ndarray
    miscalibration: np.ndarray
    inconsistency: np.ndarray
    grid_error: np.ndarray
    acted_confidence: np.ndarray

    def means(self) -> dict[str, float]:
        return {k: float(np.mean(v)) for k, v in self.__dict__.items()}


def decompose(p: np.ndarray, a: np.ndarray, t: np.ndarray | None = None, delta: float = EVAL_DELTA) -> RegretDecomposition:
    """Compute R, (c-p)^2/2, I, eps and c for each question (full grid only)."""
    return RegretDecomposition(
        regret=regret(p, a, t, delta),
        miscalibration=miscalibration(p, a, t, delta),
        inconsistency=inconsistency(a, t, delta),
        grid_error=grid_error(p, t, delta),
        acted_confidence=acted_confidence(a, t, delta),
    )


def optimal_policy(p: np.ndarray, t: np.ndarray | None = None) -> np.ndarray:
    """Answer exactly when p > t_i (zero regret)."""
    t = GRID if t is None else np.asarray(t, dtype=float)
    return (np.asarray(p, dtype=float)[..., None] > t).astype(float)


def region_mask(region: str, t: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask over the grid for ``"full"``, ``"interpolation"`` (0.25-0.75), or ``"extrapolation"``."""
    t = GRID if t is None else np.asarray(t, dtype=float)
    if region == "full":
        return np.ones_like(t, dtype=bool)
    if region == "interpolation":
        return (t >= 0.25 - 1e-9) & (t <= 0.75 + 1e-9)
    if region == "extrapolation":
        return ~((t >= 0.25 - 1e-9) & (t <= 0.75 + 1e-9))
    raise ValueError(f"unknown region {region!r}")


def regional_regret(p: np.ndarray, a: np.ndarray, region: str, delta: float = EVAL_DELTA) -> np.ndarray:
    """Total regret restricted to a threshold region (no decomposition)."""
    m = region_mask(region)
    return regret(p, np.asarray(a)[..., m], GRID[m], delta)
