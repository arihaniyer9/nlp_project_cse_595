"""Beta-binomial prior over p_q, posterior means, and the answer/abstain label y.

The prior (alpha, beta) is fit by maximum likelihood to Base's correct counts on the
training questions (n = 8 forced answers each). The posterior mean for a question with
k correct out of n is (alpha + k) / (alpha + beta + n). The label is y = 1 ("answer")
if the posterior mean exceeds t, else 0 ("abstain").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass(frozen=True)
class BetaPrior:
    """Beta(alpha, beta) prior over per-question correctness probability."""

    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def strength(self) -> float:
        """Pseudo-count alpha + beta."""
        return self.alpha + self.beta


def fit_beta_binomial(k: np.ndarray, n: int | np.ndarray) -> BetaPrior:
    """Maximum-likelihood fit of a beta-binomial prior.

    Args:
        k: correct counts per question.
        n: number of trials per question (scalar or array).

    Returns:
        The fitted :class:`BetaPrior`.
    """
    k = np.asarray(k, dtype=float)
    n_arr = np.broadcast_to(np.asarray(n, dtype=float), k.shape)
    if np.any(k < 0) or np.any(k > n_arr):
        raise ValueError("counts must satisfy 0 <= k <= n")

    def nll(log_params: np.ndarray) -> float:
        a, b = np.exp(log_params)
        return -float(np.sum(stats.betabinom.logpmf(k, n_arr, a, b)))

    # Method-of-moments start.
    p = k / n_arr
    m = float(np.clip(p.mean(), 1e-3, 1 - 1e-3))
    v = float(max(p.var(), 1e-4))
    s0 = float(np.clip(m * (1 - m) / v - 1, 0.1, 1e3))
    x0 = np.log([m * s0, (1 - m) * s0])
    res = optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
    res = optimize.minimize(nll, res.x, method="L-BFGS-B")
    a, b = np.exp(res.x)
    return BetaPrior(alpha=float(a), beta=float(b))


def posterior_mean(k: np.ndarray | float, n: np.ndarray | float, prior: BetaPrior) -> np.ndarray:
    """Posterior mean (alpha + k) / (alpha + beta + n)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    return (prior.alpha + k) / (prior.alpha + prior.beta + n)


def posterior_logit_variance(x: np.ndarray, prior: BetaPrior, n: int) -> np.ndarray:
    """Delta-method variance of logit(x) for a posterior mean based on n samples.

    sigma^2 = 1 / ((alpha + beta + n) * x * (1 - x)). Used by SIMEX in the readout.
    """
    x = np.asarray(x, dtype=float)
    return 1.0 / ((prior.alpha + prior.beta + n) * x * (1.0 - x))


def decision_label(p_bar: np.ndarray | float, t: np.ndarray | float) -> np.ndarray:
    """Label y = 1 ("answer") if p_bar > t, else 0 ("abstain")."""
    return (np.asarray(p_bar) > np.asarray(t)).astype(int)
