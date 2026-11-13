"""Behavioral decision readout (after Kumaran et al., 2026) with SIMEX noise correction.

Model, fit over (question, threshold) pairs:

    P(abstain | q, t) = sigma(b + v * logit(t) - w * z_q)

where z_q = logit(x_q) (x_q = beta-binomial posterior mean of p_q) for the primary fit,
the logit of a calibrated probe score for the secondary fit, or Base's answer-vs-abstain
log-odds m_q for H3. Targets are soft probabilities P(abstain) read from logits, so the
fit maximizes the Bernoulli log-likelihood with fractional targets (IRLS).

SIMEX (Cook & Stefanski, 1994): add Gaussian noise with variance lambda_s * sigma_q^2 to
z_q for lambda_s in {0.5, 1, 1.5, 2}, refit, average over replicates, and extrapolate each
coefficient quadratically in lambda_s to lambda_s = -1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import expit, logit

SIMEX_LAMBDAS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
_EPS = 1e-6


@dataclass
class ReadoutFit:
    """Fitted readout coefficients."""

    b: float
    v: float
    w: float
    nll: float = float("nan")
    n_obs: int = 0

    @property
    def v_over_w(self) -> float:
        return self.v / self.w if self.w != 0 else float("nan")

    def to_dict(self) -> dict[str, float]:
        d = asdict(self)
        d["v_over_w"] = self.v_over_w
        return d


def design_matrix(t: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Columns [1, logit t, -z] so that coefficients are (b, v, w)."""
    t = np.clip(np.asarray(t, dtype=float), _EPS, 1 - _EPS)
    z = np.asarray(z, dtype=float)
    return np.column_stack([np.ones_like(t), logit(t), -z])


def _irls(X: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None, max_iter: int = 100, tol: float = 1e-10, ridge: float = 1e-8) -> np.ndarray:
    """Newton/IRLS for logistic regression with soft targets y in [0, 1]."""
    n, d = X.shape
    sw = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    beta = np.zeros(d)
    for _ in range(max_iter):
        eta = X @ beta
        mu = expit(eta)
        grad = X.T @ (sw * (y - mu)) - ridge * beta
        W = sw * mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(d)
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def bernoulli_nll(y: np.ndarray, p: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Mean negative log-likelihood with soft targets."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    ll = y * np.log(p) + (1 - y) * np.log(1 - p)
    if weights is None:
        return float(-ll.mean())
    return float(-(weights * ll).sum() / weights.sum())


def fit_readout(t: np.ndarray, z: np.ndarray, p_abstain: np.ndarray, weights: np.ndarray | None = None) -> ReadoutFit:
    """Fit (b, v, w) by maximum likelihood.

    Args:
        t: thresholds, one per observation (flattened (q, t) pairs).
        z: confidence covariate per observation (e.g. logit x_q repeated over thresholds).
        p_abstain: observed P(abstain) per observation, in [0, 1].
        weights: optional observation weights.
    """
    y = np.clip(np.asarray(p_abstain, dtype=float), 0.0, 1.0)
    X = design_matrix(t, z)
    b, v, w = _irls(X, y, weights)
    nll = bernoulli_nll(y, expit(X @ np.array([b, v, w])), weights)
    return ReadoutFit(b=float(b), v=float(v), w=float(w), nll=nll, n_obs=len(y))


def predict_abstain(fit: ReadoutFit, t: np.ndarray, z: np.ndarray) -> np.ndarray:
    """P(abstain) under a fitted readout."""
    return expit(design_matrix(t, z) @ np.array([fit.b, fit.v, fit.w]))


def heldout_nll(fit: ReadoutFit, t: np.ndarray, z: np.ndarray, p_abstain: np.ndarray) -> float:
    return bernoulli_nll(np.asarray(p_abstain, dtype=float), predict_abstain(fit, t, z))


def simex_readout(
    t: np.ndarray,
    z: np.ndarray,
    p_abstain: np.ndarray,
    sigma2: np.ndarray,
    lambdas: tuple[float, ...] = SIMEX_LAMBDAS,
    n_rep: int = 50,
    seed: int = 0,
    group: np.ndarray | None = None,
) -> tuple[ReadoutFit, dict[str, list[float]]]:
    """SIMEX-corrected readout.

    Args:
        t, z, p_abstain: as in :func:`fit_readout` (one row per (q, t) pair).
        sigma2: measurement-error variance of z per observation.
        lambdas: added-noise multipliers.
        n_rep: refits per lambda.
        seed: RNG seed.
        group: optional question index per row. If given, one noise draw is shared by all
            rows of the same question (the error in z_q is per question, not per pair).

    Returns:
        (corrected fit, trace) where trace maps "lambda", "b", "v", "w" to the averaged
        coefficients at lambda = 0 (naive) and each lambda_s.
    """
    rng = np.random.default_rng(seed)
    z = np.asarray(z, dtype=float)
    sigma2 = np.broadcast_to(np.asarray(sigma2, dtype=float), z.shape)
    naive = fit_readout(t, z, p_abstain)
    lam_all = [0.0]
    coefs = [[naive.b, naive.v, naive.w]]
    if group is not None:
        group = np.asarray(group)
        uniq, inv = np.unique(group, return_inverse=True)
    for lam in lambdas:
        reps = []
        for _ in range(n_rep):
            if group is None:
                noise = rng.standard_normal(z.shape)
            else:
                noise = rng.standard_normal(len(uniq))[inv]
            f = fit_readout(t, z + np.sqrt(lam * sigma2) * noise, p_abstain)
            reps.append([f.b, f.v, f.w])
        lam_all.append(lam)
        coefs.append(np.mean(reps, axis=0).tolist())
    lam_arr = np.asarray(lam_all)
    C = np.asarray(coefs)
    corrected = []
    for j in range(3):
        poly = np.polyfit(lam_arr, C[:, j], deg=2)
        corrected.append(float(np.polyval(poly, -1.0)))
    b, v, w = corrected
    nll = bernoulli_nll(np.clip(np.asarray(p_abstain, float), 0, 1), expit(design_matrix(t, z) @ np.array(corrected)))
    trace = {"lambda": lam_arr.tolist(), "b": C[:, 0].tolist(), "v": C[:, 1].tolist(), "w": C[:, 2].tolist()}
    return ReadoutFit(b=b, v=v, w=w, nll=nll, n_obs=len(z)), trace


def flatten_pairs(a_answer: np.ndarray, z_q: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Turn per-question answer probabilities (Q, n_t) into flat (t, z, p_abstain, group) arrays."""
    a_answer = np.asarray(a_answer, dtype=float)
    q, nt = a_answer.shape
    t = np.tile(np.asarray(thresholds, dtype=float), q)
    z = np.repeat(np.asarray(z_q, dtype=float), nt)
    g = np.repeat(np.arange(q), nt)
    return t, z, 1.0 - a_answer.reshape(-1), g


def recalibrated_answer_probs(fit: ReadoutFit, m_q: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """H3: answer probabilities (Q, n_t) from Base's log-odds m_q under a 3-parameter readout."""
    thresholds = np.asarray(thresholds, dtype=float)
    m_q = np.asarray(m_q, dtype=float)
    t = np.tile(thresholds, len(m_q))
    z = np.repeat(m_q, len(thresholds))
    return (1.0 - predict_abstain(fit, t, z)).reshape(len(m_q), len(thresholds))
