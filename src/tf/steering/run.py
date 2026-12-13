"""Steering along the probe direction and comparison with the readout's prediction.

At layers best-1, best, best+1, add alpha * SD * u at the last prompt token (u = unit probe
direction, SD = std of dev projections on u), alpha in {+-0.5, +-1, +-2}. Observed effect:
change in abstention log-odds on threshold prompts vs alpha = 0. Predicted effect: the
secondary readout (covariate = calibrated probe logit) gives
    delta log-odds(abstain) = -w_secondary * platt_slope * delta(probe decision score),
with delta(probe score) = alpha * SD * (coef . u) in the probe's input space.
The observed-vs-predicted slope (through the origin) is reported with a bootstrap CI over
questions. A slope near 1 is suggestive; a null is ambiguous.
"""

from __future__ import annotations

import numpy as np
import torch

from tf.eval.answer_probs import abstain_logprobs
from tf.steering.hooks import add_vector_at_last_token


def steering_vector(direction: np.ndarray, dev_states: np.ndarray, alpha: float) -> torch.Tensor:
    u = direction / np.linalg.norm(direction)
    sd = float(np.std(dev_states.astype(np.float64) @ u))
    return torch.tensor(alpha * sd * u, dtype=torch.float32)


@torch.no_grad()
def observed_effects(model, tok, prompts: list[str], abstain_id: int, layer: int, direction: np.ndarray, dev_states: np.ndarray,
                     alphas: list[float], batch_size: int = 32) -> dict[float, np.ndarray]:
    """Change in abstention log-odds per prompt for each alpha. Implemented and unit-tested, but not run for the report."""
    lpa0, lpn0 = abstain_logprobs(model, tok, prompts, abstain_id, batch_size)
    base = lpa0 - lpn0
    out = {}
    for a in alphas:
        with add_vector_at_last_token(model, layer, steering_vector(direction, dev_states, a)):
            lpa, lpn = abstain_logprobs(model, tok, prompts, abstain_id, batch_size)
        out[a] = (lpa - lpn) - base
    return out


def predicted_effect(alpha: float, sd: float, probe_coef_dot_u: float, platt_slope: float, w_secondary: float) -> float:
    return -w_secondary * platt_slope * alpha * sd * probe_coef_dot_u


def slope_through_origin(observed: np.ndarray, predicted: np.ndarray) -> float:
    o, p = np.asarray(observed, float).ravel(), np.asarray(predicted, float).ravel()
    return float((o @ p) / (p @ p)) if p @ p > 0 else float("nan")


def slope_ci(observed: np.ndarray, predicted: np.ndarray, B: int = 2000, level: float = 0.9, seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap over questions. ``observed``/``predicted`` have shape (Q, n_points)."""
    rng = np.random.default_rng(seed)
    o, p = np.asarray(observed, float), np.asarray(predicted, float)
    est = slope_through_origin(o, p)
    reps = [slope_through_origin(o[idx], p[idx]) for idx in (rng.integers(0, len(o), len(o)) for _ in range(B))]
    lo, hi = np.quantile(reps, [(1 - level) / 2, 1 - (1 - level) / 2])
    return est, float(lo), float(hi)
