"""Base readout with a bootstrap CI over questions (Gate G1 criterion 3: v has a 90% CI above 0).

Inputs for one candidate on dev: answer probabilities a_q(t_i) (Q, 10), forced-answer correct
counts k_q out of K, and the candidate's beta-binomial prior. The covariate is
logit x_q with x_q = (alpha + k_q) / (alpha + beta + K).

The point estimate is the SIMEX-corrected fit (PREREGISTRATION.md section 15). CIs follow
the same convention as ``tf.eval.aggregate``: each bootstrap replicate resamples questions,
refits the naive readout, and adds the full-data SIMEX correction (corrected - naive). The
naive fit's own percentile CI is also reported.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logit

from tf import EVAL_THRESHOLDS
from tf.eval.readout import fit_readout, flatten_pairs, simex_readout
from tf.labels import BetaPrior, posterior_logit_variance, posterior_mean
from tf.stats.bootstrap import percentile_ci

T = np.asarray(EVAL_THRESHOLDS)
COEFS = ("b", "v", "w", "v_over_w")


def _covariates(k: np.ndarray, K: int, prior: BetaPrior) -> tuple[np.ndarray, np.ndarray]:
    x = np.clip(posterior_mean(k, K, prior), 1e-4, 1 - 1e-4)
    return logit(x), posterior_logit_variance(x, prior, K)


def _coefs(f) -> dict[str, float]:
    return {"b": f.b, "v": f.v, "w": f.w, "v_over_w": f.v_over_w}


def base_readout_ci(a: np.ndarray, k: np.ndarray, K: int, prior: BetaPrior, B: int = 2000, simex_reps: int = 50,
                    level: float = 0.9, seed: int = 0) -> dict:
    """Readout coefficients with percentile CIs from a question-level bootstrap.

    Returns a dict with "simex" and "naive" entries, each mapping b, v, w, v_over_w to
    {"estimate", "ci_low", "ci_high"}, plus "n_questions", "B", and "level".
    """
    a = np.asarray(a, dtype=float)
    k = np.asarray(k)
    Q = a.shape[0]
    z, s2 = _covariates(k, K, prior)
    t, zz, y, g = flatten_pairs(a, z, T)
    naive = fit_readout(t, zz, y)
    simex, _ = simex_readout(t, zz, y, np.repeat(s2, len(T)), n_rep=simex_reps, seed=seed, group=g)
    shift = {c: _coefs(simex)[c] - _coefs(naive)[c] for c in ("b", "v", "w")}

    rng = np.random.default_rng(seed)
    reps_naive: dict[str, list[float]] = {c: [] for c in COEFS}
    reps_simex: dict[str, list[float]] = {c: [] for c in COEFS}
    for _ in range(B):
        idx = rng.integers(0, Q, Q)
        tb, zb, yb, _ = flatten_pairs(a[idx], z[idx], T)
        f = _coefs(fit_readout(tb, zb, yb))
        for c in COEFS:
            reps_naive[c].append(f[c])
        corrected = {c: f[c] + shift[c] for c in ("b", "v", "w")}
        corrected["v_over_w"] = corrected["v"] / corrected["w"] if corrected["w"] else float("nan")
        for c in COEFS:
            reps_simex[c].append(corrected[c])

    def summarize(point: dict[str, float], reps: dict[str, list[float]]) -> dict[str, dict[str, float]]:
        out = {}
        for c in COEFS:
            lo, hi = percentile_ci(np.asarray(reps[c]), level)
            out[c] = {"estimate": float(point[c]), "ci_low": lo, "ci_high": hi}
        return out

    return {"simex": summarize(_coefs(simex), reps_simex), "naive": summarize(_coefs(naive), reps_naive),
            "n_questions": int(Q), "B": int(B), "level": level, "nll_naive": naive.nll}
