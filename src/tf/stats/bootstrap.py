"""Two-level paired bootstrap over seeds and evaluation questions.

Each replicate (B = 2,000 by default):
  1. for each condition, resample its seeds with replacement;
  2. resample evaluation questions with replacement, using the *same* question indices
     for every condition, so between-condition comparisons are paired.

CIs are 90% percentile intervals (one-sided 5% tests at each end).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

DEFAULT_B = 2000
DEFAULT_LEVEL = 0.90


def resample_indices(
    n_seeds: Mapping[str, int], n_questions: int, rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Draw one replicate: per-condition seed indices and shared question indices."""
    seed_idx = {c: rng.integers(0, s, size=s) for c, s in n_seeds.items()}
    q_idx = rng.integers(0, n_questions, size=n_questions)
    return seed_idx, q_idx


def two_level_bootstrap(
    stat_fn: Callable[[dict[str, np.ndarray], np.ndarray], Mapping[str, float]],
    n_seeds: Mapping[str, int],
    n_questions: int,
    B: int = DEFAULT_B,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Generic two-level bootstrap.

    Args:
        stat_fn: maps (seed_idx per condition, shared question idx) to a dict of named
            statistics. Statistics that compare conditions (differences) should be computed
            inside ``stat_fn`` so that each replicate's pairing is used.
        n_seeds: number of seeds per condition.
        n_questions: number of evaluation questions (shared across conditions).
        B: number of replicates.
        seed: RNG seed.

    Returns:
        Dict mapping statistic name to an array of B replicate values.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {}
    for _ in range(B):
        s_idx, q_idx = resample_indices(n_seeds, n_questions, rng)
        for k, v in stat_fn(s_idx, q_idx).items():
            out.setdefault(k, []).append(float(v))
    return {k: np.asarray(v) for k, v in out.items()}


def bootstrap_means(
    data: Mapping[str, np.ndarray],
    B: int = DEFAULT_B,
    seed: int = 0,
    differences: list[tuple[str, str]] | None = None,
) -> dict[str, np.ndarray]:
    """Bootstrap the grand mean of per-(seed, question) metrics for each condition.

    Args:
        data: condition -> array of shape (n_seeds, n_questions). Question columns must be
            aligned across conditions.
        differences: optional list of (a, b) pairs; adds replicate arrays "a-b".

    Returns:
        Dict of replicate arrays for each condition (and each requested difference).
    """
    arrays = {c: np.atleast_2d(np.asarray(x, dtype=float)) for c, x in data.items()}
    nq = {x.shape[1] for x in arrays.values()}
    if len(nq) != 1:
        raise ValueError(f"all conditions must have the same number of questions, got {nq}")
    n_questions = nq.pop()
    n_seeds = {c: x.shape[0] for c, x in arrays.items()}

    def stat(s_idx: dict[str, np.ndarray], q_idx: np.ndarray) -> dict[str, float]:
        m = {c: float(arrays[c][np.ix_(s_idx[c], q_idx)].mean()) for c in arrays}
        for a, b in differences or []:
            m[f"{a}-{b}"] = m[a] - m[b]
        return m

    return two_level_bootstrap(stat, n_seeds, n_questions, B=B, seed=seed)


def percentile_ci(replicates: np.ndarray, level: float = DEFAULT_LEVEL) -> tuple[float, float]:
    """Percentile confidence interval."""
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(np.asarray(replicates, dtype=float), [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def summarize(replicates: Mapping[str, np.ndarray], point: Mapping[str, float] | None = None, level: float = DEFAULT_LEVEL) -> dict[str, dict[str, float]]:
    """Point estimate (if given, else replicate mean) and CI for each statistic."""
    res = {}
    for k, r in replicates.items():
        lo, hi = percentile_ci(r, level)
        est = float(point[k]) if point is not None and k in point else float(np.mean(r))
        res[k] = {"estimate": est, "ci_low": lo, "ci_high": hi}
    return res
