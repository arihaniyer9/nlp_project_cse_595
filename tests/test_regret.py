import numpy as np
import pytest

from tf import EVAL_DELTA, EVAL_THRESHOLDS
from tf.eval import regret as R

GRID = np.asarray(EVAL_THRESHOLDS)


def test_grid_is_frozen():
    assert len(GRID) == 10
    assert np.allclose(np.diff(GRID), 0.1)
    assert not set(np.round(GRID, 2)) & {0.2, 0.4, 0.6, 0.8}


def test_identity_holds_for_random_policies():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 5000)
    a = rng.uniform(0, 1, (5000, 10))
    d = R.decompose(p, a)
    rhs = d.miscalibration + d.inconsistency + d.grid_error
    assert np.max(np.abs(d.regret - rhs)) < 1e-12


def test_inconsistency_nonnegative():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 1, (20000, 10))
    assert R.inconsistency(a).min() >= -1e-15
    # also for 0/1 policies of any shape
    b = rng.integers(0, 2, (5000, 10)).astype(float)
    assert R.inconsistency(b).min() >= -1e-15


@pytest.mark.parametrize("m", range(11))
def test_inconsistency_zero_for_step_policies(m):
    a = np.zeros(10)
    a[:m] = 1.0
    assert abs(R.inconsistency(a)) < 1e-12


def test_grid_error_bounds():
    p = np.linspace(0, 1, 100001)
    eps = R.grid_error(p)
    assert eps.max() <= 1e-15
    assert eps.min() >= -EVAL_DELTA**2 / 8 - 1e-15
    assert np.isclose(eps.min(), -EVAL_DELTA**2 / 8, atol=1e-8)


def test_optimal_policy_has_zero_regret():
    p = np.random.default_rng(2).uniform(0, 1, 1000)
    assert np.allclose(R.regret(p, R.optimal_policy(p)), 0.0, atol=1e-15)


def test_regret_nonnegative_and_worst_case():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 1000)
    a = rng.uniform(0, 1, (1000, 10))
    assert R.regret(p, a).min() >= -1e-15
    anti = 1 - R.optimal_policy(p)
    assert np.all(R.regret(p, anti) >= R.regret(p, a) - 1e-12)


def test_debiased_miscalibration_unbiased():
    rng = np.random.default_rng(4)
    K, p = 32, 0.3
    a = np.tile(R.optimal_policy(0.6), (200000, 1))  # c = 0.6
    p_hat = rng.binomial(K, p, size=200000) / K
    est = R.debiased_miscalibration(p_hat, a, K).mean()
    assert abs(est - 0.5 * (0.6 - p) ** 2) < 2e-3


def test_regional_regret_sums_to_full():
    rng = np.random.default_rng(5)
    p = rng.uniform(0, 1, 100)
    a = rng.uniform(0, 1, (100, 10))
    full = R.regret(p, a)
    parts = R.regional_regret(p, a, "interpolation") + R.regional_regret(p, a, "extrapolation")
    assert np.allclose(full, parts)
    assert R.region_mask("extrapolation").sum() == 4
