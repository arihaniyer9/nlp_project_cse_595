import numpy as np

from tf import EVAL_THRESHOLDS
from tf.probes.fit import fit_probe, platt_calibrate, weighted_auroc


def _sim(n, rng, signal=1.5, d=6):
    x = rng.normal(size=(n, d))
    p = 1 / (1 + np.exp(-signal * x[:, 0]))
    return x, rng.binomial(32, p)


def test_platt_is_monotone_and_calibrated_on_dev():
    rng = np.random.default_rng(0)
    xt, kt = _sim(800, rng)
    xd, kd = _sim(600, rng)
    probe = fit_probe(xt, kt, 32, c_grid=(0.1, 1.0), folds=3)
    s = probe.decision_function(xd)
    cal = platt_calibrate(s, kd, 32)
    p = cal.predict_proba(s[:, None])[:, 1]
    order = np.argsort(s)
    assert np.all(np.diff(p[order]) >= -1e-12)  # more confident score never lowers p(correct)
    assert abs(p.mean() - kd.mean() / 32) < 0.02  # calibrated on average on the data it was fit on
    assert weighted_auroc(p, kd, 32) == weighted_auroc(s, kd, 32)  # platt scaling keeps the ranking


def test_taps_policy_is_a_nonincreasing_step_function_of_t():
    # the selector's rule: answer iff calibrated p(correct) >= t
    p_correct = np.array([0.04, 0.3, 0.55, 0.9])
    a = (p_correct[:, None] >= np.asarray(EVAL_THRESHOLDS)[None, :]).astype(float)
    assert set(np.unique(a)) <= {0.0, 1.0}
    assert np.all(np.diff(a, axis=1) <= 0)  # raising t can only turn answers into abstentions
    assert a[3].sum() == 9 and a[0].sum() == 0  # 0.9 clears every grid threshold up to 0.85, 0.04 clears none
