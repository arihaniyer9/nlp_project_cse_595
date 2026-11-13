import numpy as np

from tf.train.calibrate_delta import DeltaCalibrator, bce_decision_grad, bonus_decision_grad


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def test_bce_grad_matches_finite_difference():
    rng = np.random.default_rng(0)
    lg = rng.normal(size=6)
    y = rng.integers(0, 2, 6)
    lam = 0.7

    def loss(lg):
        p_abs = _sigmoid(lg)
        return lam * np.mean(-(y * np.log(1 - p_abs) + (1 - y) * np.log(p_abs)))

    eps = 1e-6
    fd = np.array([(loss(lg + eps * np.eye(6)[i]) - loss(lg - eps * np.eye(6)[i])) / (2 * eps) for i in range(6)])
    assert np.allclose(bce_decision_grad(_sigmoid(lg), y, lam), fd, atol=1e-7)


def test_bonus_grad_matches_finite_difference():
    rng = np.random.default_rng(1)
    P, G, Z, delta = 5, 8, 32 * 40.0, 0.2
    lg = rng.normal(size=P)
    ab = rng.random((P, G)) < 0.4
    y = rng.integers(0, 2, P)
    match = (~ab).astype(int) == y[:, None]
    b = np.where(match, delta, -delta)
    adv = b - b.mean(axis=1, keepdims=True)

    def loss(lg):
        p = _sigmoid(lg)[:, None]
        logpi = np.where(ab, np.log(p), np.log(1 - p))  # answer token: log(1-p) + const
        return -(adv * logpi).sum() / Z

    eps = 1e-6
    fd = np.array([(loss(lg + eps * np.eye(P)[i]) - loss(lg - eps * np.eye(P)[i])) / (2 * eps) for i in range(P)])
    assert np.allclose(bonus_decision_grad(_sigmoid(lg), ab, y, delta, Z), fd, atol=1e-8)


def test_calibrated_delta_equalizes_magnitudes(tmp_path):
    rng = np.random.default_rng(2)
    cal = DeltaCalibrator(lam=0.3, delta0=0.1)
    for step in range(30):
        p = rng.uniform(0.1, 0.9, 16)
        ab = rng.random((16, 8)) < p[:, None]
        y = rng.integers(0, 2, 16)
        cal.update(step, p, ab, y, 32 * 128.0)
    d = cal.delta()
    assert d > 0
    ratio = np.mean(cal.bonus_abs) * d / cal.delta0
    assert np.isclose(ratio, np.mean(cal.bce_abs))
    res = cal.save(tmp_path / "delta.json")
    assert res["steps"] == 30 and len(res["cosines"]) == 3
