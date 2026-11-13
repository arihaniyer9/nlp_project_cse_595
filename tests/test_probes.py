import numpy as np

from tf.probes.fit import fit_all_layers, fit_probe, platt_calibrate, weighted_auroc


def _sim(n, d, rng, signal):
    X = rng.normal(size=(n, d))
    p = 1 / (1 + np.exp(-signal * X[:, 0]))
    k = rng.binomial(32, p)
    return X, k


def test_weighted_auroc_perfect_and_random():
    k = np.array([0, 0, 32, 32])
    assert weighted_auroc(np.array([0.1, 0.2, 0.8, 0.9]), k, 32) == 1.0
    assert weighted_auroc(np.zeros(4), k, 32) == 0.5


def test_probe_learns_signal_and_direction():
    rng = np.random.default_rng(0)
    X, k = _sim(600, 8, rng, 2.0)
    Xe, ke = _sim(400, 8, rng, 2.0)
    p = fit_probe(X, k, 32, c_grid=(0.01, 1.0), folds=3)
    assert weighted_auroc(p.decision_function(Xe), ke, 32) > 0.75
    assert abs(p.direction()[0]) > 0.9
    cal = platt_calibrate(p.decision_function(Xe), ke, 32)
    assert cal.predict_proba(p.decision_function(Xe)[:, None]).shape == (400, 2)


def test_fit_all_layers_picks_informative_layer():
    rng = np.random.default_rng(1)
    def make(n):
        H = rng.normal(size=(n, 3, 4))
        p = 1 / (1 + np.exp(-2 * H[:, 2, 0]))
        return H, rng.binomial(32, p)
    (Ht, kt), (Hd, kd), (He, ke) = make(300), make(200), make(200)
    res = fit_all_layers(Ht, kt, Hd, kd, He, ke, 32, c_grid=(0.1, 1.0), folds=3)
    assert res["best_layer"] == 2
