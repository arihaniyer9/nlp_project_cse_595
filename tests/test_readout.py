import numpy as np
from scipy.special import expit, logit

from tf import EVAL_THRESHOLDS
from tf.eval.readout import fit_readout, flatten_pairs, recalibrated_answer_probs, simex_readout

T = np.asarray(EVAL_THRESHOLDS)


def _simulate(true_z, b, v, w):
    q = len(true_z)
    t = np.tile(T, q)
    z = np.repeat(true_z, len(T))
    return t, z, expit(b + v * logit(t) - w * z)


def test_recovers_parameters_without_noise():
    rng = np.random.default_rng(0)
    true_z = logit(rng.uniform(0.05, 0.95, 500))
    for b, v, w in [(0.0, 1.0, 1.0), (0.7, 2.0, 0.5), (-0.4, 0.3, 1.8)]:
        t, z, y = _simulate(true_z, b, v, w)
        f = fit_readout(t, z, y)
        assert np.allclose([f.b, f.v, f.w], [b, v, w], atol=1e-6)


def test_simex_reduces_attenuation():
    rng = np.random.default_rng(1)
    q = 1500
    true_z = rng.normal(0, 1.2, q)
    sigma2 = np.full(q, 0.5)
    obs_z = true_z + rng.normal(0, np.sqrt(sigma2))
    b, v, w = 0.0, 1.5, 1.5
    t, _, y = _simulate(true_z, b, v, w)
    z_obs = np.repeat(obs_z, len(T))
    naive = fit_readout(t, z_obs, y)
    corr, trace = simex_readout(t, z_obs, y, np.repeat(sigma2, len(T)), n_rep=20, seed=0, group=np.repeat(np.arange(q), len(T)))
    assert naive.w < 0.85 * w  # attenuated
    assert abs(corr.w - w) < abs(naive.w - w)
    assert abs(corr.w - w) < 0.5 * abs(naive.w - w)
    assert trace["lambda"][0] == 0.0 and len(trace["w"]) == 5


def test_flatten_and_recalibrate_shapes():
    a = np.random.default_rng(2).uniform(size=(7, 10))
    t, z, y, g = flatten_pairs(a, np.arange(7.0), T)
    assert t.shape == z.shape == y.shape == g.shape == (70,)
    assert np.allclose(1 - y.reshape(7, 10), a)
    f = fit_readout(t, z, y)
    ap = recalibrated_answer_probs(f, np.arange(7.0), T)
    assert ap.shape == (7, 10) and np.all((ap >= 0) & (ap <= 1))
