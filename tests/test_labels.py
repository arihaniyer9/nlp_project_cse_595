import numpy as np

from tf.labels import BetaPrior, decision_label, fit_beta_binomial, posterior_logit_variance, posterior_mean


def test_parameter_recovery():
    rng = np.random.default_rng(0)
    a, b, n = 1.5, 2.5, 8
    p = rng.beta(a, b, 20000)
    k = rng.binomial(n, p)
    prior = fit_beta_binomial(k, n)
    assert abs(prior.alpha - a) / a < 0.1
    assert abs(prior.beta - b) / b < 0.1
    assert abs(prior.mean - a / (a + b)) < 0.01


def test_posterior_mean_and_label():
    prior = BetaPrior(1.0, 1.0)
    assert np.isclose(posterior_mean(8, 8, prior), 0.9)
    assert np.isclose(posterior_mean(0, 8, prior), 0.1)
    pb = posterior_mean(np.array([0, 4, 8]), 8, prior)
    assert decision_label(pb, 0.5).tolist() == [0, 0, 1]  # 0.5 is not > 0.5
    assert decision_label(pb, 0.4).tolist() == [0, 1, 1]


def test_logit_variance_positive_and_shrinks_with_n():
    prior = BetaPrior(2.0, 2.0)
    x = np.array([0.2, 0.5, 0.8])
    v8, v32 = posterior_logit_variance(x, prior, 8), posterior_logit_variance(x, prior, 32)
    assert np.all(v8 > v32) and np.all(v32 > 0)
