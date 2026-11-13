import numpy as np

from tf.stats.bootstrap import bootstrap_means, percentile_ci, summarize, two_level_bootstrap


def test_ci_coverage_sanity():
    """Percentile CI of the grand mean should cover the true mean roughly 90% of the time."""
    rng = np.random.default_rng(0)
    true_mu, hits, sims = 0.3, 0, 120
    for s in range(sims):
        seed_eff = rng.normal(0, 0.02, size=(3, 1))
        q_eff = rng.normal(0, 0.2, size=(1, 300))
        data = true_mu + seed_eff + q_eff + rng.normal(0, 0.05, size=(3, 300))
        reps = bootstrap_means({"A": data}, B=300, seed=s)["A"]
        lo, hi = percentile_ci(reps, 0.9)
        hits += lo <= true_mu <= hi
    cov = hits / sims
    assert 0.75 <= cov <= 0.99, cov


def test_pairing_preserved():
    """Identical per-question values in two single-seed conditions give exactly zero differences."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1, 200))
    reps = bootstrap_means({"A": x, "B": x.copy()}, B=200, differences=[("A", "B")])
    assert np.all(reps["A-B"] == 0.0)
    # And the paired difference CI is much narrower than an unpaired one would be.
    y = x + 0.01 + rng.normal(0, 0.001, size=x.shape)
    reps = bootstrap_means({"A": x, "B": y}, B=500, differences=[("B", "A")])
    lo, hi = percentile_ci(reps["B-A"])
    assert 0.0 < lo < 0.01 < hi < 0.02


def test_seed_resampling_per_condition():
    calls = []

    def stat(s_idx, q_idx):
        calls.append((s_idx, q_idx))
        return {"x": 0.0}

    two_level_bootstrap(stat, {"A": 3, "B": 1}, 10, B=5, seed=0)
    for s_idx, q_idx in calls:
        assert len(s_idx["A"]) == 3 and set(s_idx["B"]) == {0}
        assert len(q_idx) == 10 and q_idx.max() < 10


def test_summarize_and_determinism():
    x = np.random.default_rng(2).normal(size=(2, 50))
    r1 = bootstrap_means({"A": x}, B=100, seed=7)
    r2 = bootstrap_means({"A": x}, B=100, seed=7)
    assert np.array_equal(r1["A"], r2["A"])
    s = summarize(r1, point={"A": float(x.mean())})
    assert s["A"]["ci_low"] <= s["A"]["estimate"] <= s["A"]["ci_high"]
