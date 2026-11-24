import numpy as np
from scipy.special import expit, logit

from tf import EVAL_THRESHOLDS
from tf.eval.aggregate import RunEval, build_results
from tf.labels import BetaPrior

T = np.asarray(EVAL_THRESHOLDS)


def _run(rng, p, b, v, w, K=32, scores_noise=1.0):
    a = 1 - expit(b + v * logit(T)[None, :] - w * logit(np.clip(p, 0.02, 0.98))[:, None])
    k = rng.binomial(K, p)
    return RunEval(a=a, k=k, K=K, probe_scores=logit(np.clip(p, 0.02, 0.98)) + rng.normal(0, scores_noise, len(p)),
                   m=2.0 * logit(np.clip(p, 0.02, 0.98)) + 0.5)


def test_build_results_end_to_end():
    rng = np.random.default_rng(0)
    p = rng.beta(1.2, 1.5, 300)
    runs = {
        "Base": [_run(rng, p, 0.8, 0.5, 0.5)],
        "RL": [_run(rng, p, 0.0, 1.5, 1.0) for _ in range(2)],
        "RL+Target": [_run(rng, p, 0.0, 4.0, 4.0) for _ in range(2)],
        "RL+Bonus": [_run(rng, p, -1.0, 1.5, 1.0) for _ in range(2)],
    }
    dev = _run(rng, p, 0.8, 0.5, 0.5)
    res = build_results(runs, BetaPrior(1.2, 1.5), base_dev=dev, B=60, simex_reps=3)
    assert set(res["conditions"]) == {"Base", "RL", "RL+Target", "RL+Bonus", "Base-recal"}
    hyps = {h["hypothesis"]: h for h in res["hypotheses"]}
    assert list(hyps) == ["H1", "H2", "H3", "H4"]
    # No Conf run: H4 is reported as not testable and names what is missing.
    assert hyps["H4"]["outcome"] == "not testable" and "Conf" in hyps["H4"]["reason"]
    assert all(h["outcome"] != "not testable" or "missing" not in h["reason"] for k, h in hyps.items() if k != "H4")
    # RL+Target is a near-perfect follower here, so it must have lower regret than RL.
    d = res["differences"]["regret_target_minus_rl"]
    assert d["ci_high"] < 0
    rt = res["conditions"]["RL+Target"]["readout"]["v_over_w"]
    assert rt["ci_low"] <= rt["estimate"] <= rt["ci_high"]
    assert len(res["conditions"]["RL"]["answer_rate"]["mean"]) == 10


def _runs(rng, p, n_seeds=2):
    return {
        "Base": [_run(rng, p, 0.8, 0.5, 0.5)],
        "RL": [_run(rng, p, 0.0, 1.5, 1.0) for _ in range(n_seeds)],
        "RL+Target": [_run(rng, p, 0.0, 4.0, 4.0) for _ in range(n_seeds)],
        "RL+Bonus": [_run(rng, p, -1.0, 1.5, 1.0) for _ in range(n_seeds)],
        "Conf": [_run(rng, p, 0.3, 1.0, 1.0)],
    }


def test_difference_estimates_use_full_data():
    """A difference's estimate is the full-data value, matching the per-condition estimates."""
    rng = np.random.default_rng(1)
    p = rng.beta(1.2, 1.5, 200)
    res = build_results(_runs(rng, p), BetaPrior(1.2, 1.5), base_dev=_run(rng, p, 0.8, 0.5, 0.5), B=40, simex_reps=3)
    c, d = res["conditions"], res["differences"]
    assert np.isclose(d["regret_target_minus_rl"]["estimate"], c["RL+Target"]["regret"]["estimate"] - c["RL"]["regret"]["estimate"])
    assert np.isclose(d["regret_base_minus_target"]["estimate"], c["Base"]["regret"]["estimate"] - c["RL+Target"]["regret"]["estimate"])
    assert np.isclose(d["b_bonus_minus_rl"]["estimate"], c["RL+Bonus"]["readout"]["b"]["estimate"] - c["RL"]["readout"]["b"]["estimate"])
    assert np.isclose(d["auroc_target_minus_rl"]["estimate"], c["RL+Target"]["auroc"]["estimate"] - c["RL"]["auroc"]["estimate"])
    assert np.isclose(d["auroc_target_minus_base"]["estimate"], c["RL+Target"]["auroc"]["estimate"] - c["Base"]["auroc"]["estimate"])
    assert d["auroc_target_minus_base"]["ci_low"] <= d["auroc_target_minus_base"]["ci_high"]
    # With Conf present, all four hypotheses are computed.
    assert all("missing" not in h["reason"] for h in res["hypotheses"])


def test_missing_inputs_are_reported_not_dropped():
    rng = np.random.default_rng(2)
    p = rng.beta(1.2, 1.5, 150)
    runs = _runs(rng, p)
    runs["RL"][1].probe_scores = None  # one RL seed without probe scores
    del runs["RL+Bonus"]
    res = build_results(runs, BetaPrior(1.2, 1.5), base_dev=None, B=20, simex_reps=2)
    hyps = {h["hypothesis"]: h for h in res["hypotheses"]}
    assert list(hyps) == ["H1", "H2", "H3", "H4"]
    assert hyps["H1"]["outcome"] == "not testable" and "eval_scores" in hyps["H1"]["reason"]
    assert hyps["H2"]["outcome"] == "not testable" and "RL+Bonus" in hyps["H2"]["reason"]
    assert hyps["H3"]["outcome"] == "not testable" and "m_q" in hyps["H3"]["reason"]
    assert "missing" not in hyps["H4"]["reason"]  # Base, RL+Target and Conf are present
    assert "auroc" not in res["conditions"]["RL"]  # partial probe scores: no AUROC rather than one from a subset


def test_two_seed_resamples():
    """With 2 seeds, resampled seed sets are {0,0}, {0,1}, {1,1}; the CI still covers the estimate."""
    from tf.stats.bootstrap import resample_indices
    rng = np.random.default_rng(0)
    seen = {tuple(sorted(resample_indices({"RL": 2}, 5, rng)[0]["RL"])) for _ in range(200)}
    assert seen == {(0, 0), (0, 1), (1, 1)}
    p = np.random.default_rng(3).beta(1.2, 1.5, 200)
    res = build_results(_runs(np.random.default_rng(4), p, n_seeds=2), BetaPrior(1.2, 1.5), B=60, simex_reps=2)
    for c in ("RL", "RL+Target", "RL+Bonus"):
        r = res["conditions"][c]["regret"]
        assert res["conditions"][c]["n_seeds"] == 2 and r["ci_low"] <= r["estimate"] <= r["ci_high"]
