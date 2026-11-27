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


def _with_r4_extras(rng, run, p, acc=0.6):
    """Add dev probe scores (for Platt calibration) and a utility summary to a synthetic run."""
    run.dev_scores = logit(np.clip(p, 0.02, 0.98)) + rng.normal(0, 1.0, len(p))
    run.k_dev = rng.binomial(run.K, p)
    run.utility = {"t": list(T), "answer_rate": [0.5] * 10, "acc_when_answering": [acc] * 10, "score": [0.1] * 10,
                   "normalized_score": [0.05] * 10, "graded_by": "alias+judge"}
    return run


def test_r4_extras_secondary_readout_heldout_nll_utility():
    rng = np.random.default_rng(5)
    p = rng.beta(1.2, 1.5, 200)
    runs = {"Base": [_with_r4_extras(rng, _run(rng, p, 0.8, 0.5, 0.5), p)],
            "RL+Target": [_with_r4_extras(rng, _run(rng, p, 0.0, 4.0, 4.0), p, acc=a) for a in (0.6, 0.7)]}
    res = build_results(runs, BetaPrior(1.2, 1.5), B=30, simex_reps=2)
    for c in ("Base", "RL+Target"):
        e = res["conditions"][c]
        # Held-out NLL is finite and no better than the in-sample fit by a wide margin.
        assert np.isfinite(e["readout_heldout_nll"]) and e["readout_heldout_nll"] >= e["readout_naive"]["nll"] - 1e-3
        sec = e["readout_secondary"]
        assert sec["w"]["ci_low"] <= sec["w"]["ci_high"] and np.isfinite(sec["heldout_nll"])
        assert sec["w"]["estimate"] > 0  # answers more when the probe says it is more likely right
    u = res["conditions"]["RL+Target"]["utility"]
    assert np.allclose(u["acc_when_answering"], 0.65) and len(u["per_seed"]) == 2 and u["graded_by"] == ["alias+judge"]


def test_missing_probe_dev_or_utility_skips_extras():
    rng = np.random.default_rng(6)
    p = rng.beta(1.2, 1.5, 120)
    res = build_results({"Base": [_run(rng, p, 0.8, 0.5, 0.5)]}, BetaPrior(1.2, 1.5), B=10, simex_reps=2)
    e = res["conditions"]["Base"]
    assert "readout_secondary" not in e and "utility" not in e and np.isfinite(e["readout_heldout_nll"])


def test_run_eval_load_eval_and_dev(tmp_path):
    import json

    rng = np.random.default_rng(7)
    p = rng.beta(1.2, 1.5, 50)
    r = _run(rng, p, 0.8, 0.5, 0.5)
    for sub in ("eval", "eval_dev"):
        e = tmp_path / sub
        e.mkdir()
        np.save(e / "answer_probs.npy", r.a)
        np.save(e / "forced_k.npy", r.k)
        (e / "meta.json").write_text(json.dumps({"K": 32}))
    (tmp_path / "probes").mkdir()
    np.save(tmp_path / "probes" / "eval_scores.npy", r.probe_scores)
    np.save(tmp_path / "probes" / "dev_scores.npy", r.probe_scores + 1)
    (tmp_path / "eval" / "utility.json").write_text(json.dumps({"t": list(T), "answer_rate": [0.5] * 10}))
    ev = RunEval.load(tmp_path)
    assert ev.utility is not None and ev.k_dev is not None and ev.probe_logit() is not None
    dv = RunEval.load(tmp_path, "dev")
    assert np.allclose(dv.probe_scores, r.probe_scores + 1) and dv.probe_logit() is None and dv.utility is None
