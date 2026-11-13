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
    hyps = {h["hypothesis"]: h["outcome"] for h in res["hypotheses"]}
    assert set(hyps) == {"H1", "H2", "H3"}
    # RL+Target is a near-perfect follower here, so it must have lower regret than RL.
    d = res["differences"]["regret_target_minus_rl"]
    assert d["ci_high"] < 0
    rt = res["conditions"]["RL+Target"]["readout"]["v_over_w"]
    assert rt["ci_low"] <= rt["estimate"] <= rt["ci_high"]
    assert len(res["conditions"]["RL"]["answer_rate"]["mean"]) == 10
