"""Combine per-run evaluation outputs into ``outputs/results.json`` and run H1-H4.

Per-run inputs (written by ``scripts/evaluate.py`` into ``outputs/<run_id>/eval/``):
    answer_probs.npy   (Q, 10)  a_q(t_i) on the eval grid
    forced_k.npy       (Q,)     correct counts out of K forced answers
    meta.json          {"K": 32, "condition": ..., "seed": ...}
    m_q.npy            (Q,)     optional, threshold-free answer-vs-abstain log-odds (Base)
and from ``scripts/fit_probes.py`` into ``outputs/<run_id>/probes/``:
    eval_scores.npy    (Q,)     best-dev-layer probe decision scores on eval questions

All conditions must use the same eval question order. Every CI comes from the two-level
paired bootstrap (seeds, then shared question resample).

Readout CIs: each bootstrap replicate refits the (naive) readout; the SIMEX correction from
the full-data fit (corrected - naive) is added to every replicate. Set
``simex_in_bootstrap=True`` to run SIMEX inside every replicate instead (slow).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logit

from tf import EVAL_THRESHOLDS, TRAIN_THRESHOLDS
from tf.eval import regret as R
from tf.eval.readout import ReadoutFit, fit_readout, flatten_pairs, recalibrated_answer_probs, simex_readout
from tf.labels import BetaPrior, posterior_logit_variance, posterior_mean
from tf.probes.fit import weighted_auroc
from tf.stats import hypotheses as H
from tf.stats.bootstrap import percentile_ci, resample_indices

T = np.asarray(EVAL_THRESHOLDS)


@dataclass
class RunEval:
    a: np.ndarray
    k: np.ndarray
    K: int
    probe_scores: np.ndarray | None = None
    m: np.ndarray | None = None

    @classmethod
    def load(cls, run_dir: str | Path) -> RunEval:
        d = Path(run_dir)
        meta = json.loads((d / "eval" / "meta.json").read_text())
        opt = lambda p: np.load(p) if p.exists() else None  # noqa: E731
        return cls(a=np.load(d / "eval" / "answer_probs.npy"), k=np.load(d / "eval" / "forced_k.npy"), K=int(meta["K"]),
                   probe_scores=opt(d / "probes" / "eval_scores.npy"), m=opt(d / "eval" / "m_q.npy"))


def _per_q(run: RunEval) -> dict[str, np.ndarray]:
    p_hat = run.k / run.K
    return {
        "regret": R.regret(p_hat, run.a),
        "miscalibration": R.debiased_miscalibration(p_hat, run.a, run.K),
        "inconsistency": R.inconsistency(run.a),
        "regret_interp": R.regional_regret(p_hat, run.a, "interpolation"),
        "regret_extrap": R.regional_regret(p_hat, run.a, "extrapolation"),
    }


def _readout(runs: list[RunEval], q_idx: np.ndarray, prior: BetaPrior) -> ReadoutFit:
    ts, zs, ys = [], [], []
    for r in runs:
        x = np.clip(posterior_mean(r.k[q_idx], r.K, prior), 1e-4, 1 - 1e-4)
        t, z, y, _ = flatten_pairs(r.a[q_idx], logit(x), T)
        ts.append(t)
        zs.append(z)
        ys.append(y)
    return fit_readout(np.concatenate(ts), np.concatenate(zs), np.concatenate(ys))


def _simex(runs: list[RunEval], q_idx: np.ndarray, prior: BetaPrior, n_rep: int, seed: int) -> ReadoutFit:
    ts, zs, ys, ss, gs = [], [], [], [], []
    for j, r in enumerate(runs):
        x = np.clip(posterior_mean(r.k[q_idx], r.K, prior), 1e-4, 1 - 1e-4)
        t, z, y, g = flatten_pairs(r.a[q_idx], logit(x), T)
        ts.append(t)
        zs.append(z)
        ys.append(y)
        ss.append(np.repeat(posterior_logit_variance(x, prior, r.K), len(T)))
        gs.append(g + j * len(q_idx))
    fit, _ = simex_readout(np.concatenate(ts), np.concatenate(zs), np.concatenate(ys), np.concatenate(ss), n_rep=n_rep, seed=seed, group=np.concatenate(gs))
    return fit


def _ci_dict(point: float, reps: list[float], level: float) -> dict[str, float]:
    lo, hi = percentile_ci(np.asarray(reps), level)
    return {"estimate": float(point), "ci_low": lo, "ci_high": hi}


def build_results(runs: dict[str, list[RunEval]], prior: BetaPrior, base_dev: RunEval | None = None, B: int = 2000, level: float = 0.9,
                  simex_reps: int = 50, simex_in_bootstrap: bool = False, seed: int = 0) -> dict:
    """Compute every reported quantity with two-level paired bootstrap CIs and H1-H4 outcomes."""
    conds = list(runs)
    nq = {r.a.shape[0] for rs in runs.values() for r in rs}
    if len(nq) != 1:
        raise ValueError(f"all runs must share the eval questions; got sizes {nq}")
    Q = nq.pop()
    all_q = np.arange(Q)
    per_q = {c: [_per_q(r) for r in rs] for c, rs in runs.items()}

    # Optional H3 recalibrated Base (fit on dev, applied to eval).
    recal_regret = None
    if "Base" in runs and base_dev is not None and base_dev.m is not None and runs["Base"][0].m is not None:
        t, _, y, _ = flatten_pairs(base_dev.a, base_dev.m, T)
        fit = fit_readout(t, np.repeat(base_dev.m, len(T)), y)
        base_eval = runs["Base"][0]
        recal_regret = R.regret(base_eval.k / base_eval.K, recalibrated_answer_probs(fit, base_eval.m, T))

    # Point estimates.
    point: dict[str, dict] = {}
    naive_full, simex_full = {}, {}
    for c in conds:
        point[c] = {k: float(np.mean([pq[k] for pq in per_q[c]])) for k in per_q[c][0]}
        naive_full[c] = _readout(runs[c], all_q, prior)
        simex_full[c] = _simex(runs[c], all_q, prior, simex_reps, seed)
        if runs[c][0].probe_scores is not None:
            point[c]["auroc"] = float(np.mean([weighted_auroc(r.probe_scores, r.k, r.K) for r in runs[c]]))

    rng = np.random.default_rng(seed)
    reps: dict[str, list[float]] = {}

    def add(name: str, v: float) -> None:
        reps.setdefault(name, []).append(float(v))

    n_seeds = {c: len(rs) for c, rs in runs.items()}
    for _ in range(B):
        s_idx, q_idx = resample_indices(n_seeds, Q, rng)
        vals: dict[str, dict[str, float]] = {}
        for c in conds:
            v: dict[str, float] = {}
            for key in per_q[c][0]:
                v[key] = float(np.mean([per_q[c][s][key][q_idx] for s in s_idx[c]]))
            sel = [runs[c][s] for s in s_idx[c]]
            if simex_in_bootstrap:
                f = _simex(sel, q_idx, prior, max(2, simex_reps // 5), seed)
                b, vv, w = f.b, f.v, f.w
            else:
                f = _readout(sel, q_idx, prior)
                b = f.b + simex_full[c].b - naive_full[c].b
                vv = f.v + simex_full[c].v - naive_full[c].v
                w = f.w + simex_full[c].w - naive_full[c].w
            v.update({"b": b, "v": vv, "w": w, "v_over_w": vv / w if w else np.nan})
            if all(r.probe_scores is not None for r in sel):
                v["auroc"] = float(np.mean([weighted_auroc(r.probe_scores[q_idx], r.k[q_idx], r.K) for r in sel]))
            vals[c] = v
            for key, x in v.items():
                add(f"{c}/{key}", x)
        if recal_regret is not None:
            add("Base-recal/regret", float(recal_regret[q_idx].mean()))
        # Paired differences for hypotheses.
        if {"RL", "RL+Target"} <= vals.keys():
            add("diff/regret_target_minus_rl", vals["RL+Target"]["regret"] - vals["RL"]["regret"])
            if "auroc" in vals["RL"] and "auroc" in vals["RL+Target"]:
                add("diff/auroc_target_minus_rl", vals["RL+Target"]["auroc"] - vals["RL"]["auroc"])
        if {"RL", "RL+Target", "RL+Bonus"} <= vals.keys():
            add("diff/closer_to_one", abs(vals["RL+Bonus"]["v_over_w"] - 1) - abs(vals["RL+Target"]["v_over_w"] - 1))
            add("diff/b_bonus_minus_rl", vals["RL+Bonus"]["b"] - vals["RL"]["b"])
        if {"Base", "RL+Target"} <= vals.keys():
            add("diff/regret_base_minus_target", vals["Base"]["regret"] - vals["RL+Target"]["regret"])
            if recal_regret is not None:
                add("diff/score_recal_minus_target", -float(recal_regret[q_idx].mean()) + vals["RL+Target"]["regret"])
            if "Conf" in vals:
                red_t = vals["Base"]["regret"] - vals["RL+Target"]["regret"]
                red_c = vals["Base"]["regret"] - vals["Conf"]["regret"]
                add("diff/conf_minus_half_target_reduction", red_c - 0.5 * red_t)

    ci = {k: percentile_ci(np.asarray(v), level) for k, v in reps.items()}
    results: dict = {"thresholds": T.tolist(), "train_thresholds": list(TRAIN_THRESHOLDS), "n_questions": Q, "B": B, "level": level, "conditions": {}, "differences": {}, "hypotheses": []}
    for c in conds:
        a_mean = np.mean([r.a for r in runs[c]], axis=0)
        ar_reps = []
        rng2 = np.random.default_rng(seed + 1)
        for _ in range(min(B, 500)):
            s_idx, q_idx = resample_indices(n_seeds, Q, rng2)
            ar_reps.append(np.mean([runs[c][s].a[q_idx] for s in s_idx[c]], axis=(0, 1)))
        ar_reps = np.asarray(ar_reps)
        entry = {
            "n_seeds": n_seeds[c],
            "answer_rate": {"mean": a_mean.mean(axis=0).tolist(), "ci_low": np.quantile(ar_reps, (1 - level) / 2, axis=0).tolist(),
                            "ci_high": np.quantile(ar_reps, 1 - (1 - level) / 2, axis=0).tolist()},
            "readout": {k: _ci_dict(getattr(simex_full[c], k) if k != "v_over_w" else simex_full[c].v_over_w, reps[f"{c}/{k}"], level) for k in ("b", "v", "w", "v_over_w")},
            "readout_naive": naive_full[c].to_dict(),
        }
        for key in per_q[c][0]:
            entry[key] = _ci_dict(point[c][key], reps[f"{c}/{key}"], level)
        if "auroc" in point[c] and f"{c}/auroc" in reps:
            entry["auroc"] = _ci_dict(point[c]["auroc"], reps[f"{c}/auroc"], level)
        results["conditions"][c] = entry
    if recal_regret is not None:
        results["conditions"]["Base-recal"] = {"regret": _ci_dict(float(recal_regret.mean()), reps["Base-recal/regret"], level)}
    for k, v in ci.items():
        if k.startswith("diff/"):
            results["differences"][k[5:]] = {"estimate": float(np.mean(reps[k])), "ci_low": v[0], "ci_high": v[1]}

    d = {k[5:]: v for k, v in ci.items() if k.startswith("diff/")}
    if "regret_target_minus_rl" in d and "auroc_target_minus_rl" in d:
        results["hypotheses"].append(H.h1(d["regret_target_minus_rl"], d["auroc_target_minus_rl"]).to_dict())
    if "closer_to_one" in d:
        results["hypotheses"].append(H.h2(d["closer_to_one"], d["b_bonus_minus_rl"], ci.get("RL+Target/v_over_w"), ci.get("RL+Bonus/v_over_w")).to_dict())
    if "regret_base_minus_target" in d and "score_recal_minus_target" in d:
        results["hypotheses"].append(H.h3(d["regret_base_minus_target"], d["score_recal_minus_target"]).to_dict())
    if "regret_base_minus_target" in d and "conf_minus_half_target_reduction" in d:
        results["hypotheses"].append(H.h4(d["regret_base_minus_target"], d["conf_minus_half_target_reduction"]).to_dict())
    return results
