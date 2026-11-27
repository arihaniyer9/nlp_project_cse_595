"""Combine per-run evaluation outputs into ``outputs/results.json`` and run H1-H4.

Per-run inputs (written by ``scripts/evaluate.py`` into ``outputs/<run_id>/eval/``):
    answer_probs.npy   (Q, 10)  a_q(t_i) on the eval grid
    forced_k.npy       (Q,)     correct counts out of K forced answers
    meta.json          {"K": 32, "condition": ..., "seed": ...}
    m_q.npy            (Q,)     optional, threshold-free answer-vs-abstain log-odds (Base)
    utility.json                optional, sampled-response utility per t (judged by scripts/judge.py)
and from ``scripts/fit_probes.py`` into ``outputs/<run_id>/probes/``:
    eval_scores.npy    (Q,)     best-dev-layer probe decision scores on eval questions
    dev_scores.npy     (Q_dev,) the same probe on dev questions (with eval_dev/forced_k.npy: Platt
                                calibration for the secondary readout)

``split="dev"`` reads ``eval_dev/`` instead (dev regret for config selection, K6); probe AUROC then
uses dev_scores.npy and the secondary readout is skipped (its calibration needs dev).

Readout extras (PREREGISTRATION §15): held-out NLL from 5-fold question-level cross-fitting of the
naive readout, and a secondary readout with z_q = logit of the Platt-calibrated probe score (no
SIMEX: the probe score is not a binomial estimate).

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
from tf.eval.readout import ReadoutFit, fit_readout, flatten_pairs, heldout_nll, recalibrated_answer_probs, simex_readout
from tf.labels import BetaPrior, posterior_logit_variance, posterior_mean
from tf.probes.fit import platt_calibrate, weighted_auroc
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
    utility: dict | None = None
    dev_scores: np.ndarray | None = None  # probe scores on dev, for Platt calibration (secondary readout)
    k_dev: np.ndarray | None = None  # dev forced-answer counts, for the same calibration

    @classmethod
    def load(cls, run_dir: str | Path, split: str = "eval") -> RunEval:
        d = Path(run_dir)
        e = d / ("eval" if split == "eval" else f"eval_{split}")
        meta = json.loads((e / "meta.json").read_text())
        opt = lambda p: np.load(p) if p.exists() else None  # noqa: E731
        util = json.loads((e / "utility.json").read_text()) if (e / "utility.json").exists() else None
        if split == "eval":
            return cls(a=np.load(e / "answer_probs.npy"), k=np.load(e / "forced_k.npy"), K=int(meta["K"]),
                       probe_scores=opt(d / "probes" / "eval_scores.npy"), m=opt(e / "m_q.npy"), utility=util,
                       dev_scores=opt(d / "probes" / "dev_scores.npy"), k_dev=opt(d / "eval_dev" / "forced_k.npy"))
        return cls(a=np.load(e / "answer_probs.npy"), k=np.load(e / "forced_k.npy"), K=int(meta["K"]),
                   probe_scores=opt(d / "probes" / "dev_scores.npy"), m=opt(e / "m_q.npy"), utility=util)

    def probe_logit(self) -> np.ndarray | None:
        """logit of the Platt-calibrated probe P(correct) on these questions (secondary readout covariate)."""
        if self.probe_scores is None or self.dev_scores is None or self.k_dev is None:
            return None
        cal = platt_calibrate(self.dev_scores, self.k_dev, self.K)
        p = cal.predict_proba(np.asarray(self.probe_scores, float)[:, None])[:, 1]
        return logit(np.clip(p, 1e-4, 1 - 1e-4))


def _per_q(run: RunEval) -> dict[str, np.ndarray]:
    p_hat = run.k / run.K
    return {
        "regret": R.regret(p_hat, run.a),
        "miscalibration": R.debiased_miscalibration(p_hat, run.a, run.K),
        "inconsistency": R.inconsistency(run.a),
        "regret_interp": R.regional_regret(p_hat, run.a, "interpolation"),
        "regret_extrap": R.regional_regret(p_hat, run.a, "extrapolation"),
    }


def _pairs(runs: list[RunEval], zq: list[np.ndarray], q_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat (t, z, P(abstain)) over the given questions of every run; zq[j] is run j's covariate per question."""
    ts, zs, ys = [], [], []
    for r, z_all in zip(runs, zq):
        t, z, y, _ = flatten_pairs(r.a[q_idx], z_all[q_idx], T)
        ts.append(t)
        zs.append(z)
        ys.append(y)
    return np.concatenate(ts), np.concatenate(zs), np.concatenate(ys)


def _logit_x(runs: list[RunEval], prior: BetaPrior) -> list[np.ndarray]:
    return [logit(np.clip(posterior_mean(r.k, r.K, prior), 1e-4, 1 - 1e-4)) for r in runs]


def _readout(runs: list[RunEval], q_idx: np.ndarray, prior: BetaPrior) -> ReadoutFit:
    return fit_readout(*_pairs(runs, _logit_x(runs, prior), q_idx))


def _heldout_nll(runs: list[RunEval], zq: list[np.ndarray], Q: int, n_folds: int = 5, seed: int = 0) -> float:
    """Readout NLL on held-out questions: fit on 4/5 of the questions, score the rest, over 5 folds."""
    folds = np.array_split(np.random.default_rng(seed).permutation(Q), n_folds)
    nll_sum, n = 0.0, 0
    for test in folds:
        train = np.setdiff1d(np.arange(Q), test)
        f = fit_readout(*_pairs(runs, zq, train))
        t, z, y = _pairs(runs, zq, test)
        nll_sum += heldout_nll(f, t, z, y) * len(y)
        n += len(y)
    return nll_sum / n


def _utility(runs: list[RunEval]) -> dict | None:
    """Per-t utility averaged over seeds (descriptive, PREREGISTRATION §13), with each seed's values."""
    us = [r.utility for r in runs]
    if any(u is None for u in us):
        return None
    keys = ("answer_rate", "acc_when_answering", "score", "normalized_score")
    out: dict = {"t": us[0]["t"], "graded_by": sorted({u.get("graded_by", "alias") for u in us})}
    for k in keys:
        out[k] = np.nanmean(np.asarray([u[k] for u in us], dtype=float), axis=0).tolist()
    out["per_seed"] = [{k: u[k] for k in keys} for u in us]
    return out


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


# Paired differences used by H1-H4, and what each needs (reported when it is missing).
DIFF_NEEDS = {
    "regret_target_minus_rl": "RL and RL+Target runs",
    "auroc_target_minus_rl": "probes/eval_scores.npy for every RL and RL+Target run",
    "closer_to_one": "RL, RL+Target and RL+Bonus runs",
    "b_bonus_minus_rl": "RL, RL+Target and RL+Bonus runs",
    "auroc_target_minus_base": "probes/eval_scores.npy for Base and every RL+Target run",
    "regret_base_minus_target": "Base and RL+Target runs",
    "score_recal_minus_target": "recalibrated Base (Base m_q.npy and a Base dev dir with m_q.npy, --base-dev) and RL+Target runs",
    "conf_minus_half_target_reduction": "Base, RL+Target and Conf runs",
}
HYPOTHESIS_INPUTS = {
    "H1": ("regret_target_minus_rl", "auroc_target_minus_rl"),
    "H2": ("closer_to_one", "b_bonus_minus_rl"),
    "H3": ("regret_base_minus_target", "score_recal_minus_target"),
    "H4": ("regret_base_minus_target", "conf_minus_half_target_reduction"),
}


def _differences(vals: dict[str, dict[str, float]], recal_regret: float | None) -> dict[str, float]:
    """Paired differences for H1-H4 from per-condition values (one bootstrap replicate, or the full data)."""
    d: dict[str, float] = {}
    if {"RL", "RL+Target"} <= vals.keys():
        d["regret_target_minus_rl"] = vals["RL+Target"]["regret"] - vals["RL"]["regret"]
        if "auroc" in vals["RL"] and "auroc" in vals["RL+Target"]:
            d["auroc_target_minus_rl"] = vals["RL+Target"]["auroc"] - vals["RL"]["auroc"]
    if {"RL", "RL+Target", "RL+Bonus"} <= vals.keys():
        d["closer_to_one"] = abs(vals["RL+Bonus"]["v_over_w"] - 1) - abs(vals["RL+Target"]["v_over_w"] - 1)
        d["b_bonus_minus_rl"] = vals["RL+Bonus"]["b"] - vals["RL"]["b"]
    if {"Base", "RL+Target"} <= vals.keys():
        d["regret_base_minus_target"] = vals["Base"]["regret"] - vals["RL+Target"]["regret"]
        if "auroc" in vals["Base"] and "auroc" in vals["RL+Target"]:
            d["auroc_target_minus_base"] = vals["RL+Target"]["auroc"] - vals["Base"]["auroc"]  # H1 secondary, reported only
        if recal_regret is not None:
            d["score_recal_minus_target"] = -recal_regret + vals["RL+Target"]["regret"]
        if "Conf" in vals:
            red_t = vals["Base"]["regret"] - vals["RL+Target"]["regret"]
            red_c = vals["Base"]["regret"] - vals["Conf"]["regret"]
            d["conf_minus_half_target_reduction"] = red_c - 0.5 * red_t
    return d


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
    has_probes = {c: all(r.probe_scores is not None for r in rs) for c, rs in runs.items()}
    # Secondary readout covariate (calibrated probe logit), only when every run of the condition has it.
    sec_z = {c: [r.probe_logit() for r in rs] for c, rs in runs.items()}
    sec_z = {c: zs for c, zs in sec_z.items() if all(z is not None for z in zs)}

    # Optional H3 recalibrated Base (fit on dev, applied to eval).
    recal_regret = None
    if "Base" in runs and base_dev is not None and base_dev.m is not None and runs["Base"][0].m is not None:
        t, _, y, _ = flatten_pairs(base_dev.a, base_dev.m, T)
        fit = fit_readout(t, np.repeat(base_dev.m, len(T)), y)
        base_eval = runs["Base"][0]
        recal_regret = R.regret(base_eval.k / base_eval.K, recalibrated_answer_probs(fit, base_eval.m, T))

    # Point estimates.
    point: dict[str, dict] = {}
    naive_full, simex_full, sec_full, nll_cv, sec_nll_cv = {}, {}, {}, {}, {}
    for c in conds:
        point[c] = {k: float(np.mean([pq[k] for pq in per_q[c]])) for k in per_q[c][0]}
        naive_full[c] = _readout(runs[c], all_q, prior)
        simex_full[c] = _simex(runs[c], all_q, prior, simex_reps, seed)
        nll_cv[c] = _heldout_nll(runs[c], _logit_x(runs[c], prior), Q, seed=seed)
        if c in sec_z:
            sec_full[c] = fit_readout(*_pairs(runs[c], sec_z[c], all_q))
            sec_nll_cv[c] = _heldout_nll(runs[c], sec_z[c], Q, seed=seed)
        if has_probes[c]:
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
            if c in sec_z:
                fs = fit_readout(*_pairs(sel, [sec_z[c][s] for s in s_idx[c]], q_idx))
                v.update({"sec_b": fs.b, "sec_v": fs.v, "sec_w": fs.w, "sec_v_over_w": fs.v_over_w})
            if has_probes[c]:
                v["auroc"] = float(np.mean([weighted_auroc(r.probe_scores[q_idx], r.k[q_idx], r.K) for r in sel]))
            vals[c] = v
            for key, x in v.items():
                add(f"{c}/{key}", x)
        if recal_regret is not None:
            add("Base-recal/regret", float(recal_regret[q_idx].mean()))
        # Paired differences for hypotheses (same replicate for every condition).
        for k, x in _differences(vals, None if recal_regret is None else float(recal_regret[q_idx].mean())).items():
            add(f"diff/{k}", x)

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
            "readout_heldout_nll": nll_cv[c],
        }
        if c in sec_full:
            entry["readout_secondary"] = {k: _ci_dict(getattr(sec_full[c], k), reps[f"{c}/sec_{k}"], level) for k in ("b", "v", "w", "v_over_w")}
            entry["readout_secondary"].update({"nll": sec_full[c].nll, "heldout_nll": sec_nll_cv[c]})
        util = _utility(runs[c])
        if util is not None:
            entry["utility"] = util
        for key in per_q[c][0]:
            entry[key] = _ci_dict(point[c][key], reps[f"{c}/{key}"], level)
        if "auroc" in point[c] and f"{c}/auroc" in reps:
            entry["auroc"] = _ci_dict(point[c]["auroc"], reps[f"{c}/auroc"], level)
        results["conditions"][c] = entry
    if recal_regret is not None:
        results["conditions"]["Base-recal"] = {"regret": _ci_dict(float(recal_regret.mean()), reps["Base-recal/regret"], level)}
    # Difference estimates from the full data (as for each condition); CIs from the replicates.
    point_vals = {c: {**point[c], "b": simex_full[c].b, "v": simex_full[c].v, "w": simex_full[c].w, "v_over_w": simex_full[c].v_over_w} for c in conds}
    for k, est in _differences(point_vals, None if recal_regret is None else float(recal_regret.mean())).items():
        lo, hi = ci[f"diff/{k}"]
        results["differences"][k] = {"estimate": float(est), "ci_low": lo, "ci_high": hi}

    # All four hypotheses are always reported; missing inputs give "not testable" with the reason.
    d = {k[5:]: v for k, v in ci.items() if k.startswith("diff/")}
    rules = {
        "H1": lambda: H.h1(d["regret_target_minus_rl"], d["auroc_target_minus_rl"]),
        "H2": lambda: H.h2(d["closer_to_one"], d["b_bonus_minus_rl"], ci.get("RL+Target/v_over_w"), ci.get("RL+Bonus/v_over_w")),
        "H3": lambda: H.h3(d["regret_base_minus_target"], d["score_recal_minus_target"]),
        "H4": lambda: H.h4(d["regret_base_minus_target"], d["conf_minus_half_target_reduction"]),
    }
    for name, rule in rules.items():
        missing = [k for k in HYPOTHESIS_INPUTS[name] if k not in d]
        out = H.missing_inputs(name, list(dict.fromkeys(DIFF_NEEDS[k] for k in missing))) if missing else rule()
        results["hypotheses"].append(out.to_dict())
    return results
