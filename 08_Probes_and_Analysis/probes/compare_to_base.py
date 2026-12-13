"""Paired comparison of probe AUROC with Base (descriptive; not a preregistered test).

For each condition, AUROC = mean over its seeds of the best-dev-layer probe's weighted AUROC on the eval questions
(the convention of PREREGISTRATION §20 for H1). Differences to Base use the project's two-level paired bootstrap
(`tf.stats.bootstrap.two_level_bootstrap`: resample each condition's seeds, then the shared eval questions),
B = 2,000, 90% percentile intervals. The proposal's equivalence margin for "knowing unchanged" is ±0.02 (H1).

Usage (from the repo root):
    PYTHONPATH=src python 08_Probes_and_Analysis/probes/compare_to_base.py --runs <r6-inputs>/runs --out 08_Probes_and_Analysis/probes/auroc_vs_base.json

<runs> holds <run_id>/probes/eval_scores.npy and <run_id>/eval/forced_k.npy for Base (base-Qwen2.5-3B-Instruct) and
every core run (written by fit_probes_sliced.py and R6).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tf.probes.fit import weighted_auroc
from tf.stats.bootstrap import two_level_bootstrap

GROUPS = {
    "Base": ["base-Qwen2.5-3B-Instruct"],
    "RL": ["rl-s0-3f14ab88e8a4", "rl-s1-b5b6907ce150"],
    "RL+Target": ["rl_target-s0-8a2aba41d1e5", "rl_target-s1-f541e9696520"],
    "RL+Bonus": ["rl_bonus-s0-3a9edc9cf702", "rl_bonus-s1-aa6123e4f66d"],
}
MARGIN = 0.02


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--K", type=int, default=32)
    args = ap.parse_args()
    S = {c: [np.load(args.runs / r / "probes" / "eval_scores.npy") for r in rs] for c, rs in GROUPS.items()}
    k = {c: [np.load(args.runs / r / "eval" / "forced_k.npy") for r in rs] for c, rs in GROUPS.items()}
    n_q = len(k["Base"][0])
    assert all(len(x) == n_q for c in GROUPS for x in S[c] + k[c])

    def auroc(c, seed_idx, q):
        return float(np.mean([weighted_auroc(S[c][s][q], k[c][s][q], args.K) for s in seed_idx]))

    full_q = np.arange(n_q)
    point = {c: auroc(c, range(len(GROUPS[c])), full_q) for c in GROUPS}
    per_run = {r: weighted_auroc(S[c][i], k[c][i], args.K) for c, rs in GROUPS.items() for i, r in enumerate(rs)}

    def stat(seed_idx, q):
        a = {c: auroc(c, seed_idx[c], q) for c in GROUPS}
        return {**{f"auroc_{c}": a[c] for c in GROUPS}, **{f"diff_{c}_minus_Base": a[c] - a["Base"] for c in GROUPS if c != "Base"}}

    reps = two_level_bootstrap(stat, {c: len(rs) for c, rs in GROUPS.items()}, n_q, B=args.B, seed=0)
    ci = {name: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for name, v in reps.items()}
    out = {"B": args.B, "level": 0.9, "margin": MARGIN, "per_run_eval_auroc": per_run, "conditions": {}}
    for c in GROUPS:
        entry = {"auroc": point[c], "auroc_ci": ci[f"auroc_{c}"]}
        if c != "Base":
            d, (lo, hi) = point[c] - point["Base"], ci[f"diff_{c}_minus_Base"]
            verdict = ("within ±0.02 (equivalent)" if lo > -MARGIN and hi < MARGIN else
                       "outside ±0.02 (changed)" if lo > MARGIN or hi < -MARGIN else "inconclusive")
            entry.update({"diff_vs_base": d, "diff_ci": [lo, hi], "vs_margin": verdict})
        out["conditions"][c] = entry
        extra = f"  minus Base {entry['diff_vs_base']:+.4f} [{entry['diff_ci'][0]:+.4f}, {entry['diff_ci'][1]:+.4f}]  {entry['vs_margin']}" if c != "Base" else ""
        print(f"{c:10s} eval AUROC {point[c]:.4f} [{ci[f'auroc_{c}'][0]:.4f}, {ci[f'auroc_{c}'][1]:.4f}]{extra}")
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
