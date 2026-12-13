"""Per-seed check: readout (v, w, b, v/w), regret and probe AUROC vs Base for each seed separately.

Readout and regret come from the per-seed aggregations in 08_Probes_and_Analysis/behavioral_check/results_token_seed{0,1}.json
(preregistered token-based metrics, one seed per condition). Probe AUROC differences to Base are paired bootstraps
over the eval questions (B = 2,000, 90% CIs), one run at a time.

Usage (from the repo root):
    PYTHONPATH=src python 08_Probes_and_Analysis/probes/per_seed.py --runs <r6-inputs>/runs --out 08_Probes_and_Analysis/probes/per_seed.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tf.probes.fit import weighted_auroc

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"RL": ["rl-s0-3f14ab88e8a4", "rl-s1-b5b6907ce150"],
        "RL+Target": ["rl_target-s0-8a2aba41d1e5", "rl_target-s1-f541e9696520"],
        "RL+Bonus": ["rl_bonus-s0-3a9edc9cf702", "rl_bonus-s1-aa6123e4f66d"]}
BASE = "base-Qwen2.5-3B-Instruct"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    K = 32
    sb, kb = np.load(args.runs / BASE / "probes" / "eval_scores.npy"), np.load(args.runs / BASE / "eval" / "forced_k.npy")
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(kb), len(kb)) for _ in range(args.B)]
    base_reps = np.array([weighted_auroc(sb[i], kb[i], K) for i in idx])
    out = {}
    for seed in (0, 1):
        agg = json.loads((ROOT / "08_Probes_and_Analysis" / "behavioral_check" / f"results_token_seed{seed}.json").read_text())
        for c, rs in RUNS.items():
            e, r = agg["conditions"][c], rs[seed]
            s, k = np.load(args.runs / r / "probes" / "eval_scores.npy"), np.load(args.runs / r / "eval" / "forced_k.npy")
            d = weighted_auroc(s, k, K) - weighted_auroc(sb, kb, K)
            reps = np.array([weighted_auroc(s[i], k[i], K) for i in idx]) - base_reps
            ro = e["readout"]
            out[f"{c} s{seed}"] = {
                "regret": e["regret"]["estimate"], "v": ro["v"]["estimate"], "w": ro["w"]["estimate"],
                "b": ro["b"]["estimate"], "v_over_w": ro["v_over_w"]["estimate"],
                "auroc_minus_base": d, "auroc_minus_base_ci": [float(np.percentile(reps, 5)), float(np.percentile(reps, 95))]}
    base = json.loads((ROOT / "08_Probes_and_Analysis" / "behavioral_check" / "results_token_seed0.json").read_text())["conditions"]["Base"]["readout"]
    print(f"Base       v {base['v']['estimate']:.2f}  w {base['w']['estimate']:.2f}  b {base['b']['estimate']:+.2f}  v/w {base['v_over_w']['estimate']:.2f}")
    for name, x in out.items():
        lo, hi = x["auroc_minus_base_ci"]
        print(f"{name:13s} regret {x['regret']:.3f}  v {x['v']:.2f}  w {x['w']:.2f}  b {x['b']:+.2f}  v/w {x['v_over_w']:.2f}  "
              f"AUROC-Base {x['auroc_minus_base']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    args.out.write_text(json.dumps({"base_readout": {k: base[k]["estimate"] for k in ("v", "w", "b", "v_over_w")}, "runs": out}, indent=1))


if __name__ == "__main__":
    main()
