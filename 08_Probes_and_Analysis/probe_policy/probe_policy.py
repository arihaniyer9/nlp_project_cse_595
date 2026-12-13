"""Exploratory: regret of a probe-readout policy built on each model's own hidden states.

For a model with a fitted correctness probe, Platt-calibrate the best-layer probe scores on dev (as TAPS does,
`scripts/taps_select.py`) and answer exactly when the calibrated P(correct) >= t. This is the TAPS selector applied
to Base and to each RL-trained model. Comparing its regret with the model's own regret measures how much of what the
model's hidden states encode about its correctness its behavior fails to use.

Usage (from the repo root):
    PYTHONPATH=src python 08_Probes_and_Analysis/probe_policy/probe_policy.py --runs <r6-inputs>/runs --out <dir>
Writes <dir>/<run_id>/eval/{answer_probs.npy, forced_k.npy, meta.json}; aggregate them with scripts/aggregate_results.py.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

from tf import EVAL_THRESHOLDS
from tf.probes.fit import platt_calibrate

RUNS = ["base-Qwen2.5-3B-Instruct", "rl-s0-3f14ab88e8a4", "rl-s1-b5b6907ce150", "rl_target-s0-8a2aba41d1e5",
        "rl_target-s1-f541e9696520", "rl_bonus-s0-3a9edc9cf702", "rl_bonus-s1-aa6123e4f66d"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--K", type=int, default=32)
    args = ap.parse_args()
    for rid in RUNS:
        src = args.runs / rid
        cal = platt_calibrate(np.load(src / "probes" / "dev_scores.npy"), np.load(src / "eval_dev" / "forced_k.npy"), args.K)
        p = cal.predict_proba(np.load(src / "probes" / "eval_scores.npy")[:, None])[:, 1]
        a = (p[:, None] >= np.asarray(EVAL_THRESHOLDS)[None, :]).astype(float)
        dst = args.out / rid / "eval"
        dst.mkdir(parents=True, exist_ok=True)
        np.save(dst / "answer_probs.npy", a)
        np.save(dst / "probe_p_correct.npy", p)
        for f in ("forced_k.npy", "meta.json"):
            shutil.copy(src / "eval" / f, dst / f)
        print(f"{rid:28s} answer rate t=0.05 {a[:, 0].mean():.2f}, t=0.95 {a[:, -1].mean():.2f}")


if __name__ == "__main__":
    main()
