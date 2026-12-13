"""print the key numbers of the sanity runs: python summarize_sanity.py /content/J2/runs"""

import json
import sys
from pathlib import Path

import numpy as np


def col(rows, k):
    return np.array([r.get(k, np.nan) for r in rows], dtype=float)


for run in sorted(Path(sys.argv[1]).glob("sanity-*")):
    f = run / "metrics.jsonl"
    if not f.exists():
        continue
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    if not rows:
        continue

    ts = [k for k in rows[0] if k.startswith("train/answer_rate_t")]
    first, last = slice(0, 3), slice(-5, None)
    print(f"== {run.name}: {len(rows)} steps")
    print("  answer rate by t (first 3 steps -> last 5):", {k.split('_t')[-1]: f"{np.nanmean(col(rows, k)[first]):.2f}->{np.nanmean(col(rows, k)[last]):.2f}" for k in ts})
    for k in ("train/p_abstain_mean", "train/target_bce", "train/label_agreement", "train/reward_mean", "train/frac_zero_adv_groups", "train/step_seconds", "train/peak_mem_gb"):
        if k in rows[0] or k in rows[-1]:
            print(f"  {k}: {np.nanmean(col(rows, k)[first]):.3f} -> {np.nanmean(col(rows, k)[last]):.3f}")
