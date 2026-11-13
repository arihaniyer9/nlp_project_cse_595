"""Pilot gate report from per-candidate pilot outputs (Gate G1).

Expects for each candidate a directory with: probes/summary.json (or auroc_by_layer.csv),
eval_dev/forced_k.npy, readout_v_ci.json ({"v_ci": [lo, hi]}), and optionally step_time.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tf.pilot.gate import CandidateResult, write_report

from _common import ROOT


def load_candidate(model: str, d: Path) -> CandidateResult:
    auc = pd.read_csv(d / "probes" / "auroc_by_layer.csv")
    best = float(auc.loc[auc["dev_auroc"].idxmax(), "dev_auroc"])
    k = np.load(d / "eval_dev" / "forced_k.npy")
    K = json.loads((d / "eval_dev" / "meta.json").read_text())["K"]
    v_ci = tuple(json.loads((d / "readout_v_ci.json").read_text())["v_ci"])
    st = d / "step_time.json"
    sps = json.loads(st.read_text())["sec_per_step"] if st.exists() else None
    return CandidateResult(model, best, k / K, v_ci, sps)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", nargs=2, action="append", metavar=("MODEL", "DIR"), required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "pilot_report.md")
    args = ap.parse_args()
    res = [load_candidate(m, Path(d)) for m, d in args.candidate]
    print(write_report(res, args.out).read_text())


if __name__ == "__main__":
    main()
