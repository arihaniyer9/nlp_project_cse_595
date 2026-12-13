"""Pilot gate report (Gate G1) from per-candidate Base outputs on dev.

For each candidate, ``--candidate MODEL BASE_DIR PRIOR_JSON`` where BASE_DIR contains
``eval_dev/{answer_probs.npy, forced_k.npy, meta.json}`` and, once J1 has run,
``probes/auroc_by_layer.csv``. Criterion 1 is reported as pending while the probe CSV is missing.

Criterion 2 uses forced_k.npy (alias + judge grades). Criterion 3 fits the Base readout with
SIMEX and a question-level bootstrap (``tf.pilot.readout_ci``) and writes
``BASE_DIR/readout_v_ci.json``. GPU seconds per step come from the K4 summary.

Example:
    python scripts/pilot.py \
      --candidate Qwen/Qwen2.5-1.5B-Instruct outputs/pilot/base-Qwen2.5-1.5B-Instruct outputs/pilot/prior/Qwen2.5-1.5B-Instruct/base_prior.json \
      --candidate Qwen/Qwen2.5-3B-Instruct outputs/pilot/base-Qwen2.5-3B-Instruct outputs/pilot/prior/Qwen2.5-3B-Instruct/base_prior.json \
      --candidate Qwen/Qwen3-4B outputs/pilot/base-Qwen3-4B outputs/pilot/prior/Qwen3-4B/base_prior.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tf.labels import BetaPrior
from tf.pilot.gate import CandidateResult, report_markdown, write_report
from tf.pilot.readout_ci import base_readout_ci

from _common import ROOT

K4_SUMMARY = ROOT / "04_Training_Checks" / "step_time" / "results" / "k4_summary.json"


def step_times(path: Path = K4_SUMMARY) -> dict[str, float]:
    if not path.exists():
        return {}
    return {m["model"]: float(m["sec_per_step"]) for m in json.loads(path.read_text())["models"]}


def load_candidate(model: str, d: Path, prior_path: Path, B: int, simex_reps: int, sps: dict[str, float]) -> tuple[CandidateResult, dict]:
    ev = d / "eval_dev"
    a, k = np.load(ev / "answer_probs.npy"), np.load(ev / "forced_k.npy")
    K = json.loads((ev / "meta.json").read_text())["K"]
    p = json.loads(prior_path.read_text())
    ro = base_readout_ci(a, k, K, BetaPrior(p["alpha"], p["beta"]), B=B, simex_reps=simex_reps)
    (d / "readout_v_ci.json").write_text(json.dumps({"v_ci": [ro["simex"]["v"]["ci_low"], ro["simex"]["v"]["ci_high"]], **ro}, indent=1))
    csv = d / "probes" / "auroc_by_layer.csv"
    best = None
    if csv.exists():
        auc = pd.read_csv(csv)
        best = float(auc["dev_auroc"].max())
    v = ro["simex"]["v"]
    notes = [f"readout (SIMEX): b = {ro['simex']['b']['estimate']:.3f}, v = {v['estimate']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}], "
             f"w = {ro['simex']['w']['estimate']:.3f}; naive v CI [{ro['naive']['v']['ci_low']:.3f}, {ro['naive']['v']['ci_high']:.3f}]; "
             f"mean answer prob {a[:, 0].mean():.3f} at t=0.05 vs {a[:, -1].mean():.3f} at t=0.95"]
    return CandidateResult(model, best, k / K, (v["ci_low"], v["ci_high"]), sps.get(model), notes), ro


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", nargs=3, action="append", metavar=("MODEL", "BASE_DIR", "PRIOR_JSON"), required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--simex-reps", type=int, default=50)
    ap.add_argument("--out", type=Path, default=ROOT / "03_Model_Selection_Pilot" / "pilot_report.md")
    ap.add_argument("--print-only", action="store_true")
    args = ap.parse_args()
    sps = step_times()
    res = [load_candidate(m, Path(d), Path(pr), args.B, args.simex_reps, sps)[0] for m, d, pr in args.candidate]
    print(report_markdown(res) if args.print_only else write_report(res, args.out).read_text())


if __name__ == "__main__":
    main()
