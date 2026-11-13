"""Build outputs/results.json from evaluated runs and run the H1-H4 decision rules.

Usage:
    python scripts/aggregate_results.py --run Base outputs/base-Qwen2.5-1.5B-Instruct \
        --run RL outputs/rl-s0-xxxx --run RL outputs/rl-s1-xxxx ... \
        --base-dev outputs/base-Qwen2.5-1.5B-Instruct/eval_dev
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tf.eval.aggregate import RunEval, build_results
from tf.labels import BetaPrior

from _common import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", nargs=2, action="append", metavar=("CONDITION", "RUN_DIR"), required=True)
    ap.add_argument("--base-dev", type=Path, default=None, help="Base eval_dev dir (answer_probs.npy, m_q.npy) for H3")
    ap.add_argument("--prior", type=Path, default=ROOT / "outputs" / "prior" / "base_prior.json")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--simex-reps", type=int, default=50)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "results.json")
    args = ap.parse_args()
    runs = defaultdict(list)
    for cond, d in args.run:
        runs[cond].append(RunEval.load(d))
    p = json.loads(args.prior.read_text())
    base_dev = None
    if args.base_dev is not None:
        base_dev = RunEval(a=np.load(args.base_dev / "answer_probs.npy"), k=np.load(args.base_dev / "forced_k.npy"),
                           K=json.loads((args.base_dev / "meta.json").read_text())["K"], m=np.load(args.base_dev / "m_q.npy"))
    res = build_results(dict(runs), BetaPrior(p["alpha"], p["beta"]), base_dev, B=args.B, simex_reps=args.simex_reps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    for h in res["hypotheses"]:
        print(f"{h['hypothesis']}: {h['outcome']} ({h['reason']})")


if __name__ == "__main__":
    main()
