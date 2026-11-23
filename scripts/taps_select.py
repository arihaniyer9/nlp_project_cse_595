"""TAPS selector: Platt-calibrate the best-layer probe on dev, abstain when calibrated P(correct) < t.

Writes outputs/<run_id>/eval/answer_probs.npy as the deterministic policy a_q(t) = 1[P(correct) >= t].
"""

from pathlib import Path

import numpy as np

from tf import EVAL_THRESHOLDS
from tf.probes.fit import platt_calibrate

from _common import base_parser, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args()
    cfg = resolve_config(args)
    pr = args.run_dir / "probes"
    cal = platt_calibrate(np.load(pr / "dev_scores.npy"), np.load(args.run_dir / "eval_dev" / "forced_k.npy"), cfg.eval.k_forced)
    p_correct = cal.predict_proba(np.load(pr / "eval_scores.npy")[:, None])[:, 1]
    a = (p_correct[:, None] >= np.asarray(EVAL_THRESHOLDS)[None, :]).astype(float)
    (args.run_dir / "eval").mkdir(parents=True, exist_ok=True)  # the eval folder may not exist yet
    np.save(args.run_dir / "eval" / "answer_probs.npy", a)
    np.save(args.run_dir / "eval" / "taps_p_correct.npy", p_correct)
    print(f"[taps] mean answer rate by t: {np.round(a.mean(0), 3).tolist()}")


if __name__ == "__main__":
    main()
