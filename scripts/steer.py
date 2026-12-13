"""Steering along the probe direction at best layer +-1; observed vs predicted change in abstention log-odds.

Implemented and unit-tested, but not run for the report (see the report's Limitations).
"""

import json
import pickle
from pathlib import Path

import numpy as np

from tf import EVAL_THRESHOLDS
from tf.data.prompts import abstain_token_id, build_prompt
from tf.steering.run import observed_effects, predicted_effect, slope_ci
from tf.train.model import latest_checkpoint, load_base_model, load_tokenizer, pick_device

from _common import base_parser, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--w-secondary", type=float, required=True, help="w from the secondary readout (probe covariate)")
    ap.add_argument("--platt-slope", type=float, required=True)
    ap.add_argument("--n-questions", type=int, default=500)
    args = ap.parse_args()
    cfg = resolve_config(args)
    from peft import PeftModel

    from tf.data.splits import load_questions

    tok = load_tokenizer(cfg.model.name)
    model = load_base_model(cfg.model.name, cfg.model.dtype, pick_device())
    ck = latest_checkpoint(args.run_dir)
    if ck is not None:
        model = PeftModel.from_pretrained(model, str(ck / "adapter"))
    pr = args.run_dir / "probes"
    summary = json.loads((pr / "summary.json").read_text())
    probe = pickle.loads((pr / "best_probe.pkl").read_bytes())
    best = summary["best_layer"]
    qs = load_questions("eval", cfg.data.splits_dir, cfg.data.dataset, cfg.data.subset)[: args.n_questions]
    prompts = [build_prompt(tok, "threshold", q["question"], t=t, abstain_word=cfg.prompt.abstain_word) for q in qs for t in EVAL_THRESHOLDS]
    aid = abstain_token_id(tok, cfg.prompt.abstain_word)
    results = {}
    for layer in (best - 1, best, best + 1):
        H_dev = np.load(pr / "states_probe_dev.npy")[:, layer].astype(np.float32)
        u = probe.direction()
        sd = float(np.std(H_dev @ u))
        coef_dot_u = float((probe.clf.coef_.ravel() / probe.scaler.scale_) @ u)
        alphas = cfg.probe.steer_alphas
        obs = observed_effects(model, tok, prompts, aid, layer, u, H_dev, alphas)
        obs_mat = np.stack([obs[a].reshape(len(qs), -1).mean(1) for a in alphas], axis=1)
        pred_mat = np.tile([predicted_effect(a, sd, coef_dot_u, args.platt_slope, args.w_secondary) for a in alphas], (len(qs), 1))
        est, lo, hi = slope_ci(obs_mat, pred_mat)
        results[layer] = {"alphas": alphas, "observed": obs_mat.mean(0).tolist(), "predicted": pred_mat[0].tolist(), "slope": est, "slope_ci": [lo, hi]}
    (pr / "steering.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
