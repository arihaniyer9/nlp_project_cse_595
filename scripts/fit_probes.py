"""Fit per-layer correctness probes from cached states; write per-layer CSV, best layer, eval scores, transfer AUROC.

Correct counts are the model's own: train from <run>/eval_train/forced_k.npy (scripts/evaluate.py --split train
--k-forced 8 --skip-utility), dev/eval from eval_dev/ and eval/ (K = 32). --train-k overrides the train counts.

--dev-only is for the pilot (gate g1, dev data only): it needs just the train and dev states and counts, skips the
eval split and the transfer check, and writes auroc_by_layer.csv with the dev_auroc column that scripts/pilot.py reads.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from tf.probes.fit import fit_all_layers
from tf.probes.transfer import transfer_auroc

from _common import base_parser, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--run-dir", type=Path, required=True, help="outputs/<run_id> containing probes/ and eval/")
    ap.add_argument("--train-k", type=Path, default=None)
    ap.add_argument("--train-n", type=int, default=8)
    ap.add_argument("--dev-only", action="store_true", help="pilot mode: no eval split, no transfer check")
    ap.add_argument("--layers", nargs="*", type=int, default=None, help="only fit these layers (default: all)")
    args = ap.parse_args()
    cfg = resolve_config(args)
    pr = args.run_dir / "probes"
    splits = ("train", "dev") if args.dev_only else ("train", "dev", "eval")
    H = {s: np.load(pr / f"states_probe_{s}.npy").astype(np.float32) for s in splits}
    # sanity check: fp16 caching can overflow, and a single inf/nan would poison every probe fit
    for s, h in H.items():
        if not np.isfinite(h).all():
            raise ValueError(f"non-finite values in cached {s} states")
    train_k_path = args.train_k or args.run_dir / "eval_train" / "forced_k.npy"
    if not Path(train_k_path).exists():
        raise FileNotFoundError(f"{train_k_path} missing; run scripts/evaluate.py --split train --k-forced 8 --skip-utility")
    k_train = np.load(train_k_path)
    k_dev = np.load(args.run_dir / "eval_dev" / "forced_k.npy")
    K = cfg.eval.k_forced
    if args.dev_only:
        # no eval data in the pilot: dev stands in for eval, so eval_auroc is not reported
        H["eval"], k_eval = H["dev"], k_dev
    else:
        k_eval = np.load(args.run_dir / "eval" / "forced_k.npy")
    if args.layers is not None:
        # fit a subset of layers, keeping the original layer numbers in the output
        keep = sorted(set(args.layers))
        H = {s: h[:, keep] for s, h in H.items()}
    else:
        keep = list(range(H["train"].shape[1]))
    # Train counts use n=8 samples; rescale weights so every split uses the same per-question weight total.
    res = fit_all_layers(H["train"], k_train * K / args.train_n, H["dev"], k_dev, H["eval"], k_eval, K,
                         c_grid=tuple(cfg.probe.c_grid), folds=cfg.probe.cv_folds)
    best = res["best_layer"]
    table = pd.DataFrame({"layer": keep, "dev_auroc": res["dev_auroc"]})
    if not args.dev_only:
        table["eval_auroc"] = res["eval_auroc"]
    table.to_csv(pr / "auroc_by_layer.csv", index=False)
    if args.dev_only:
        summary = {"best_layer": keep[best], "dev_auroc": res["dev_auroc"][best], "C": res["probes"][best].C, "dev_only": True}
        (pr / "summary.json").write_text(json.dumps(summary, indent=1))
        print(summary)
        return
    probe = res["probes"][best]
    np.save(pr / "eval_scores.npy", probe.decision_function(H["eval"][:, best]))
    np.save(pr / "dev_scores.npy", probe.decision_function(H["dev"][:, best]))
    np.save(pr / "direction.npy", probe.direction())
    with (pr / "best_probe.pkl").open("wb") as f:
        pickle.dump(probe, f)
    # threshold-prompt states are cached for all layers, so index them by the original layer number
    transfer = {}
    for p in sorted(pr.glob("states_threshold*_eval.npy")):
        t = float(p.name[len("states_threshold"):].split("_")[0])
        transfer[t] = transfer_auroc(probe, np.load(p)[:, keep[best]], k_eval, K)
    summary = {"best_layer": keep[best], "dev_auroc": res["dev_auroc"][best], "eval_auroc": res["eval_auroc"][best], "C": probe.C,
               "transfer_auroc": transfer, "layers_fitted": keep}
    (pr / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
