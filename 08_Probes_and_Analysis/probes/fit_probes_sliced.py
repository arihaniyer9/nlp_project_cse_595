"""Fit correctness probes from the Kaggle J4 output (hidden states for layers 28, 31, 34 only).

Same protocol as scripts/fit_probes.py (L2 logistic regression, C by 5-fold CV on train questions, each question
weighted by its correct counts, best layer on dev, eval AUROC, transfer check on threshold-prompt states), but the
cached arrays hold only the layers listed in probes/layers.json, so layer numbers are mapped back here.

Usage (from the repo root):
    PYTHONPATH=src python 08_Probes_and_Analysis/probes/fit_probes_sliced.py --kaggle-out <out> --runs <r6-inputs>/runs

<out>/<run_id>/ holds probes/states_*_L28-31-34.npy, probes/layers.json and eval_train/forced_k.npy (Kaggle).
<runs>/<run_id>/ holds eval/forced_k.npy and eval_dev/forced_k.npy (the R6 evaluation).
Writes <runs>/<run_id>/probes/ (eval_scores.npy, dev_scores.npy, direction.npy, auroc_by_layer.csv, summary.json),
where scripts/aggregate_results.py looks for them, and copies the CSV and summary to 08_Probes_and_Analysis/probes/results/<run_id>/.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from tf.config import load_config
from tf.probes.fit import fit_all_layers
from tf.probes.transfer import transfer_auroc

ROOT = Path(__file__).resolve().parents[2]


def fit_run(kag: Path, run: Path, K: int, c_grid, folds: int, train_n: int = 8) -> dict:
    pr_in = kag / "probes"
    layers = json.loads((pr_in / "layers.json").read_text())["layers"]
    suffix = "_L" + "-".join(str(x) for x in layers) + ".npy"
    H = {s: np.load(pr_in / f"states_probe_{s}{suffix}").astype(np.float32) for s in ("train", "dev", "eval")}
    for s, h in H.items():
        if not np.isfinite(h).all():
            raise ValueError(f"{kag.name}: non-finite values in cached {s} states")
        assert h.shape[1] == len(layers), (s, h.shape)
    k_train = np.load(kag / "eval_train" / "forced_k.npy")
    k_dev = np.load(run / "eval_dev" / "forced_k.npy")
    k_eval = np.load(run / "eval" / "forced_k.npy")
    assert len(k_train) == len(H["train"]) and len(k_dev) == len(H["dev"]) and len(k_eval) == len(H["eval"])
    # train counts use n = 8 samples; rescale so every split has the same per-question weight total (as fit_probes.py)
    res = fit_all_layers(H["train"], k_train * K / train_n, H["dev"], k_dev, H["eval"], k_eval, K, c_grid=tuple(c_grid), folds=folds)
    best = res["best_layer"]
    probe = res["probes"][best]
    pr_out = run / "probes"
    pr_out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"layer": layers, "dev_auroc": res["dev_auroc"], "eval_auroc": res["eval_auroc"]}).to_csv(pr_out / "auroc_by_layer.csv", index=False)
    np.save(pr_out / "eval_scores.npy", probe.decision_function(H["eval"][:, best]))
    np.save(pr_out / "dev_scores.npy", probe.decision_function(H["dev"][:, best]))
    np.save(pr_out / "direction.npy", probe.direction())
    transfer = {}
    for p in sorted(pr_in.glob(f"states_threshold*_eval{suffix}")):
        t = float(p.name[len("states_threshold"):].split("_")[0])
        transfer[t] = transfer_auroc(probe, np.load(p)[:, best], k_eval, K)
    summary = {"best_layer": layers[best], "dev_auroc": res["dev_auroc"][best], "eval_auroc": res["eval_auroc"][best], "C": probe.C,
               "transfer_auroc": transfer, "layers_fitted": layers,
               "train_targets": "alias-graded counts, 8 forced answers per train question (Kaggle J4)",
               "dev_eval_targets": "alias + judge graded counts, 32 forced answers per question (R6)"}
    (pr_out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaggle-out", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    ap.add_argument("--copy-to", type=Path, default=ROOT / "08_Probes_and_Analysis" / "probes" / "results")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for kag in sorted(p for p in args.kaggle_out.iterdir() if (p / "probes" / "layers.json").exists()):
        run = args.runs / kag.name
        if not (run / "eval" / "forced_k.npy").exists():
            print(f"skipping {kag.name}: no eval counts in {run}")
            continue
        s = fit_run(kag, run, cfg.eval.k_forced, cfg.probe.c_grid, cfg.probe.cv_folds)
        dst = args.copy_to / kag.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("auroc_by_layer.csv", "summary.json"):
            shutil.copy(run / "probes" / f, dst / f)
        print(f"{kag.name}: best layer {s['best_layer']}, dev AUROC {s['dev_auroc']:.3f}, eval AUROC {s['eval_auroc']:.3f}, "
              f"transfer {({k: round(v, 3) for k, v in s['transfer_auroc'].items()})}")


if __name__ == "__main__":
    main()
