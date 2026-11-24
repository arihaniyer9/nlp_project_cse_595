"""scripts/fit_probes.py with --layers: the best layer and the transfer check use original layer numbers."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _states(rng, n, n_layers, d, informative, signal=3.0):
    H = rng.normal(size=(n, n_layers, d)).astype(np.float32)
    H[:, 0] = 0.0  # like the embedding layer: identical for every question
    p = 1 / (1 + np.exp(-signal * H[:, informative, 0]))
    return H, rng.binomial(32, p)


def test_layer_subset_keeps_original_layer_numbers(tmp_path):
    rng = np.random.default_rng(0)
    run = tmp_path / "run"
    pr = run / "probes"
    for d in (pr, run / "eval_train", run / "eval_dev", run / "eval"):
        d.mkdir(parents=True)
    informative = 2
    for split, sub, n in (("train", "eval_train", 300), ("dev", "eval_dev", 200), ("eval", "eval", 200)):
        H, k = _states(rng, n, 4, 3, informative)
        np.save(pr / f"states_probe_{split}.npy", H)
        np.save(run / sub / "forced_k.npy", k if split != "train" else np.round(k / 4).astype(int))
        if split == "eval":
            np.save(pr / "states_threshold0.55_eval.npy", H)  # same states, so transfer should match eval AUROC
    subprocess.run([sys.executable, str(ROOT / "scripts" / "fit_probes.py"), "--run-dir", str(run), "--layers", "1", "2"],
                   check=True, cwd=ROOT, capture_output=True)
    s = json.loads((pr / "summary.json").read_text())
    assert s["best_layer"] == informative
    assert s["layers_fitted"] == [1, 2]
    assert abs(s["transfer_auroc"]["0.55"] - s["eval_auroc"]) < 1e-9
