"""turn the gpu probe results into the files scripts/pilot.py reads, then print the best layer per model.

usage (colab): python finalize_j1.py /content/drive/MyDrive/Jatin_Tasks/J1
writes, per model, <base-dir>/probes/auroc_by_layer.csv (layer, dev_auroc, C) and summary.json.
"""

import json
import sys
from pathlib import Path

import pandas as pd

out = Path(sys.argv[1])
for m in ["Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen3-4B"]:
    pr = out / f"base-{m}" / "probes"
    df = pd.read_csv(pr / "auroc_by_layer_gpu.csv")
    n_expected = {"Qwen2.5-1.5B-Instruct": 29}.get(m, 37)
    assert len(df) == n_expected and df["layer"].tolist() == list(range(n_expected)), f"{m}: incomplete layers ({len(df)})"
    assert df["dev_auroc"].notna().all(), f"{m}: nan auroc"
    df.to_csv(pr / "auroc_by_layer.csv", index=False)
    b = df.loc[df.dev_auroc.idxmax()]
    summary = {"best_layer": int(b.layer), "dev_auroc": float(b.dev_auroc), "C": float(b.C), "dev_only": True,
               "solver": "torch lbfgs on gpu, float64, same objective as sklearn LogisticRegression (validated on layer 15, see validation_layer15.json)",
               "train_targets": "alias-graded counts, 8 forced answers per train question (R2 base_train_k.npy)",
               "dev_targets": "alias + judge graded counts, 32 forced answers per dev question (R2 eval_dev/forced_k.npy)"}
    (pr / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{m:24} best layer {int(b.layer):3d}  dev auroc {b.dev_auroc:.4f}  C={b.C:g}  layers>=0.70: {(df.dev_auroc >= 0.70).sum()}/{len(df)}")
