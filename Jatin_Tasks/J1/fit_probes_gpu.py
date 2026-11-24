"""gpu version of the per-layer correctness probe fit (same protocol as tf.probes.fit, different solver).

why: sklearn's lbfgs needs ~10 min per layer on the colab cpu (about 6 h per model); the objective is convex, so any
solver that reaches the optimum gives the same probe. this minimises exactly sklearn's objective

    C * sum_q [ k_q * softplus(-z_q) + (K - k_q) * softplus(z_q) ] + 0.5 * ||w||^2,    z = x_std @ w + b

(l2 penalty on w only, intercept free, features standardised on the training questions), uses the same
question-level 5-fold cv (seed 595) over the same c grid, and the same weighted auroc.

usage (colab, gpu runtime):
    python fit_probes_gpu.py --run-dir <base-dir> --train-k <base_train_k.npy> --out auroc_by_layer_gpu.csv
    python fit_probes_gpu.py ... --validate-layer 20     # also fit that layer with sklearn and compare
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tf.probes.fit import DEFAULT_C_GRID, weighted_auroc  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def standardise(X_train: np.ndarray, *others: np.ndarray):
    """standardscaler semantics: mean and (population) std from the training rows, zero std -> 1."""
    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd[sd == 0] = 1.0
    return [(x - mu) / sd for x in (X_train, *others)]


def fit_logreg(X: torch.Tensor, k: torch.Tensor, K: float, C: float, w0=None, b0=None, max_iter: int = 400):
    """minimise the sklearn objective divided by the total weight (same optimum). X float64 on device."""
    n, d = X.shape
    total = float(K) * n
    w = torch.zeros(d, dtype=X.dtype, device=X.device) if w0 is None else w0.clone()
    b = torch.zeros((), dtype=X.dtype, device=X.device) if b0 is None else b0.clone()
    w.requires_grad_(True)
    b.requires_grad_(True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-14,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = X @ w + b
        data = (k * torch.nn.functional.softplus(-z) + (K - k) * torch.nn.functional.softplus(z)).sum()
        loss = (C * data + 0.5 * (w @ w)) / (C * total)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def scores(X: torch.Tensor, w, b) -> np.ndarray:
    return (X @ w + b).cpu().numpy()


def select_C(Xs: torch.Tensor, k: np.ndarray, K: int, c_grid, folds: int = 5, seed: int = 595) -> float:
    """same cv as tf.probes.fit.select_C (note: sklearn refits the scaler per fold; here the scaler is fixed on all
    training questions, a negligible difference in the held-out fold's standardisation)."""
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    kt = torch.as_tensor(k, dtype=Xs.dtype, device=Xs.device)
    best_c, best = c_grid[0], -np.inf
    warm = [None] * folds
    for C in c_grid:  # ascending c, warm start each fold from the previous c
        aucs = []
        for fi, (tr, va) in enumerate(kf.split(np.arange(len(k)))):
            tr_t, va_t = torch.as_tensor(tr, device=Xs.device), torch.as_tensor(va, device=Xs.device)
            w0, b0 = warm[fi] if warm[fi] is not None else (None, None)
            w, b = fit_logreg(Xs[tr_t], kt[tr_t], K, C, w0, b0)
            warm[fi] = (w, b)
            aucs.append(weighted_auroc(scores(Xs[va_t], w, b), k[va], K))
        m = float(np.nanmean(aucs))
        if m > best:
            best, best_c = m, C
    return best_c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--train-k", type=Path, required=True)
    ap.add_argument("--train-n", type=int, default=8)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--out", default="auroc_by_layer_gpu.csv")
    ap.add_argument("--layers", nargs="*", type=int, default=None)
    ap.add_argument("--validate-layer", type=int, default=None, help="also fit this layer with sklearn and compare")
    args = ap.parse_args()
    pr = args.run_dir / "probes"
    Htr = np.load(pr / "states_probe_train.npy", mmap_mode="r")
    Hdv = np.load(pr / "states_probe_dev.npy", mmap_mode="r")
    for name, h in (("train", Htr), ("dev", Hdv)):
        if not np.isfinite(np.asarray(h[:, ::7])).all():  # cheap spot check; the full check runs per layer below
            raise ValueError(f"non-finite values in cached {name} states")
    k_train = np.load(args.train_k) * args.K / args.train_n  # same rescaling as scripts/fit_probes.py
    k_dev = np.load(args.run_dir / "eval_dev" / "forced_k.npy")
    layers = args.layers if args.layers is not None else list(range(Htr.shape[1]))
    rows, t_all = [], time.time()
    for layer in layers:
        t0 = time.time()
        Xt, Xd = np.asarray(Htr[:, layer], dtype=np.float64), np.asarray(Hdv[:, layer], dtype=np.float64)
        if not (np.isfinite(Xt).all() and np.isfinite(Xd).all()):
            raise ValueError(f"non-finite values in layer {layer}")
        Xt, Xd = standardise(Xt, Xd)
        Xt_t, Xd_t = (torch.as_tensor(x, device=DEV) for x in (Xt, Xd))
        C = select_C(Xt_t, k_train, args.K, DEFAULT_C_GRID)
        w, b = fit_logreg(Xt_t, torch.as_tensor(k_train, dtype=torch.float64, device=DEV), args.K, C, max_iter=1000)
        sd = scores(Xd_t, w, b)
        auc = weighted_auroc(sd, k_dev, args.K)
        rows.append({"layer": layer, "dev_auroc": auc, "C": C})
        print(f"layer {layer:3d}  C={C:g}  dev auroc {auc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if args.validate_layer == layer:
            from tf.probes.fit import fit_probe

            t1 = time.time()
            p = fit_probe(np.asarray(Htr[:, layer], dtype=np.float32), k_train, args.K)
            ss = p.decision_function(np.asarray(Hdv[:, layer], dtype=np.float32))
            a_sk = weighted_auroc(ss, k_dev, args.K)
            corr = float(np.corrcoef(ss, sd)[0, 1])
            print(f"VALIDATION layer {layer}: sklearn C={p.C:g} dev auroc {a_sk:.4f} vs gpu C={C:g} {auc:.4f}; "
                  f"score correlation {corr:.4f}; sklearn took {time.time() - t1:.0f}s", flush=True)
            (pr / f"validation_layer{layer}.json").write_text(json.dumps(
                {"layer": layer, "sklearn_C": p.C, "gpu_C": C, "sklearn_dev_auroc": a_sk, "gpu_dev_auroc": auc, "score_corr": corr}, indent=1))
    df = pd.DataFrame(rows)
    df.to_csv(pr / args.out, index=False)
    best = df.loc[df.dev_auroc.idxmax()]
    print(f"done in {(time.time() - t_all) / 60:.1f} min; best layer {int(best.layer)} dev auroc {best.dev_auroc:.4f}")


if __name__ == "__main__":
    main()
