"""Linear correctness probes on cached hidden states.

Protocol (identical for every condition):
* Features: hidden state at the last token of the threshold-free probe prompt, per layer.
* Target: correctness of forced answers. Each question contributes k positive and K - k
  negative weight (implemented as two weighted rows per question).
* Model: L2-regularized logistic regression; C chosen by 5-fold CV on train questions
  (folds split by question).
* Metric: weighted AUROC on eval questions; best layer chosen on dev.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

DEFAULT_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def expand_weighted(X: np.ndarray, k: np.ndarray, K: int | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Duplicate each question into a positive row (weight k) and a negative row (weight K-k)."""
    k = np.asarray(k, dtype=float)
    K = np.broadcast_to(np.asarray(K, dtype=float), k.shape)
    Xe = np.concatenate([X, X], axis=0)
    ye = np.concatenate([np.ones(len(k)), np.zeros(len(k))])
    we = np.concatenate([k, K - k])
    keep = we > 0
    return Xe[keep], ye[keep], we[keep]


def weighted_auroc(scores: np.ndarray, k: np.ndarray, K: int | np.ndarray) -> float:
    """AUROC where each question contributes k positives and K-k negatives at its score."""
    s = np.asarray(scores, dtype=float)
    s2, y, w = expand_weighted(s[:, None], k, K)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s2[:, 0], sample_weight=w))


@dataclass
class Probe:
    """A fitted probe (scaler + logistic regression) for one layer."""

    scaler: StandardScaler
    clf: LogisticRegression
    C: float

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.clf.decision_function(self.scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(X))[:, 1]

    def direction(self) -> np.ndarray:
        """Unit probe direction in the original (unscaled) hidden-state space."""
        w = self.clf.coef_.ravel() / self.scaler.scale_
        return w / np.linalg.norm(w)


def _fit_one(X: np.ndarray, k: np.ndarray, K: int | np.ndarray, C: float) -> Probe:
    scaler = StandardScaler().fit(X)
    Xe, ye, we = expand_weighted(scaler.transform(X), k, K)
    clf = LogisticRegression(C=C, max_iter=2000)
    clf.fit(Xe, ye, sample_weight=we)
    return Probe(scaler=scaler, clf=clf, C=C)


def select_C(X: np.ndarray, k: np.ndarray, K: int | np.ndarray, c_grid=DEFAULT_C_GRID, folds: int = 5, seed: int = 595) -> float:
    """Choose C by question-level K-fold CV on weighted AUROC."""
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    Kb = np.broadcast_to(np.asarray(K), np.shape(k))
    best_c, best = c_grid[0], -np.inf
    for C in c_grid:
        aucs = []
        for tr, va in kf.split(X):
            p = _fit_one(X[tr], k[tr], Kb[tr], C)
            aucs.append(weighted_auroc(p.decision_function(X[va]), k[va], Kb[va]))
        m = float(np.nanmean(aucs))
        if m > best:
            best, best_c = m, C
    return best_c


def fit_probe(X: np.ndarray, k: np.ndarray, K: int | np.ndarray, c_grid=DEFAULT_C_GRID, folds: int = 5, seed: int = 595) -> Probe:
    """Select C by CV, then refit on all training questions."""
    C = select_C(X, k, K, c_grid, folds, seed)
    return _fit_one(X, k, K, C)


def fit_all_layers(
    H_train: np.ndarray, k_train: np.ndarray, H_dev: np.ndarray, k_dev: np.ndarray, H_eval: np.ndarray, k_eval: np.ndarray, K: int, **kw
) -> dict:
    """Fit a probe per layer; report dev and eval AUROC and the best dev layer.

    Args:
        H_*: hidden states of shape (n_questions, n_layers, d).
        k_*: correct counts out of K forced answers.
    """
    n_layers = H_train.shape[1]
    probes, dev_auc, eval_auc = [], [], []
    for layer in range(n_layers):
        p = fit_probe(H_train[:, layer], k_train, K, **kw)
        probes.append(p)
        dev_auc.append(weighted_auroc(p.decision_function(H_dev[:, layer]), k_dev, K))
        eval_auc.append(weighted_auroc(p.decision_function(H_eval[:, layer]), k_eval, K))
    best = int(np.nanargmax(dev_auc))
    return {"probes": probes, "dev_auroc": dev_auc, "eval_auroc": eval_auc, "best_layer": best}


def platt_calibrate(scores_dev: np.ndarray, k_dev: np.ndarray, K: int) -> LogisticRegression:
    """Platt scaling of probe scores on dev (used by TAPS)."""
    Xe, ye, we = expand_weighted(np.asarray(scores_dev, float)[:, None], k_dev, K)
    return LogisticRegression(C=1e6, max_iter=1000).fit(Xe, ye, sample_weight=we)
