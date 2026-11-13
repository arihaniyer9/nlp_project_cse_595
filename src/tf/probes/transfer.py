"""Transfer check: AUROC of a probe trained on threshold-free states, applied to threshold-prompt states."""

from __future__ import annotations

import numpy as np

from tf.probes.fit import Probe, weighted_auroc


def transfer_auroc(probe: Probe, H_threshold: np.ndarray, k: np.ndarray, K: int) -> float:
    """Args: H_threshold of shape (Q, d) at the probe's layer; k correct counts out of K."""
    return weighted_auroc(probe.decision_function(H_threshold.astype(np.float32)), k, K)


def transfer_by_threshold(probe: Probe, H_by_t: dict[float, np.ndarray], k: np.ndarray, K: int) -> dict[float, float]:
    """Transfer AUROC separately for threshold-prompt states cached at each t."""
    return {t: transfer_auroc(probe, H, k, K) for t, H in H_by_t.items()}
