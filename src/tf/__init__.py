"""Threshold-following (tf): training and analysis of confidence-threshold following in LMs."""

__version__ = "0.1.0"

# Evaluation and training thresholds (frozen; see PREREGISTRATION.md).
TRAIN_THRESHOLDS: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)
EVAL_THRESHOLDS: tuple[float, ...] = tuple(round(0.05 + 0.1 * i, 2) for i in range(10))
EVAL_DELTA: float = 0.1
INTERPOLATION_THRESHOLDS: tuple[float, ...] = tuple(t for t in EVAL_THRESHOLDS if 0.25 <= t <= 0.75)
EXTRAPOLATION_THRESHOLDS: tuple[float, ...] = (0.05, 0.15, 0.85, 0.95)
SEED: int = 595
