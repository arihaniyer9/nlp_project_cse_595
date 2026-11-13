"""Dr. GRPO group advantages and loss normalization (Liu et al., 2025).

Dr. GRPO removes the per-group standard-deviation normalization and the per-sequence
length normalization of GRPO: the advantage is reward minus the group mean, and the
token-summed policy-gradient loss is divided by a constant
(max_new_tokens x number of sequences).
"""

from __future__ import annotations

import numpy as np


def group_advantages(rewards: np.ndarray) -> np.ndarray:
    """Advantage = reward - group mean (no std normalization).

    Args:
        rewards: array of shape (num_groups, group_size).

    Returns:
        Array of the same shape whose rows have zero mean.
    """
    r = np.asarray(rewards, dtype=float)
    if r.ndim != 2:
        raise ValueError(f"rewards must be 2-D (groups, group_size), got shape {r.shape}")
    return r - r.mean(axis=1, keepdims=True)


def loss_normalizer(max_new_tokens: int, num_sequences: int) -> float:
    """Constant normalizer for the token-summed loss: max_new_tokens * num_sequences."""
    if max_new_tokens <= 0 or num_sequences <= 0:
        raise ValueError("max_new_tokens and num_sequences must be positive")
    return float(max_new_tokens * num_sequences)


def drgrpo_loss_numpy(token_logprobs: np.ndarray, mask: np.ndarray, advantages: np.ndarray, max_new_tokens: int) -> float:
    """Reference (numpy) Dr. GRPO loss value: -sum_seq sum_tok A * log pi / (T_max * N).

    Args:
        token_logprobs: (N, T) log-probabilities of generated tokens.
        mask: (N, T) 1 for generated tokens, 0 for padding.
        advantages: (N,) per-sequence advantages.
        max_new_tokens: generation budget T_max.
    """
    lp = np.asarray(token_logprobs, dtype=float)
    m = np.asarray(mask, dtype=float)
    a = np.asarray(advantages, dtype=float)[:, None]
    return float(-(a * lp * m).sum() / loss_normalizer(max_new_tokens, lp.shape[0]))
