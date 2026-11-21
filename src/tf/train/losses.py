"""Torch losses: Dr. GRPO policy gradient, RL+Target BCE, optional KL, first-token probabilities.

All functions assume *left-padded* batches so that position -1 of a prompt batch is the
last prompt token (the position whose next-token distribution is the decision token).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _last_logits(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, keep: int) -> torch.Tensor:
    """Logits for the last ``keep`` positions only.

    Uses ``logits_to_keep`` (transformers >= 4.45) so the LM head runs on ``keep`` positions instead of
    the whole sequence; with a ~152k vocabulary this is most of the activation memory. Falls back to
    slicing the full logits for models that don't accept the argument.
    """
    try:
        return model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=keep).logits[:, -keep:]
    except TypeError:
        return model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -keep:]


def completion_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, completion_mask: torch.Tensor) -> torch.Tensor:
    """Per-token log-probs of each sequence's own tokens, zeroed outside the completion.

    Batches are left-padded, so every completion sits at the right end of its row. Only the last
    ``c + 1`` positions are needed (``c`` = longest completion in the batch), so logits are computed
    for those alone.

    Args:
        input_ids: (N, L) prompt + completion, left-padded.
        attention_mask: (N, L).
        completion_mask: (N, L) 1 on completion tokens (excluding padding).

    Returns:
        (N, L-1) log-probs aligned with ``input_ids[:, 1:]`` and masked by ``completion_mask[:, 1:]``.
    """
    N, L = input_ids.shape
    shifted_mask = completion_mask[:, 1:]
    c = max(int(shifted_mask.sum(dim=1).max().item()) if N else 0, 1)
    logits = _last_logits(model, input_ids, attention_mask, c + 1)[:, :-1].float()  # predicts tokens L-c .. L-1
    target = input_ids[:, L - c:]
    lp = logits.gather(-1, target[..., None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    lp = torch.cat([lp.new_zeros((N, L - 1 - c)), lp], dim=1)
    return lp * shifted_mask.to(lp.dtype)


def drgrpo_pg_loss(token_logprobs: torch.Tensor, completion_mask: torch.Tensor, advantages: torch.Tensor, max_new_tokens: int, num_sequences: int) -> torch.Tensor:
    """-sum_seq sum_tok A * log pi / (max_new_tokens * num_sequences).

    ``num_sequences`` is the total number of sequences in the *full* batch, so that
    micro-batch losses can be summed (gradient accumulation) to give the full-batch loss.
    """
    m = completion_mask.to(token_logprobs.dtype)
    return -(advantages[:, None] * token_logprobs * m).sum() / float(max_new_tokens * num_sequences)


def first_token_abstain_logprob(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, abstain_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """log P(abstain) and log P(not abstain) for the first generated token.

    Returns:
        (log_p_abstain, log_p_answer), each of shape (N,).
    """
    logits = _last_logits(model, input_ids, attention_mask, 1)[:, -1].float()
    logp = torch.log_softmax(logits, dim=-1)
    lpa = logp[:, abstain_id]
    lpn = torch.log1p(-lpa.exp().clamp(max=1 - 1e-7))
    return lpa, lpn


def target_bce(log_p_abstain: torch.Tensor, log_p_answer: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean BCE(P(answer), y) over (q, t) pairs, y = 1 means "answer"."""
    y = y.to(log_p_answer.dtype)
    return -(y * log_p_answer + (1 - y) * log_p_abstain).mean()


def k3_kl(policy_logprobs: torch.Tensor, ref_logprobs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Schulman's k3 KL estimator summed over masked tokens, averaged over sequences.

    To exclude the decision token, pass a mask with the first completion token zeroed.
    """
    log_ratio = ref_logprobs - policy_logprobs
    k3 = log_ratio.exp() - log_ratio - 1
    return (k3 * mask).sum() / max(mask.shape[0], 1)


def drop_first_completion_token(completion_mask: torch.Tensor) -> torch.Tensor:
    """Zero the first completion token in each row (the answer/abstain decision token)."""
    m = completion_mask.clone()
    first = (m.cumsum(dim=1) == 1) & (m == 1)
    m[first] = 0
    return m


def left_pad(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad lists of token ids; returns (input_ids, attention_mask)."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
        att[i, L - len(s):] = 1
    return ids, att


__all__ = [
    "completion_logprobs",
    "drgrpo_pg_loss",
    "first_token_abstain_logprob",
    "target_bce",
    "k3_kl",
    "drop_first_completion_token",
    "left_pad",
    "F",
]
