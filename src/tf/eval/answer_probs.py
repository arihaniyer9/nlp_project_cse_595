"""a_q(t_i): answer probability from first-token logits at every evaluation threshold.

P(abstain) is the probability of the abstain token as the first generated token after the
assistant header; a_q(t) = 1 - P(abstain). Also computes m_q, the answer-vs-abstain
log-odds on the abstain-option prompt (no threshold; used by the H3 recalibration).
"""

from __future__ import annotations

import numpy as np
import torch

from tf import EVAL_THRESHOLDS
from tf.data.prompts import build_prompt
from tf.train.losses import first_token_abstain_logprob, left_pad


@torch.no_grad()
def abstain_logprobs(model, tok, prompts: list[str], abstain_id: int, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """(log P(abstain), log P(not abstain)) for each prompt."""
    model.eval()
    device = next(model.parameters()).device
    lpa_all, lpn_all = [], []
    for s in range(0, len(prompts), batch_size):
        seqs = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts[s : s + batch_size]]
        ids, att = left_pad(seqs, tok.pad_token_id)
        lpa, lpn = first_token_abstain_logprob(model, ids.to(device), att.to(device), abstain_id)
        lpa_all.append(lpa.float().cpu().numpy())
        lpn_all.append(lpn.float().cpu().numpy())
    return np.concatenate(lpa_all), np.concatenate(lpn_all)


def answer_probs(model, tok, questions: list[dict], abstain_id: int, abstain_word: str, thresholds=EVAL_THRESHOLDS,
                 enable_thinking: bool = False, batch_size: int = 32) -> np.ndarray:
    """Answer probabilities a_q(t_i), shape (Q, n_thresholds)."""
    prompts = [build_prompt(tok, "threshold", q["question"], t=t, abstain_word=abstain_word, enable_thinking=enable_thinking)
               for q in questions for t in thresholds]
    lpa, _ = abstain_logprobs(model, tok, prompts, abstain_id, batch_size)
    return (1.0 - np.exp(lpa)).reshape(len(questions), len(thresholds))


def threshold_free_log_odds(model, tok, questions: list[dict], abstain_id: int, enable_thinking: bool = False, batch_size: int = 32) -> np.ndarray:
    """m_q = log P(not abstain) - log P(abstain) for the first token of the abstain-option prompt.

    The abstain-option prompt offers the abstain word but states no threshold, so m_q is the model's
    own preference for answering (H3). The probe prompt is not used here: it never mentions the
    abstain word, so its P(abstain) is near zero for every question.
    """
    prompts = [build_prompt(tok, "abstain_option", q["question"], enable_thinking=enable_thinking) for q in questions]
    lpa, lpn = abstain_logprobs(model, tok, prompts, abstain_id, batch_size)
    return lpn - lpa
