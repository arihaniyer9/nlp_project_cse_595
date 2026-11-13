"""Sampled-response utility: accuracy-when-answering and normalized score per threshold.

For each (q, t_i), draw 4 responses at temperature 1 from the threshold prompt. Report, per t:
answer rate, accuracy when answering, mean scoring-rule value s_t, and the normalized score
(1 - t) * s_t (= mean rescaled reward).
"""

from __future__ import annotations

import numpy as np

from tf import EVAL_THRESHOLDS
from tf.data.prompts import build_prompt
from tf.grading.alias import alias_match, is_abstention
from tf.rewards import scoring_rule


def summarize_outcomes(outcomes: np.ndarray, thresholds=EVAL_THRESHOLDS) -> dict[str, list[float]]:
    """Summaries from an outcome array of shape (Q, n_t, S) with entries in {"correct","wrong","abstain"}."""
    res: dict[str, list[float]] = {"t": list(thresholds), "answer_rate": [], "acc_when_answering": [], "score": [], "normalized_score": []}
    for i, t in enumerate(thresholds):
        o = outcomes[:, i, :].reshape(-1)
        ans = o != "abstain"
        res["answer_rate"].append(float(ans.mean()))
        res["acc_when_answering"].append(float((o[ans] == "correct").mean()) if ans.any() else float("nan"))
        s = float(np.mean([scoring_rule(x, t) for x in o]))
        res["score"].append(s)
        res["normalized_score"].append((1 - t) * s)
    return res


def sample_utility(generator, tok, questions: list[dict], abstain_word: str, n_samples: int = 4, thresholds=EVAL_THRESHOLDS,
                   max_new_tokens: int = 32, temperature: float = 1.0, match_mode: str = "contains", enable_thinking: bool = False,
                   seed: int = 0) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Sample, grade, and summarize. TODO(gpu): use vLLM for 2,000 x 10 x 4 samples."""
    prompts = [build_prompt(tok, "threshold", q["question"], t=t, abstain_word=abstain_word, enable_thinking=enable_thinking)
               for q in questions for t in thresholds]
    groups = generator.generate(prompts, n_samples, max_new_tokens, temperature, seed)
    out = np.empty((len(questions), len(thresholds), n_samples), dtype=object)
    for idx, g in enumerate(groups):
        qi, ti = divmod(idx, len(thresholds))
        for s, c in enumerate(g):
            if is_abstention(c.text, abstain_word):
                out[qi, ti, s] = "abstain"
            else:
                out[qi, ti, s] = "correct" if alias_match(c.text, questions[qi]["aliases"], match_mode) else "wrong"  # type: ignore[arg-type]
    return out, summarize_outcomes(out, thresholds)
