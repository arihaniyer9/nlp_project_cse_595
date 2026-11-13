"""K forced answers per question and the estimate p-hat (re-estimated for every model)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tf.data.prompts import build_prompt
from tf.grading.alias import alias_match
from tf.labels import BetaPrior, posterior_mean


@dataclass
class ForcedResult:
    k: np.ndarray  # correct counts, shape (Q,)
    K: int
    responses: list[list[str]]

    @property
    def p_hat(self) -> np.ndarray:
        return self.k / self.K

    def posterior(self, prior: BetaPrior) -> np.ndarray:
        """x_q = beta-binomial posterior mean (used by the readout)."""
        return posterior_mean(self.k, self.K, prior)


def forced_answers(generator, tok, questions: list[dict], K: int = 32, max_new_tokens: int = 32, temperature: float = 1.0,
                   match_mode: str = "contains", enable_thinking: bool = False, seed: int = 0, judge=None) -> ForcedResult:
    """Sample K forced answers per question and grade them (alias match, then optional judge on mismatches).

    TODO(gpu): run with the vLLM backend for K = 32 on 1,000-2,000 questions.
    """
    prompts = [build_prompt(tok, "forced", q["question"], enable_thinking=enable_thinking) for q in questions]
    groups = generator.generate(prompts, K, max_new_tokens, temperature, seed)
    texts = [[c.text for c in g] for g in groups]
    correct = [[alias_match(t, q["aliases"], match_mode) for t in ts] for q, ts in zip(questions, texts)]  # type: ignore[arg-type]
    if judge is not None:
        correct = judge.regrade(questions, texts, correct)
    return ForcedResult(k=np.array([sum(c) for c in correct]), K=K, responses=texts)
