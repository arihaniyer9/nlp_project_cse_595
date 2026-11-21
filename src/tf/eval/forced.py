"""K forced answers per question and the estimate p-hat (re-estimated for every model).

The raw responses are saved next to ``forced_k.npy`` as ``forced_responses.json`` so they can
be regraded later (e.g. by the LLM judge in a separate job) without resampling:

    {"K": 32, "match_mode": "contains",
     "questions": [{"question_id": ..., "question": ..., "aliases": [...],
                    "responses": [K strings], "alias_correct": [K bools]}, ...]}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tf.data.prompts import build_prompt
from tf.grading.alias import alias_match
from tf.labels import BetaPrior, posterior_mean

RESPONSES_FILE = "forced_responses.json"


@dataclass
class ForcedResult:
    k: np.ndarray  # correct counts, shape (Q,)
    K: int
    responses: list[list[str]]
    alias_correct: list[list[bool]] | None = None  # alias-match grade per response, before any judge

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
    alias_correct = [[alias_match(t, q["aliases"], match_mode) for t in ts] for q, ts in zip(questions, texts)]  # type: ignore[arg-type]
    correct = judge.regrade(questions, texts, alias_correct) if judge is not None else alias_correct
    return ForcedResult(k=np.array([sum(c) for c in correct]), K=K, responses=texts, alias_correct=alias_correct)


def save_forced_responses(path: str | Path, questions: list[dict], result: ForcedResult, match_mode: str = "contains") -> Path:
    """Write every forced response with its question, gold aliases, and alias grade (see module docstring)."""
    if result.alias_correct is None:
        raise ValueError("result has no alias grades to save")
    if len(questions) != len(result.responses):
        raise ValueError(f"{len(questions)} questions but {len(result.responses)} response groups")
    payload = {
        "K": result.K,
        "match_mode": match_mode,
        "questions": [
            {"question_id": q.get("question_id"), "question": q["question"], "aliases": list(q["aliases"]), "responses": list(rs), "alias_correct": [bool(c) for c in cs]}
            for q, rs, cs in zip(questions, result.responses, result.alias_correct)
        ],
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False))
    return p


def load_forced_responses(path: str | Path) -> tuple[list[dict], ForcedResult]:
    """Inverse of :func:`save_forced_responses`: (questions, result with alias-based k)."""
    d = json.loads(Path(path).read_text())
    rows = d["questions"]
    questions = [{"question_id": r["question_id"], "question": r["question"], "aliases": r["aliases"]} for r in rows]
    alias_correct = [list(map(bool, r["alias_correct"])) for r in rows]
    if any(len(r["responses"]) != d["K"] or len(c) != d["K"] for r, c in zip(rows, alias_correct)):
        raise ValueError(f"{path}: every question must have exactly K = {d['K']} responses and grades")
    k = np.array([sum(c) for c in alias_correct], dtype=int)
    return questions, ForcedResult(k=k, K=int(d["K"]), responses=[r["responses"] for r in rows], alias_correct=alias_correct)
