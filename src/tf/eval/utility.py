"""Sampled-response utility: accuracy-when-answering and normalized score per threshold.

For each (q, t_i), draw 4 responses at temperature 1 from the threshold prompt. Report, per t:
answer rate, accuracy when answering, mean scoring-rule value s_t, and the normalized score
(1 - t) * s_t (= mean rescaled reward).

``scripts/evaluate.py`` grades with the alias match and saves the raw responses to
``utility_responses.json``; ``scripts/judge.py`` then regrades the alias mismatches with the LLM
judge (``regrade_utility``), exactly as for forced answers, and rewrites ``utility.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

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


UTILITY_RESPONSES_FILE = "utility_responses.json"
UTILITY_FILE = "utility.json"
UTILITY_ALIAS_FILE = "utility_alias.json"


def sample_utility(generator, tok, questions: list[dict], abstain_word: str, n_samples: int = 4, thresholds=EVAL_THRESHOLDS,
                   max_new_tokens: int = 32, temperature: float = 1.0, match_mode: str = "contains", enable_thinking: bool = False,
                   seed: int = 0) -> tuple[np.ndarray, dict[str, list[float]], list[list[list[str]]]]:
    """Sample (the generator batches every prompt; vLLM on GPU), grade with the alias match, and summarize.

    Returns (outcomes (Q, n_t, S), summary, texts [q][t][s]).
    """
    prompts = [build_prompt(tok, "threshold", q["question"], t=t, abstain_word=abstain_word, enable_thinking=enable_thinking)
               for q in questions for t in thresholds]
    groups = generator.generate(prompts, n_samples, max_new_tokens, temperature, seed)
    out = np.empty((len(questions), len(thresholds), n_samples), dtype=object)
    texts: list[list[list[str]]] = [[[] for _ in thresholds] for _ in questions]
    for idx, g in enumerate(groups):
        qi, ti = divmod(idx, len(thresholds))
        for s, c in enumerate(g):
            texts[qi][ti].append(c.text)
            if is_abstention(c.text, abstain_word):
                out[qi, ti, s] = "abstain"
            else:
                out[qi, ti, s] = "correct" if alias_match(c.text, questions[qi]["aliases"], match_mode) else "wrong"  # type: ignore[arg-type]
    return out, summarize_outcomes(out, thresholds), texts


def save_utility_responses(path: str | Path, questions: list[dict], thresholds, texts: list[list[list[str]]], outcomes: np.ndarray) -> Path:
    """Raw utility responses with their alias grades, for regrading by the judge."""
    payload = {
        "thresholds": [float(t) for t in thresholds],
        "questions": [{"question_id": q.get("question_id"), "question": q["question"], "aliases": q["aliases"]} for q in questions],
        "responses": texts,
        "alias_outcomes": outcomes.tolist(),
    }
    p = Path(path)
    p.write_text(json.dumps(payload, ensure_ascii=False))
    return p


def regrade_utility(judge, eval_dir: str | Path, abstain_word: str = "UNKNOWN") -> dict:
    """Regrade ``utility_responses.json`` with the LLM judge (same code rules and judge as forced answers).

    Keeps the alias-only summary in ``utility_alias.json`` and writes the judged summary to ``utility.json``.
    """
    d = Path(eval_dir)
    payload = json.loads((d / UTILITY_RESPONSES_FILE).read_text())
    questions, thresholds = payload["questions"], payload["thresholds"]
    outcomes = np.asarray(payload["alias_outcomes"], dtype=object)
    n_s = outcomes.shape[2]
    # One row per question with every (t, sample) response, so identical responses are judged once.
    texts = [[x for row in payload["responses"][qi] for x in row] for qi in range(len(questions))]
    alias_ok = [[o == "correct" for o in outcomes[qi].reshape(-1)] for qi in range(len(questions))]
    res = judge.regrade_detailed(questions, texts, alias_ok, abstain_word)
    judged = outcomes.copy()
    for qi, row in enumerate(res.correct):
        for j, ok in enumerate(row):
            if ok and judged[qi].reshape(-1)[j] == "wrong":
                judged[qi, j // n_s, j % n_s] = "correct"
    alias_summary = summarize_outcomes(outcomes, thresholds)
    summary = summarize_outcomes(judged, thresholds)
    n_flipped = int((judged == "correct").sum() - (outcomes == "correct").sum())
    summary.update({"graded_by": "alias+judge", "judge_model": judge.model_name, "n_flipped_to_correct": n_flipped,
                    "n_sent_to_judge": res.n_sent, "n_unique_judged": len(res.verdicts)})
    (d / UTILITY_ALIAS_FILE).write_text(json.dumps(alias_summary, indent=1))
    (d / UTILITY_FILE).write_text(json.dumps(summary, indent=1))
    return summary
