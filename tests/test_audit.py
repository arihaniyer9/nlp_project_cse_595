import json

import pytest

from tf.grading.audit import (
    agreement,
    cohen_kappa,
    grade_one,
    parse_label,
    report_markdown,
    sample_items,
    system_grades,
    wilson,
)


def test_grade_one_stages():
    v = {(0, "Lyon"): False, (0, "Paris, France"): True}
    assert grade_one(0, 0, "Capital of France?", "Paris", True, v).stage == "alias"
    assert grade_one(0, 1, "Capital of France?", "  ", False, v).stage == "empty"
    assert grade_one(0, 2, "Capital of France?", "Unknown.", False, v).stage == "abstain"
    assert grade_one(0, 3, "Capital of France?", "The capital of France is", False, v).stage == "cut off"
    g = grade_one(0, 4, "Capital of France?", "Paris, France", False, v)
    assert (g.stage, g.final_correct) == ("judge", True)
    assert grade_one(0, 5, "Capital of France?", "Lyon", False, v).final_correct is False
    assert grade_one(0, 6, "Capital of France?", "Marseille", False, v).stage == "judge missing"


def _eval_dir(tmp_path, name, n_q=5, K=4):
    d = tmp_path / name
    d.mkdir()
    qs = [{"question_id": f"{name}{i}", "question": f"Q{i}?", "aliases": ["Ans"], "responses": ["Ans", "Nope", "Ans", "Other"][:K],
           "alias_correct": [True, False, True, False][:K]} for i in range(n_q)]
    (d / "forced_responses.json").write_text(json.dumps({"K": K, "questions": qs}))
    with (d / "judge_verdicts.jsonl").open("w") as f:
        for i in range(n_q):
            f.write(json.dumps({"question_index": i, "response": "Nope", "verdict": False}) + "\n")
            f.write(json.dumps({"question_index": i, "response": "Other", "verdict": True}) + "\n")
    return d


def test_sample_is_deterministic_balanced_and_blind(tmp_path):
    per = {m: system_grades(_eval_dir(tmp_path, m)) for m in ("a", "b", "c")}
    s1, g1 = sample_items(per, n=10, seed=1)
    s2, g2 = sample_items(per, n=10, seed=1)
    assert s1 == s2 and g1 == g2
    counts = {m: sum(r["model"] == m for r in g1) for m in per}
    assert sorted(counts.values()) == [3, 3, 4]
    assert all(set(r) == {"item", "question", "gold_answers", "response", "label", "notes"} for r in s1)  # no grades in the sheet
    assert [r["item"] for r in s1] == list(range(1, 11))


def test_agreement_metrics():
    sheet = [{"item": str(i), "label": lab, "question": "q", "gold_answers": "g", "response": "r", "notes": ""}
             for i, lab in enumerate(["1", "0", "1", "?", "0"], start=1)]
    grades = [{"item": str(i), "model": "m", "stage": st, "alias_correct": str(a), "final_correct": str(f)}
              for i, (st, a, f) in enumerate([("alias", 1, 1), ("judge", 0, 1), ("judge", 0, 1), ("judge", 0, 0), ("judge", 0, 0)], start=1)]
    res = agreement(sheet, grades)
    assert res["n_labelled"] == 4 and res["n_unsure"] == 1
    alias, final = res["graders"]
    assert (alias["agree"], alias["false_neg"], alias["false_pos"]) == (3, 1, 0)
    assert (final["agree"], final["false_pos"]) == (3, 1)
    assert [d["item"] for d in res["disagreements"]] == [2]
    md = report_markdown(res, {"seed": 595, "models": ["m"], "judge_model": "J"})
    assert "Grading audit (A4)" in md and "| 2 | m | judge | 0 | 1 |" in md


def test_helpers():
    assert parse_label("Yes") == 1 and parse_label("0") == 0 and parse_label("?") is None and parse_label("") is None
    assert parse_label("correct") == 1 and parse_label(" Incorrect ") == 0
    lo, hi = wilson(90, 100)
    assert lo < 0.9 < hi and hi - lo < 0.12
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
