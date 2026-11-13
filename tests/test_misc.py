import numpy as np

from tf.eval.utility import summarize_outcomes
from tf.grading.judge import build_judge_prompt, parse_verdict
from tf.logging_utils import git_commit


def test_utility_summary():
    o = np.empty((2, 2, 2), dtype=object)
    o[:, 0, :] = [["correct", "abstain"], ["wrong", "correct"]]
    o[:, 1, :] = "abstain"
    s = summarize_outcomes(o, thresholds=(0.25, 0.75))
    assert s["answer_rate"] == [0.75, 0.0]
    assert np.isclose(s["acc_when_answering"][0], 2 / 3)
    # score at t=0.25: (1 + 0 - 1/3 + 1)/4 ; normalized = 0.75 * score
    assert np.isclose(s["normalized_score"][0], 0.75 * (2 - 1 / 3) / 4)
    assert np.isnan(s["acc_when_answering"][1])


def test_judge_helpers():
    p = build_judge_prompt("Q?", ["Paris", "City of Light"], " paris ")
    assert "Paris; City of Light" in p and "Response: paris" in p
    assert parse_verdict(" yes.") is True and parse_verdict("NO") is False and parse_verdict("maybe") is None


def test_git_commit_outside_repo(tmp_path):
    assert git_commit(tmp_path) == "unknown"
    (tmp_path / ".git" / "refs" / "heads").mkdir(parents=True)
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (tmp_path / ".git" / "refs" / "heads" / "main").write_text("abc123\n")
    assert git_commit(tmp_path) == "abc123"
