import json

import numpy as np
import pytest

from tf.eval.forced import forced_answers, load_forced_responses, save_forced_responses
from tf.train.generate import Completion

QUESTIONS = [
    {"question_id": "q1", "question": "Capital of France?", "aliases": ["Paris"]},
    {"question_id": "q2", "question": "Largest planet?", "aliases": ["Jupiter"]},
]
ANSWERS = {
    "Capital of France?": ["Paris", "It is Paris", "Lyon", "the French capital"],
    "Largest planet?": ["Saturn", "Jupiter", "Mars", "Venus"],
}


class FakeTok:
    name_or_path = "fake"

    def apply_chat_template(self, messages, **kw):
        return messages[0]["content"]


class FakeGen:
    """Returns the scripted answers for whichever question appears in the prompt."""

    def generate(self, prompts, n, max_new_tokens, temperature, seed=None):
        out = []
        for p in prompts:
            q = next(q for q in ANSWERS if q in p)
            out.append([Completion(a, []) for a in ANSWERS[q][:n]])
        return out


def test_forced_answers_keeps_alias_grades():
    fr = forced_answers(FakeGen(), FakeTok(), QUESTIONS, K=4)
    assert fr.alias_correct == [[True, True, False, False], [False, True, False, False]]
    assert fr.k.tolist() == [2, 1]
    assert np.allclose(fr.p_hat, [0.5, 0.25])


def test_save_load_roundtrip(tmp_path):
    fr = forced_answers(FakeGen(), FakeTok(), QUESTIONS, K=4)
    path = save_forced_responses(tmp_path / "eval" / "forced_responses.json", QUESTIONS, fr)
    raw = json.loads(path.read_text())
    assert raw["K"] == 4 and raw["match_mode"] == "contains"
    assert raw["questions"][0]["responses"][3] == "the French capital"  # the case the judge should rescue

    qs, back = load_forced_responses(path)
    assert qs == QUESTIONS
    assert back.K == 4 and back.k.tolist() == fr.k.tolist()
    assert back.responses == fr.responses and back.alias_correct == fr.alias_correct


def test_load_rejects_wrong_number_of_responses(tmp_path):
    fr = forced_answers(FakeGen(), FakeTok(), QUESTIONS, K=4)
    path = save_forced_responses(tmp_path / "r.json", QUESTIONS, fr)
    raw = json.loads(path.read_text())
    raw["questions"][1]["responses"].pop()
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="exactly K"):
        load_forced_responses(path)
