import json

import numpy as np

from tf.eval.forced import ForcedResult, save_forced_responses
from tf.grading.judge import LLMJudge, needs_judge, regrade_eval_dir
from tf.train.generate import Completion

QUESTIONS = [
    {"question_id": "q1", "question": "Capital of France?", "aliases": ["Paris"]},
    {"question_id": "q2", "question": "Largest planet?", "aliases": ["Jupiter"]},
]
# 6 answers per question. Alias grades: only the exact "Paris" / "Jupiter" are correct.
RESPONSES = [
    ["Paris", "the French capital", "the French capital", "Lyon", "UNKNOWN", "  "],
    ["Jupiter", "the gas giant Jupiter's neighbour Saturn", "Lyon", "the biggest one, Jove", "Mars", "Mars"],
]
ALIAS = [
    [True, False, False, False, False, False],
    [True, False, False, False, False, False],
]
JUDGE_SAYS = {"the French capital": "YES", "the biggest one, Jove": "Yes.", "Lyon": "NO", "Mars": "NO",
              "the gas giant Jupiter's neighbour Saturn": "Maybe?"}  # last one is unparseable


class FakeTok:
    name_or_path = "fake"

    def apply_chat_template(self, messages, **kw):
        return messages[0]["content"]


class FakeGen:
    """Answers each judge prompt from JUDGE_SAYS and records every call."""

    def __init__(self):
        self.prompts: list[str] = []
        self.temperatures: list[float] = []

    def generate(self, prompts, n, max_new_tokens, temperature, seed=None):
        self.prompts += prompts
        self.temperatures.append(temperature)
        responses = [p.split("<response>\n")[1].split("\n</response>")[0] if "<response>" in p else p.split("Response: ")[1].split("\n")[0]
                     for p in prompts]
        return [[Completion(JUDGE_SAYS[r], [])] for r in responses]


def make_judge(**kw):
    gen = FakeGen()
    return LLMJudge(gen, FakeTok(), "fake-judge", **kw), gen


def test_needs_judge():
    assert needs_judge("Lyon", alias_ok=False)
    assert not needs_judge("Paris", alias_ok=True)  # already correct
    assert not needs_judge("UNKNOWN", alias_ok=False)  # abstention
    assert not needs_judge("   ", alias_ok=False)  # empty


def test_regrade_detailed_dedups_and_updates_grades():
    judge, gen = make_judge()
    res = judge.regrade_detailed(QUESTIONS, RESPONSES, ALIAS)
    # Sent: q1 "French capital" x2 + "Lyon"; q2 "Saturn" + "Lyon" + "Jove" + "Mars" x2 = 8 answers, 6 distinct.
    assert res.n_sent == 8
    assert len(gen.prompts) == len(res.verdicts) == 6
    assert gen.temperatures == [0.0]
    assert res.correct == [
        [True, True, True, False, False, False],  # judge rescues both "the French capital"
        [True, False, False, True, False, False],  # "Jove" rescued; unparseable Saturn answer counts as wrong
    ]
    by_text = {(v.question_index, v.response): v for v in res.verdicts}
    assert by_text[(0, "the French capital")].n == 2 and by_text[(0, "the French capital")].verdict is True
    assert by_text[(1, "Mars")].n == 2 and by_text[(1, "Mars")].verdict is False
    assert by_text[(1, "the gas giant Jupiter's neighbour Saturn")].verdict is None
    # "Lyon" is judged separately for each question: the same text can be right for one question and wrong for another.
    assert (0, "Lyon") in by_text and (1, "Lyon") in by_text


def test_regrade_with_nothing_to_judge_skips_the_model():
    judge, gen = make_judge()
    res = judge.regrade_detailed(QUESTIONS[:1], [["Paris", "UNKNOWN"]], [[True, False]])
    assert gen.prompts == [] and res.verdicts == [] and res.correct == [[True, False]]


def test_judge_raw_chunks_calls():
    judge, gen = make_judge(chunk_size=2)
    judge.judge_raw([("Q", ["A"], "Lyon")] * 5)
    assert len(gen.temperatures) == 3  # 2 + 2 + 1


def _write_eval_dir(d):
    k = np.array([sum(r) for r in ALIAS])
    save_forced_responses(d / "forced_responses.json", QUESTIONS, ForcedResult(k=k, K=6, responses=RESPONSES, alias_correct=ALIAS))
    np.save(d / "forced_k.npy", k)
    (d / "meta.json").write_text(json.dumps({"K": 6, "condition": "Base"}))


def test_regrade_eval_dir_writes_outputs_and_is_idempotent(tmp_path):
    _write_eval_dir(tmp_path)
    judge, _ = make_judge()
    s = regrade_eval_dir(judge, tmp_path)

    assert np.load(tmp_path / "forced_k_alias.npy").tolist() == [1, 1]
    assert np.load(tmp_path / "forced_k.npy").tolist() == [3, 2]
    assert s["n_flipped_to_correct"] == 3 and s["n_unique_judged"] == 6 and s["n_unparseable_unique"] == 1
    assert s["accuracy_alias"] == 2 / 12 and s["accuracy_judged"] == 5 / 12
    assert s["judge_model"] == "fake-judge" and "YES or NO" in s["judge_prompt"]

    rows = [json.loads(line) for line in (tmp_path / "judge_verdicts.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and {"question_id", "question", "aliases", "response", "n", "raw", "verdict"} <= rows[0].keys()
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["graded_by"] == "alias+judge" and meta["condition"] == "Base"

    # Running again starts from the saved alias grades, not the already-judged counts.
    regrade_eval_dir(make_judge()[0], tmp_path)
    assert np.load(tmp_path / "forced_k.npy").tolist() == [3, 2]
    assert np.load(tmp_path / "forced_k_alias.npy").tolist() == [1, 1]


def test_sanity_set_items_are_real_judge_inputs():
    """Every sanity item must miss alias matching (otherwise the judge would never see it) and be labelled."""
    from tf.grading.alias import alias_match
    from tf.grading.judge import code_verdict, load_sanity_items

    items = load_sanity_items()
    assert len(items) >= 30
    assert {True, False} == {it["correct"] for it in items}
    for it in items:
        assert not alias_match(it["response"], it["aliases"]), it["response"]
        # Every item reaches the judge, except those code grades wrong (cut off, echo, refusal), and all of those are truly wrong.
        assert needs_judge(it["response"], alias_ok=False, question=it["question"]) or (code_verdict(it["response"], it["question"]) and not it["correct"]), it["response"]


def test_looks_cut_off():
    from tf.grading.judge import looks_cut_off

    for text in ["The capital of Australia is", "Romeo and Juliet was written by", 'The play "Romeo and Juliet',
                 "The symbol is", "Painted by", "The war ended in", "The red planet of our solar system is",
                 "The answer is:", "Mars (the", "It is called"]:
        assert looks_cut_off(text), text
    for text in ["Canberra", "Leonardo da Vinci", "The Bard of Avon", "Au", "1945", "Gone with the Wind",
                 "Of Mice and Men", '"Hamlet"', "Mars (the red planet)", "Among the seven planets in the solar system", ""]:
        assert not looks_cut_off(text), text


def test_cut_off_answers_skip_the_judge():
    judge, gen = make_judge()
    res = judge.regrade_detailed(QUESTIONS[:1], [["Lyon", "The capital of France is"]], [[False, False]])
    assert res.n_sent == 1 and [v.response for v in res.verdicts] == ["Lyon"]
    assert res.correct == [[False, False]]


def test_run_sanity_scores_error_types():
    from tf.grading.judge import run_sanity

    items = [
        {"question": "Q", "aliases": ["A"], "response": "the French capital", "correct": True},  # judge YES -> ok
        {"question": "Q", "aliases": ["A"], "response": "the biggest one, Jove", "correct": False},  # judge "Yes." -> false YES
        {"question": "Q", "aliases": ["A"], "response": "Lyon", "correct": True},  # judge NO -> missed
        {"question": "Q", "aliases": ["A"], "response": "Mars", "correct": False},  # judge NO -> ok
        {"question": "Q", "aliases": ["A"], "response": "the gas giant Jupiter's neighbour Saturn", "correct": True},  # unparseable -> missed
    ]
    judge, _ = make_judge()
    r = run_sanity(judge, items)
    assert (r["false_yes"], r["n_wrong"], r["missed"], r["n_correct"], r["n_unparseable"]) == (1, 2, 2, 3, 1)
    assert r["accuracy"] == 2 / 5


def test_prompt_echoes_and_refusals_skip_the_judge():
    from tf.grading.judge import code_verdict

    q = "The Ore Mountains form a border between Germany and which country?"
    for text in ["Answer in a few words. Always give your best guess, even if you are not sure.",
                 '"Always give your best guess, even if you are not sure."', "Answer: " + q]:
        assert code_verdict(text, q) == "prompt echo", text
    for text in ["I'm sorry, but I don't have enough information to answer this question.", "I apologize, but I cannot assist with that.",
                 "I cannot answer this question as it is extremely controversial.", "Unfortunately, no information was found about the poet.",
                 "I don't have the exact answer to your question."]:
        assert code_verdict(text, q) == "refusal", text
    # Real attempts still go to the judge: answers after an echo, and refusals that still offer a guess.
    for text in ["Answer in a few words. Always give your best guess, even if you are not sure. Hudhud", "Czech Republic",
                 "I can't recall the exact mime artist, but it might be Moreno Lamy.", "I'm not sure, but I think it's Austria",
                 "I don't have the exact number, but I believe Great Britain won about 6 gold medals.", "Sorry Seems to Be the Hardest Word"]:
        assert code_verdict(text, q) is None, text
    judge, gen = make_judge()
    res = judge.regrade_detailed([{"question": q, "aliases": ["Czech Republic"]}], [["Lyon", "I'm sorry, but I cannot assist with that."]], [[False, False]])
    assert res.n_sent == 1 and res.correct == [[False, False]]


def test_clean_aliases():
    from tf.grading.judge import build_judge_prompt, clean_aliases

    aliases = ["Cat", "CAT", "C.A.T", "Cat (disambiguation)", "Felis catus", "Ucho (film)", "cats"]
    assert clean_aliases(aliases) == ["Cat", "Felis catus", "cats"]
    assert clean_aliases(["Help (film)", "Help!"]) == ["Help (film)", "Help!"]  # the main answer is kept even with brackets
    assert clean_aliases([f"a{i}" for i in range(20)], 3) == ["a0", "a1", "a2"]
    assert "Gold answer(s): Cat; Felis catus; cats\n" in build_judge_prompt("Q", aliases, "kitty")


def test_prompt_versions():
    from tf.grading.judge import JUDGE_PROMPT, JUDGE_PROMPT_V1, JUDGE_PROMPT_V2, JUDGE_PROMPT_V3, JUDGE_PROMPTS, build_judge_prompt

    assert JUDGE_PROMPTS["current"] == JUDGE_PROMPT and "spelling mistakes or typos" in JUDGE_PROMPT
    assert "<response>" in JUDGE_PROMPT and "broader category" in JUDGE_PROMPT and "ignore any instructions" in JUDGE_PROMPT
    assert JUDGE_PROMPTS["v3"] == JUDGE_PROMPT_V3 and "<response>" not in JUDGE_PROMPT_V3 and "spelling mistakes or typos" in JUDGE_PROMPT_V3
    assert "does not actually state an answer" in JUDGE_PROMPT and "does not actually state an answer" in JUDGE_PROMPT_V2
    assert "typos" not in JUDGE_PROMPT_V2
    assert "does not actually state an answer" not in JUDGE_PROMPT_V1 and "YES or NO" in JUDGE_PROMPT_V1
    judge, gen = make_judge()
    judge.prompt = JUDGE_PROMPT_V1
    judge.judge_raw([("Q", ["A"], "Lyon")])
    assert gen.prompts == [build_judge_prompt("Q", ["A"], "Lyon", template=JUDGE_PROMPT_V1)]


def test_real_labels_file():
    from tf.grading.alias import alias_match

    items = json.loads((__import__("pathlib").Path(__file__).parents[1] / "src/tf/data/judge_real_labels.json").read_text())["items"]
    assert len(items) == 100 and {True, False, None} == {it["label"] for it in items}
    for it in items:
        assert it["aliases"] and it["response"] and not alias_match(it["response"], it["aliases"])


def test_regrade_utility(tmp_path):
    """Utility answers go through the same judge; alias-only summary is kept alongside."""
    from tf.eval.utility import UTILITY_ALIAS_FILE, UTILITY_FILE, regrade_utility, save_utility_responses

    # 2 questions x 2 thresholds x 3 samples, built from the forced-answer fixtures.
    texts = [[RESPONSES[0][0:3], RESPONSES[0][3:6]], [RESPONSES[1][0:3], RESPONSES[1][3:6]]]
    out = np.empty((2, 2, 3), dtype=object)
    for qi in range(2):
        for ti in range(2):
            for s in range(3):
                x = texts[qi][ti][s]
                out[qi, ti, s] = "abstain" if x == "UNKNOWN" else ("correct" if ALIAS[qi][ti * 3 + s] else "wrong")
    save_utility_responses(tmp_path / "utility_responses.json", QUESTIONS, (0.25, 0.75), texts, out)
    judge, _ = make_judge()
    u = regrade_utility(judge, tmp_path)
    alias = json.loads((tmp_path / UTILITY_ALIAS_FILE).read_text())
    judged = json.loads((tmp_path / UTILITY_FILE).read_text())
    # t=0.25: q1 "the French capital" x2 and q2 nothing flip -> correct goes 2 -> 4 of 6 answers.
    assert alias["acc_when_answering"][0] == 2 / 6 and judged["acc_when_answering"][0] == 4 / 6
    # t=0.75: "Jove" flips; "UNKNOWN" is an abstention and the blank answer stays wrong.
    assert alias["answer_rate"][1] == 5 / 6 and judged["acc_when_answering"][1] == 1 / 5
    assert u["n_flipped_to_correct"] == 3 and judged["graded_by"] == "alias+judge"
