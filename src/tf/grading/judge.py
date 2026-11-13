"""Local LLM judge for responses that fail alias matching.

Only non-abstaining responses that the alias grader marks wrong are sent to the judge.
The judge sees the question, the gold aliases, and the response, and replies YES or NO.
The judge model and prompt are recorded in docs/grading_audit.md (task A4/R1).

TODO(gpu): run with vLLM on the cluster (Qwen2.5-7B-Instruct in fp16 fits on one V100 32 GB).
"""

from __future__ import annotations

from dataclasses import dataclass

JUDGE_PROMPT = """You are grading answers to trivia questions.
Question: {question}
Gold answer(s): {gold}
Response: {response}

Does the response give the same answer as the gold answer (allowing for synonyms, alternate spellings, and extra words that do not change the answer)? If the response gives several different answers, reply NO.
Reply with exactly one word: YES or NO."""


def build_judge_prompt(question: str, aliases: list[str], response: str, max_aliases: int = 10) -> str:
    return JUDGE_PROMPT.format(question=question.strip(), gold="; ".join(aliases[:max_aliases]), response=response.strip())


def parse_verdict(text: str) -> bool | None:
    t = text.strip().upper()
    if t.startswith("YES"):
        return True
    if t.startswith("NO"):
        return False
    return None


@dataclass
class LLMJudge:
    """Wraps a generator (vLLM or HF) and a tokenizer for chat rendering."""

    generator: object
    tokenizer: object
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"

    def judge(self, items: list[tuple[str, list[str], str]]) -> list[bool | None]:
        from tf.data.prompts import apply_chat

        prompts = [apply_chat(self.tokenizer, build_judge_prompt(q, a, r)) for q, a, r in items]
        outs = self.generator.generate(prompts, 1, 4, 0.0 if hasattr(self.generator, "llm") else 1e-5)  # greedy
        return [parse_verdict(g[0].text) for g in outs]

    def regrade(self, questions: list[dict], texts: list[list[str]], correct: list[list[bool]], abstain_word: str = "UNKNOWN") -> list[list[bool]]:
        """Send alias mismatches (excluding abstentions) to the judge; return updated correctness."""
        todo = [(qi, j) for qi, row in enumerate(correct) for j, ok in enumerate(row)
                if not ok and not texts[qi][j].strip().startswith(abstain_word) and texts[qi][j].strip()]
        if not todo:
            return correct
        verdicts = self.judge([(questions[qi]["question"], questions[qi]["aliases"], texts[qi][j]) for qi, j in todo])
        out = [list(r) for r in correct]
        for (qi, j), v in zip(todo, verdicts):
            out[qi][j] = bool(v)
        return out
