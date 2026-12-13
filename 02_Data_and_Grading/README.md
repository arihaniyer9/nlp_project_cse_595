# Step 2: data, environment and grading

[Project overview](../README.md) | Before: [Step 1, the proposal](../01_Proposal/) | After: [Step 3, model selection](../03_Model_Selection_Pilot/)

## Question

Can we build the data splits, run generation fast enough on a single GPU, and grade free-text answers reliably?

## Data

TriviaQA without context (`mandarjoshi/trivia_qa`, `rc.nocontext`). 8,000 training questions from the TriviaQA
training split, 1,000 dev and 2,000 evaluation questions from its validation split, seed 595. Validation questions
are deduplicated by normalized text and training questions that also appear in dev or eval are removed. The
question IDs are in [`../data/splits/`](../data/splits/) and are built by
[`../scripts/make_splits.py`](../scripts/make_splits.py).

## Code and results

| Folder | What it holds |
|---|---|
| [`environment_check/`](environment_check/) | Colab notebook and script that check vLLM generation and LoRA hot-loading on an L4. Hot-loaded adapters matched the training model on 8 of 8 prompts, and vLLM was 21 to 30 times faster than plain Hugging Face generation, so we kept it |
| [`judge_sanity/`](judge_sanity/) | Notebook that checks the LLM judge on known cases |
| [`forced_answers_and_prior/`](forced_answers_and_prior/) | Notebook that samples forced answers for the candidate models, grades them and fits the beta-binomial prior. `summary.json` has accuracy and the spread of per-question accuracy. `judge_compare/` holds the comparison of two judge models |
| [`grading_audit/`](grading_audit/), [`grading_audit.md`](grading_audit.md) | 200 hand-labelled answers and the agreement of the automatic grader with them |

Grading code: [`../src/tf/grading/`](../src/tf/grading/) (normalization, alias match, judge),
[`../scripts/judge.py`](../scripts/judge.py), [`../scripts/grading_audit.py`](../scripts/grading_audit.py).

## Results

- **Grader:** alias match, then deterministic rules, then an LLM judge on mismatches. It agrees with the human
  label on 97.5% of 200 answers (90% CI [0.950, 0.988]).
- **Judge model:** the preregistered judge, Llama-3.1-8B-Instruct, accepted 17 of 65 wrong answers. We switched to
  Qwen2.5-7B-Instruct, which accepted 6 and rejected none of the correct ones (a documented deviation).
- **Untrained Qwen2.5-3B-Instruct:** forced-answer accuracy 0.39 on training questions.
