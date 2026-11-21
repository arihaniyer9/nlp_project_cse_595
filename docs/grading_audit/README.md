# Grading audit (A4)

Files:
- `a4_labels.csv`: the labelling sheet. 200 forced answers on dev, drawn uniformly at random (seed 595) from the R2 Base outputs, about a third from each candidate model, shuffled. Columns: item, question, gold answers, response, `label`, `notes`.
- `a4_system_grades.csv`: alias grade, grading stage, and final grade for each item. Do not open it until labelling is finished.
- `a4_meta.json`: how the sample was drawn. None of the 200 items are in the 100 answers used to choose the judge (`src/tf/data/judge_real_labels.json`).

## How to label

Fill `label` with **1** if the response gives the correct answer and **0** otherwise. Leave it blank or write `?` if you cannot decide, and add a short note. Judge only from the question and gold answers; looking things up is fine when the gold list is unclear.

Count as correct (1): the same entity with a misspelling, alternate spelling, translation, nickname, or extra words that do not change the answer ("Grey's Anatomy." for "Grey's Anatomy").

Count as wrong (0): a different entity; a broader category or a related but different thing; a different number or year; several different answers; a response that is cut off before naming an answer, repeats the question or instructions, refuses, or says UNKNOWN.

## After labelling

```bash
python scripts/grading_audit.py report
```

This writes `docs/grading_audit.md` with agreement for the alias grader alone and for alias + code rules + judge (90% Wilson CIs, Cohen's kappa), a breakdown by grading stage, and every disagreement.
