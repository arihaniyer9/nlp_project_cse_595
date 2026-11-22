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

## Findings (2026-11-22)

Full report: [../grading_audit.md](../grading_audit.md). All 200 items labelled by Arihan (none unsure).

- The final grade (alias + code rules + judge) agrees with the hand label on 195/200 answers: 0.975, 90% CI [0.950, 0.988], Cohen's kappa 0.948. The alias grader alone also agrees on 195/200.
- Accuracy of the sampled answers is 0.400 by hand label and 0.415 by the final grade, so grading overstates accuracy by about 1.5 points on this sample.
- Errors of the final grade: 4 graded correct but labelled wrong, 1 the reverse.
  - Alias "contains" match accepted 2 responses that list several answers, one of them gold ("Albert Einstein and Benjamin Franklin"; "Alphabet Records (The Supremes) & Motown Records (The Jackson 5)").
  - The judge accepted 2 related but wrong answers ("40,000" for 40 million metres; "Chablis, France" for Burgundy).
  - The judge rejected "Gold." for the colour of Galliano (gold answer yellow); labelled correct, borderline.
- Of the 116 items sent to the judge, 3 were correct by hand label; the judge marked 4 correct, 2 of them wrong. The code rules (4 cut off, 1 abstain) agreed with the labels.
- Possible fixes are listed as open issue 22 in `Kushagra_Tasks/Issues_in_Repo.md`; any change is a Deviation and should be measured on fresh answers, not this sample.

