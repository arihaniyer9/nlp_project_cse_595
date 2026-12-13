"""Grading audit (A4): draw the 200-item sample, then compute agreement once it is labelled.

Step 1 (done 2026-11-21 on the R2 Base dev outputs):
    python scripts/grading_audit.py sample \
      --eval-dir Qwen/Qwen2.5-1.5B-Instruct <R2>/base-Qwen2.5-1.5B-Instruct/eval_dev \
      --eval-dir Qwen/Qwen2.5-3B-Instruct <R2>/base-Qwen2.5-3B-Instruct/eval_dev \
      --eval-dir Qwen/Qwen3-4B <R2>/base-Qwen3-4B/eval_dev

    Writes 02_Data_and_Grading/grading_audit/a4_labels.csv (the labelling sheet: question, gold answers,
    response, empty label column) and 02_Data_and_Grading/grading_audit/a4_system_grades.csv (alias grade,
    grading stage, final grade per item; do not open while labelling).

Step 2: fill the `label` column in a4_labels.csv with 1 (correct) or 0 (wrong); leave it blank
or write "?" if unsure, and use `notes` for anything worth recording. Then:
    python scripts/grading_audit.py report
which writes 02_Data_and_Grading/grading_audit.md.
"""

import argparse
import json
from pathlib import Path

from tf.grading.audit import (
    GRADE_FIELDS,
    SHEET_FIELDS,
    agreement,
    read_csv,
    report_markdown,
    sample_items,
    system_grades,
    write_csv,
)

from _common import ROOT

AUDIT_DIR = ROOT / "02_Data_and_Grading" / "grading_audit"
EXTRA = ("Rohit's separate set of 100 hand labels (`src/tf/data/judge_real_labels.json`) covers only answers that an earlier "
         "judge flipped to correct, so it measures judge precision on flips; this random sample measures overall grading accuracy.")


def cmd_sample(args) -> None:
    per_model = {m: system_grades(d) for m, d in args.eval_dir}
    judge_models = set()
    for _, d in args.eval_dir:
        jm = Path(d) / "judge_meta.json"
        if jm.exists():
            judge_models.add(json.loads(jm.read_text()).get("judge_model"))
    sheet, grades = sample_items(per_model, n=args.n, seed=args.seed)
    write_csv(sheet, AUDIT_DIR / "a4_labels.csv", SHEET_FIELDS)
    write_csv(grades, AUDIT_DIR / "a4_system_grades.csv", GRADE_FIELDS)
    tune = json.loads((ROOT / "src" / "tf" / "data" / "judge_real_labels.json").read_text())["items"]
    tune_keys = {(t["question_id"], t["response"].strip()) for t in tune}
    overlap = [g["item"] for g, s in zip(grades, sheet) if (g["question_id"], s["response"].strip()) in tune_keys]
    meta = {"seed": args.seed, "n": args.n, "models": [m for m, _ in args.eval_dir], "judge_model": ", ".join(sorted(j for j in judge_models if j)),
            "source": "R2 Base forced answers on dev (K = 32), forced prompt as amended 2026-11-19",
            "items_overlapping_judge_tuning_set": overlap}
    (AUDIT_DIR / "a4_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    stages: dict[str, int] = {}
    for g in grades:
        stages[g["stage"]] = stages.get(g["stage"], 0) + 1
    print(f"wrote {len(sheet)} items to {AUDIT_DIR}; stages in sample: {stages}")


def cmd_report(args) -> None:
    sheet = read_csv(AUDIT_DIR / "a4_labels.csv")
    grades = read_csv(AUDIT_DIR / "a4_system_grades.csv")
    meta = json.loads((AUDIT_DIR / "a4_meta.json").read_text())
    meta["extra"] = EXTRA
    res = agreement(sheet, grades)
    if res["n_labelled"] == 0:
        raise SystemExit("no labels yet: fill the `label` column in 02_Data_and_Grading/grading_audit/a4_labels.csv")
    out = ROOT / "02_Data_and_Grading" / "grading_audit.md"
    out.write_text(report_markdown(res, meta))
    print(out.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--eval-dir", nargs=2, action="append", metavar=("MODEL", "DIR"), required=True)
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--seed", type=int, default=595)
    s.set_defaults(func=cmd_sample)
    r = sub.add_parser("report")
    r.set_defaults(func=cmd_report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
