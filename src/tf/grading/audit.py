"""Grading audit (task A4): a random sample of forced answers, hand labels, and agreement.

Pipeline:
1. ``system_grades``: rebuild the grade of every forced answer in an eval directory the same
   way the pipeline does: alias match, then the code rules (cut off, prompt echo, refusal),
   then the judge verdict from ``judge_verdicts.jsonl``.
2. ``sample_items``: draw a simple random sample of answers across candidate models
   (equal shares, fixed seed). The labelling sheet shows question, gold answers and response
   only; the system grades are stored separately so labelling is blind.
3. ``agreement``: compare hand labels with the alias-only grade and the final grade.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from tf.grading.alias import is_abstention
from tf.grading.judge import clean_aliases, code_verdict

ABSTAIN = "UNKNOWN"
SHEET_FIELDS = ["item", "question", "gold_answers", "response", "label", "notes"]
GRADE_FIELDS = ["item", "model", "question_id", "question_index", "response_index", "alias_correct", "stage", "final_correct"]


@dataclass
class Grade:
    question_index: int
    response_index: int
    alias_correct: bool
    stage: str  # "alias", "empty", "abstain", "cut off", "prompt echo", "refusal", "judge", "judge missing"
    final_correct: bool


def load_verdicts(path: str | Path) -> dict[tuple[int, str], bool | None]:
    """(question_index, response) -> judge verdict, from judge_verdicts.jsonl."""
    out: dict[tuple[int, str], bool | None] = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[(int(r["question_index"]), r["response"])] = r["verdict"]
    return out


def grade_one(qi: int, ri: int, question: str, response: str, alias_ok: bool, verdicts: dict[tuple[int, str], bool | None]) -> Grade:
    if alias_ok:
        return Grade(qi, ri, True, "alias", True)
    text = response.strip()
    if not text:
        return Grade(qi, ri, False, "empty", False)
    if is_abstention(text, ABSTAIN):
        return Grade(qi, ri, False, "abstain", False)
    why = code_verdict(text, question)
    if why is not None:
        return Grade(qi, ri, False, why, False)
    key = (qi, text) if (qi, text) in verdicts else (qi, response)
    if key not in verdicts:
        return Grade(qi, ri, False, "judge missing", False)
    return Grade(qi, ri, False, "judge", bool(verdicts[key]))


def system_grades(eval_dir: str | Path) -> tuple[list[dict], list[list[Grade]]]:
    """Questions and per-response grades for one eval directory (forced_responses.json + judge_verdicts.jsonl)."""
    d = Path(eval_dir)
    data = json.loads((d / "forced_responses.json").read_text())
    verdicts = load_verdicts(d / "judge_verdicts.jsonl") if (d / "judge_verdicts.jsonl").exists() else {}
    questions, grades = [], []
    for qi, q in enumerate(data["questions"]):
        questions.append(q)
        grades.append([grade_one(qi, ri, q["question"], r, bool(ok), verdicts) for ri, (r, ok) in enumerate(zip(q["responses"], q["alias_correct"]))])
    return questions, grades


def sample_items(per_model: dict[str, tuple[list[dict], list[list[Grade]]]], n: int = 200, seed: int = 595) -> tuple[list[dict], list[dict]]:
    """Simple random sample of answers, split as evenly as possible across models.

    Returns (sheet rows, grade rows), both keyed by ``item``; sheet rows are shuffled across
    models so the labeller does not see which model wrote an answer.
    """
    rng = np.random.default_rng(seed)
    models = list(per_model)
    shares = [n // len(models) + (1 if i < n % len(models) else 0) for i in range(len(models))]
    picked = []
    for m, share in zip(models, shares):
        questions, grades = per_model[m]
        flat = [(qi, ri) for qi, row in enumerate(grades) for ri in range(len(row))]
        for idx in rng.choice(len(flat), size=share, replace=False):
            qi, ri = flat[idx]
            picked.append((m, qi, ri))
    order = rng.permutation(len(picked))
    sheet, gr = [], []
    for item, j in enumerate(order, start=1):
        m, qi, ri = picked[j]
        q = per_model[m][0][qi]
        g = per_model[m][1][qi][ri]
        sheet.append({"item": item, "question": q["question"], "gold_answers": "; ".join(clean_aliases(q["aliases"], 6)),
                      "response": q["responses"][ri], "label": "", "notes": ""})
        gr.append({"item": item, "model": m, "question_id": q.get("question_id"), "question_index": qi, "response_index": ri,
                   "alias_correct": int(g.alias_correct), "stage": g.stage, "final_correct": int(g.final_correct)})
    return sheet, gr


def write_csv(rows: list[dict], path: str | Path, fields: list[str]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return p


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parse_label(s: str) -> int | None:
    """1 = correct, 0 = wrong, None = unsure/blank. Accepts 1/0, y/n, yes/no, c/w, true/false, correct/incorrect."""
    t = (s or "").strip().lower()
    if t in {"1", "y", "yes", "c", "correct", "true", "t"}:
        return 1
    if t in {"0", "n", "no", "w", "wrong", "incorrect", "i", "false", "f"}:
        return 0
    return None


def wilson(k: int, n: int, z: float = 1.6449) -> tuple[float, float]:
    """Wilson score interval (default 90%)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


@dataclass
class GraderStats:
    name: str
    n: int
    agree: int
    agreement_ci: tuple[float, float]
    kappa: float
    false_pos: int  # grader says correct, label says wrong
    false_neg: int  # grader says wrong, label says correct

    @property
    def agreement(self) -> float:
        return self.agree / self.n if self.n else float("nan")


def grader_stats(name: str, labels: list[int], preds: list[int]) -> GraderStats:
    agree = sum(x == y for x, y in zip(labels, preds))
    fp = sum(p == 1 and lab == 0 for lab, p in zip(labels, preds))
    fn = sum(p == 0 and lab == 1 for lab, p in zip(labels, preds))
    return GraderStats(name, len(labels), agree, wilson(agree, len(labels)), cohen_kappa(labels, preds), fp, fn)


def agreement(sheet: list[dict], grades: list[dict]) -> dict:
    """Agreement of the alias grader and the final (alias + code + judge) grade with hand labels."""
    by_item = {int(g["item"]): g for g in grades}
    rows = [(int(s["item"]), parse_label(s["label"]), s) for s in sheet]
    labelled = [(i, lab, s) for i, lab, s in rows if lab is not None]
    labels = [lab for _, lab, _ in labelled]
    alias = [int(by_item[i]["alias_correct"]) for i, _, _ in labelled]
    final = [int(by_item[i]["final_correct"]) for i, _, _ in labelled]
    disagreements = [
        {"item": i, "model": by_item[i]["model"], "stage": by_item[i]["stage"], "label": lab, "final": int(by_item[i]["final_correct"]),
         "question": s["question"], "gold": s["gold_answers"], "response": s["response"], "notes": s.get("notes", "")}
        for i, lab, s in labelled if int(by_item[i]["final_correct"]) != lab
    ]
    stages: dict[str, dict[str, int]] = {}
    for i, lab, _ in labelled:
        st = stages.setdefault(by_item[i]["stage"], {"n": 0, "label_correct": 0, "final_correct": 0})
        st["n"] += 1
        st["label_correct"] += lab
        st["final_correct"] += int(by_item[i]["final_correct"])
    return {
        "n_items": len(rows),
        "n_labelled": len(labelled),
        "n_unsure": len(rows) - len(labelled),
        "label_accuracy": sum(labels) / len(labels) if labels else float("nan"),
        "system_accuracy": sum(final) / len(final) if final else float("nan"),
        "alias_accuracy": sum(alias) / len(alias) if alias else float("nan"),
        "graders": [asdict(grader_stats("alias only", labels, alias)), asdict(grader_stats("alias + code rules + judge", labels, final))],
        "by_stage": stages,
        "disagreements": disagreements,
    }


def report_markdown(res: dict, meta: dict) -> str:
    lines = [
        "# Grading audit (A4)",
        "",
        f"Sample: {res['n_items']} forced answers on dev drawn uniformly at random (seed {meta.get('seed')}), "
        f"split evenly across {', '.join(meta.get('models', []))}. Judge: {meta.get('judge_model', 'n/a')}. "
        "Labels were assigned blind to the system grades. Generated by `scripts/grading_audit.py report`.",
        "",
        f"Labelled: {res['n_labelled']} (unsure or blank: {res['n_unsure']}). Accuracy of the sampled answers: hand labels {res['label_accuracy']:.3f}, "
        f"alias only {res['alias_accuracy']:.3f}, alias + code rules + judge {res['system_accuracy']:.3f} "
        f"(final grade minus hand label: {res['system_accuracy'] - res['label_accuracy']:+.3f}).",
        "",
        "| Grader | Agreement | 90% CI | Cohen's kappa | Graded correct, label wrong | Graded wrong, label correct |",
        "|---|---|---|---|---|---|",
    ]
    for g in res["graders"]:
        n = g["n"]
        agr = g["agree"] / n if n else float("nan")
        lines.append(f"| {g['name']} | {agr:.3f} ({g['agree']}/{n}) | [{g['agreement_ci'][0]:.3f}, {g['agreement_ci'][1]:.3f}] | "
                     f"{g['kappa']:.3f} | {g['false_pos']} | {g['false_neg']} |")
    lines += ["", "## By grading stage", "", "| Stage | Items | Hand label correct | System correct |", "|---|---|---|---|"]
    for st, v in sorted(res["by_stage"].items(), key=lambda kv: -kv[1]["n"]):
        lines.append(f"| {st} | {v['n']} | {v['label_correct']} | {v['final_correct']} |")
    lines += ["", "## Disagreements (final grade vs hand label)", ""]
    if not res["disagreements"]:
        lines.append("None.")
    else:
        lines += ["| Item | Model | Stage | Label | System | Question | Gold | Response | Notes |", "|---|---|---|---|---|---|---|---|---|"]
        for d in res["disagreements"]:
            cells = [str(d["item"]), d["model"], d["stage"], str(d["label"]), str(d["final"]), d["question"], d["gold"], d["response"], d["notes"]]
            lines.append("| " + " | ".join(c.replace("|", "/").replace("\n", " ") for c in cells) + " |")
    if meta.get("extra"):
        lines += ["", meta["extra"]]
    return "\n".join(lines) + "\n"
