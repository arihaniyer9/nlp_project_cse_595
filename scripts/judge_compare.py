"""Compare judge models and prompt versions on real answers, before rerunning the full judge.

Three checks per (judge model, prompt), all graded with the same code rules as a real regrade
(cut-off, prompt-echo and refusal responses are wrong without the judge):

  labelled - src/tf/data/judge_real_labels.json: 100 real answers that Llama-3.1-8B (prompt v3)
             flipped to correct, labelled by hand. false YES = judge accepts a truly wrong answer.
  real     - an earlier run's judge_verdicts.jsonl: every answer it said YES to, plus --n-no random
             answers it said NO to. Shows how often the new judge agrees, and estimates how many
             answers it would flip to correct over the whole eval dir.
  sanity   - src/tf/data/judge_sanity.json (hand-written cases).

Writes <out>/<model>.json (the numbers and every verdict) and prints a summary. Run once per judge
model (vLLM needs a fresh process per model).

Usage (GPU):
    python scripts/judge_compare.py --judge-model Qwen/Qwen2.5-7B-Instruct \
        --verdicts outputs/base-Qwen2.5-1.5B-Instruct/eval_dev/judge_verdicts.jsonl --out outputs/judge_compare
"""

import json
import random
from pathlib import Path

from tf.grading.judge import JUDGE_PROMPTS, build_judge, code_verdict, parse_verdict, run_sanity

from _common import ROOT, base_parser, resolve_config

LABELS_FILE = ROOT / "src" / "tf" / "data" / "judge_real_labels.json"


def judge_items(judge, items: list[dict]) -> list[bool]:
    """Final verdict per item: False if code rules reject it, else the judge's (unparseable = False)."""
    why = [code_verdict(it["response"], it["question"]) for it in items]
    sent = [it for it, w in zip(items, why) if w is None]
    raws = iter(judge.judge_raw([(it["question"], it["aliases"], it["response"]) for it in sent]) if sent else [])
    return [False if w else bool(parse_verdict(next(raws))) for w in why]


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--verdicts", type=Path, required=True, help="judge_verdicts.jsonl from an earlier regrade")
    ap.add_argument("--labels", type=Path, default=LABELS_FILE)
    ap.add_argument("--prompts", nargs="+", default=["current", "v3"], choices=list(JUDGE_PROMPTS))
    ap.add_argument("--n-no", type=int, default=500, help="random earlier-NO answers to include")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "judge_compare")
    args = ap.parse_args()
    resolve_config(args)

    labelled = [it for it in json.loads(args.labels.read_text())["items"] if it["label"] is not None]
    old = [json.loads(line) for line in args.verdicts.read_text().splitlines()]
    old_yes = [r for r in old if r["verdict"] is True]
    old_no_all = [r for r in old if r["verdict"] is not True]
    old_no = random.Random(0).sample(old_no_all, min(args.n_no, len(old_no_all)))
    n_old_no_answers = sum(r["n"] for r in old_no_all)

    judge = build_judge(args.judge_model, "vllm", gpu_memory_utilization=args.gpu_memory_utilization, verbose=False)
    report = {"judge_model": args.judge_model, "verdicts_file": str(args.verdicts), "n_old_yes": len(old_yes), "n_old_no_sample": len(old_no)}
    for label in args.prompts:
        judge.prompt = JUDGE_PROMPTS[label]
        lab_v = judge_items(judge, labelled)
        yes_v = judge_items(judge, old_yes)
        no_v = judge_items(judge, old_no)
        san = run_sanity(judge)

        wrong = [v for it, v in zip(labelled, lab_v) if not it["label"]]
        right = [v for it, v in zip(labelled, lab_v) if it["label"]]
        no_yes_rate = sum(r["n"] for r, v in zip(old_no, no_v) if v) / max(sum(r["n"] for r in old_no), 1)  # answer-weighted
        r = {
            "labelled_false_yes": sum(wrong), "labelled_n_wrong": len(wrong),
            "labelled_missed": sum(not v for v in right), "labelled_n_correct": len(right),
            "old_yes_kept": sum(yes_v), "old_yes_kept_answers": sum(r["n"] for r, v in zip(old_yes, yes_v) if v),
            "old_yes_answers": sum(r["n"] for r in old_yes),
            "old_no_now_yes": sum(no_v), "old_no_now_yes_rate_answers": no_yes_rate,
            "est_flipped_answers": round(sum(r["n"] for r, v in zip(old_yes, yes_v) if v) + no_yes_rate * n_old_no_answers),
            "sanity_false_yes": san["false_yes"], "sanity_n_wrong": san["n_wrong"], "sanity_missed": san["missed"], "sanity_n_correct": san["n_correct"],
            "labelled_verdicts": lab_v,
            "changed": [{"question": it["question"], "aliases": it["aliases"][:5], "response": it["response"], "old": True, "new": v}
                        for it, v in zip(old_yes, yes_v) if not v][:300]
                       + [{"question": it["question"], "aliases": it["aliases"][:5], "response": it["response"], "old": False, "new": v}
                          for it, v in zip(old_no, no_v) if v],
        }
        report[label] = r
        print(f"\n=== {args.judge_model} | prompt {label} ===")
        print(f"  labelled real answers: false YES {r['labelled_false_yes']}/{r['labelled_n_wrong']}   missed {r['labelled_missed']}/{r['labelled_n_correct']}")
        print(f"  earlier YES kept: {r['old_yes_kept']}/{len(old_yes)} distinct ({r['old_yes_kept_answers']}/{r['old_yes_answers']} answers)")
        print(f"  earlier NO now YES: {r['old_no_now_yes']}/{len(old_no)} sampled ({no_yes_rate:.1%} of answers)")
        print(f"  estimated answers flipped to correct: {r['est_flipped_answers']} (earlier run: {r['old_yes_answers']})")
        print(f"  sanity set: false YES {r['sanity_false_yes']}/{r['sanity_n_wrong']}   missed {r['sanity_missed']}/{r['sanity_n_correct']}")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.judge_model.replace('/', '__')}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\n[judge-compare] -> {out}")


if __name__ == "__main__":
    main()
