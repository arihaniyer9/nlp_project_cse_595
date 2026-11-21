"""Check a judge model on the hand-labelled sanity set (src/tf/data/judge_sanity.json) before trusting it.

Every item is an alias mismatch with a known true label. Reports:
  false YES  - truly wrong responses the judge accepts (inflates p-hat: the dangerous error)
  missed     - truly correct responses the judge rejects
and prints each item, writes outputs/judge_sanity/<model>.json, and exits with code 1 if the
judge exceeds --max-false-yes or --max-missed (so a failing judge is obvious in the Slurm log).

Usage (Great Lakes, GPU):
    python scripts/judge_sanity.py --judge-model Qwen/Qwen2.5-7B-Instruct --compare
    python scripts/judge_sanity.py --judge-model meta-llama/Llama-3.1-8B-Instruct --compare
Local CPU (small models only):
    python scripts/judge_sanity.py --dry-run --judge-model Qwen/Qwen2.5-1.5B-Instruct
"""

import json
import sys
from pathlib import Path

from tf.grading.judge import JUDGE_PROMPTS, build_judge, run_sanity

from _common import ROOT, base_parser, model_available, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--judge-model", default=None, help="default: grading.judge_model (the dry run uses the 0.5B model)")
    ap.add_argument("--backend", choices=["vllm", "hf"], default=None, help="default: vllm (hf in the dry run)")
    ap.add_argument("--dtype", choices=["auto", "float16", "bfloat16"], default="auto")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--compare", action="store_true", help="also run the earlier prompt versions (v2, v1) for comparison")
    ap.add_argument("--max-false-yes", type=float, default=0.10, help="fail if the false-YES rate exceeds this")
    ap.add_argument("--max-missed", type=float, default=0.25, help="fail if the missed-correct rate exceeds this")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "judge_sanity")
    args = ap.parse_args()
    cfg = resolve_config(args)
    model_name = args.judge_model or (cfg.model.name if args.dry_run else cfg.grading.judge_model)
    if args.dry_run and not model_available(model_name):
        return

    backend = args.backend or ("hf" if args.dry_run else "vllm")
    judge = build_judge(model_name, backend, args.dtype, cpu=args.dry_run, gpu_memory_utilization=args.gpu_memory_utilization, verbose=False)
    prompts = list(JUDGE_PROMPTS.items()) if args.compare else [("current", JUDGE_PROMPTS["current"])]

    report, passed = {}, True
    for label, prompt in prompts:
        judge.prompt = prompt
        r = run_sanity(judge)
        report[label] = r
        print(f"\n=== {model_name} | prompt: {label} ===")
        for row in r["rows"]:
            print(f"  {'ok ' if row['ok'] else 'BAD'}  judge={row['raw'].strip()[:8]!r:10} truth={'correct' if row['truth'] else 'wrong':7}  "
                  f"[{row['kind']}] {row['response']!r}")
        print(f"  false YES {r['false_yes']}/{r['n_wrong']} ({r['false_yes_rate']:.0%})   missed {r['missed']}/{r['n_correct']} ({r['missed_rate']:.0%})   "
              f"unparseable {r['n_unparseable']}   accuracy {r['accuracy']:.0%}")
        if label == "current":
            passed = r["false_yes_rate"] <= args.max_false_yes and r["missed_rate"] <= args.max_missed

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{model_name.replace('/', '__')}.json"
    out.write_text(json.dumps({"backend": backend, "dtype": args.dtype, **report}, indent=1))
    verdict = "PASS" if passed else "FAIL"
    print(f"\n[judge-sanity] {verdict} (current prompt; limits: false YES <= {args.max_false_yes:.0%}, missed <= {args.max_missed:.0%}) -> {out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
