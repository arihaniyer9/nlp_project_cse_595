"""Regrade saved forced answers with the local LLM judge (run after scripts/evaluate.py).

For each eval directory: reads forced_responses.json, sends each distinct alias mismatch to the
judge once, then writes forced_k.npy (judged counts; alias-only counts kept in forced_k_alias.npy),
judge_verdicts.jsonl (every verdict), judge_meta.json (model, prompt, counts), and marks meta.json.
If the directory also has utility_responses.json (evaluate.py without --skip-utility), the utility
answers are regraded the same way: utility.json becomes judged, utility_alias.json keeps the alias grades.

Usage:
    python scripts/judge.py --eval-dir outputs/base-Qwen2.5-1.5B-Instruct/eval_dev [more dirs ...]
    python scripts/judge.py --eval-dir ... --judge-model Qwen/Qwen3-4B-Instruct-2507
    python scripts/judge.py --dry-run          # CPU: Qwen2.5-0.5B stands in for the judge

Run scripts/judge_sanity.py with the same --judge-model first to check the judge is trustworthy.
"""

from pathlib import Path

from tf.eval.utility import UTILITY_RESPONSES_FILE, regrade_utility
from tf.grading.judge import build_judge, regrade_eval_dir

from _common import base_parser, model_available, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--eval-dir", type=Path, nargs="+", default=None, help="directories containing forced_responses.json")
    ap.add_argument("--judge-model", default=None, help="default: grading.judge_model (the dry run uses the 0.5B model)")
    ap.add_argument("--backend", choices=["vllm", "hf"], default=None, help="default: vllm (hf in the dry run)")
    ap.add_argument("--dtype", choices=["auto", "float16", "bfloat16"], default="auto", help="auto: bf16 where supported (A40), else fp16 (V100)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="vLLM; the judge has the GPU to itself")
    args = ap.parse_args()
    cfg = resolve_config(args)
    model_name = args.judge_model or (cfg.model.name if args.dry_run else cfg.grading.judge_model)
    dirs = args.eval_dir or ([cfg.output_dir() / "eval"] if args.dry_run else None)
    if not dirs:
        ap.error("--eval-dir is required (except with --dry-run)")
    missing = [d for d in dirs if not (d / "forced_responses.json").exists()]
    if missing:
        ap.error(f"no forced_responses.json in: {', '.join(map(str, missing))} (run scripts/evaluate.py first)")
    if args.dry_run and not model_available(model_name):
        return

    backend = args.backend or ("hf" if args.dry_run else "vllm")
    judge = build_judge(model_name, backend, args.dtype, cpu=args.dry_run, gpu_memory_utilization=args.gpu_memory_utilization)
    for d in dirs:
        s = regrade_eval_dir(judge, d, cfg.prompt.abstain_word)
        print(f"[judge] {d}: {s['n_sent_to_judge']} mismatches ({s['n_unique_judged']} distinct) judged; "
              f"{s['n_flipped_to_correct']} flipped to correct; {s['n_unparseable_unique']} unparseable; "
              f"accuracy {s['accuracy_alias']:.3f} (alias) -> {s['accuracy_judged']:.3f} (judged)")
        if (d / UTILITY_RESPONSES_FILE).exists():
            u = regrade_utility(judge, d, cfg.prompt.abstain_word)
            print(f"[judge] {d}: utility answers: {u['n_sent_to_judge']} mismatches judged, {u['n_flipped_to_correct']} flipped to correct")


if __name__ == "__main__":
    main()
