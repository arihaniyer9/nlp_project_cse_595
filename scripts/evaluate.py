"""Evaluate one model (Base or a checkpoint) on the eval (or dev) split.

Writes outputs/<run_id>/eval[_<split>]/: answer_probs.npy (Q,10), forced_k.npy (Q,), forced_responses.json
(raw forced answers + alias grades), m_q.npy, utility.json and utility_responses.json (raw utility answers), meta.json.
"""

import gc
import json
from pathlib import Path

import numpy as np
import torch

from tf import EVAL_THRESHOLDS
from tf.data.prompts import abstain_token_id
from tf.eval.answer_probs import answer_probs, threshold_free_log_odds
from tf.eval.forced import RESPONSES_FILE, forced_answers, save_forced_responses
from tf.eval.utility import UTILITY_FILE, UTILITY_RESPONSES_FILE, sample_utility, save_utility_responses
from tf.train.generate import make_generator
from tf.train.model import latest_checkpoint, load_base_model, load_tokenizer, pick_device

from _common import base_parser, model_available, resolve_config


def load_hf_model(cfg, device, ck):
    model = load_base_model(cfg.model.name, cfg.model.dtype, device)
    if ck is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(Path(ck) / "adapter"))
    return model.eval()


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--checkpoint", type=Path, default=None, help="checkpoint dir (with adapter/); default: latest of the run, or Base if none")
    ap.add_argument("--base", action="store_true", help="evaluate the untrained model")
    ap.add_argument("--split", default="eval", choices=["train", "dev", "eval"], help="train: forced answers for probe targets (use --k-forced 8 --skip-utility)")
    ap.add_argument("--k-forced", type=int, default=None, help="override K without changing the run ID (8 for the train split)")
    ap.add_argument("--condition", default=None, help="label stored in meta.json (Base, RL, RL+Target, ...)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-utility", action="store_true")
    ap.add_argument("--backend", choices=["vllm", "hf"], default=None, help="sampling backend (default: generation.backend; the dry run always uses hf)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6, help="vLLM share of the GPU (the HF model is freed before vLLM starts; kept below 0.85 in case it is not fully released)")
    args = ap.parse_args()
    cfg = resolve_config(args)
    run_dir = cfg.output_dir()  # fixed before eval-only overrides
    if args.k_forced is not None:
        cfg.eval.k_forced = args.k_forced
    if args.dry_run and not model_available(cfg.model.name):
        return
    backend = "hf" if args.dry_run else (args.backend or cfg.generation.backend)
    device = pick_device(args.dry_run)
    tok = load_tokenizer(cfg.model.name)
    ck = None if args.base else (args.checkpoint or latest_checkpoint(run_dir))
    need_hf = args.split != "train" or backend == "hf"  # answer probabilities (or HF sampling) need the HF model
    model = load_hf_model(cfg, device, ck) if need_hf else None
    if args.dry_run:
        from tf.data.splits import load_dryrun_questions

        qs = load_dryrun_questions()
    else:
        from tf.data.splits import load_questions

        qs = load_questions(args.split, cfg.data.splits_dir, cfg.data.dataset, cfg.data.subset)
    aid = abstain_token_id(tok, cfg.prompt.abstain_word)
    out = run_dir / ("eval" if args.split == "eval" else f"eval_{args.split}")
    if args.base:
        out = Path(cfg.output_root) / f"base-{cfg.model.name.split('/')[-1]}" / out.name
    out.mkdir(parents=True, exist_ok=True)

    a = None
    if args.split != "train":  # train split only needs forced answers (probe targets)
        a = answer_probs(model, tok, qs, aid, cfg.prompt.abstain_word, enable_thinking=cfg.prompt.enable_thinking)
        np.save(out / "answer_probs.npy", a)
        np.save(out / "m_q.npy", threshold_free_log_odds(model, tok, qs, aid, cfg.prompt.enable_thinking))
    if backend == "vllm":
        # Free the HF model first: sampling only needs vLLM, and the GPU memory is better spent on its KV cache.
        del model
        gc.collect()
        torch.cuda.empty_cache()
        gen = make_generator("vllm", model_name=cfg.model.name, gpu_memory_utilization=args.gpu_memory_utilization,
                             dtype=cfg.model.dtype, enable_lora=ck is not None, seed=args.seed)
        if ck is not None:
            gen.sync_adapter(Path(ck) / "adapter", 0)
    else:
        gen = make_generator("hf", model=model, tokenizer=tok)
    fr = forced_answers(gen, tok, qs, cfg.eval.k_forced, cfg.generation.max_new_tokens, 1.0, cfg.grading.match_mode, cfg.prompt.enable_thinking, args.seed)
    np.save(out / "forced_k.npy", fr.k)
    save_forced_responses(out / RESPONSES_FILE, qs, fr, cfg.grading.match_mode)  # raw text, for regrading by scripts/judge.py
    if not args.skip_utility and args.split != "train":
        outcomes, util, texts = sample_utility(gen, tok, qs, cfg.prompt.abstain_word, cfg.eval.utility_samples, EVAL_THRESHOLDS,
                                               cfg.generation.max_new_tokens, 1.0, cfg.grading.match_mode, cfg.prompt.enable_thinking, args.seed)
        util["graded_by"] = "alias"  # scripts/judge.py regrades it with the judge
        (out / UTILITY_FILE).write_text(json.dumps(util, indent=1))
        save_utility_responses(out / UTILITY_RESPONSES_FILE, qs, EVAL_THRESHOLDS, texts, outcomes)
    meta = {"K": cfg.eval.k_forced, "condition": args.condition or ("Base" if args.base else cfg.train.condition), "seed": args.seed,
            "checkpoint": str(ck) if ck else None, "split": args.split, "n_questions": len(qs), "run_id": run_dir.name,
            "model": cfg.model.name, "backend": backend}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    rates = np.round(a.mean(0), 3).tolist() if a is not None else "n/a"
    print(f"[eval] mean answer prob by t: {rates}  forced acc: {fr.p_hat.mean():.3f}  -> {out}")


if __name__ == "__main__":
    main()
