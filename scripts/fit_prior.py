"""Fit the beta-binomial prior to Base's correct counts on training questions (8 forced answers each).

Writes <out> (alpha, beta, n, model), base_train_k.npy (alias-graded counts) and
forced_responses.json (every answer with its alias grade) next to it. The saved answers let
scripts/judge.py --eval-dir <out dir> regrade them later, to measure how much the judge would
change the training labels without resampling.

Usage (GPU):
    python scripts/fit_prior.py --set model.name=Qwen/Qwen2.5-1.5B-Instruct --out outputs/prior/Qwen2.5-1.5B-Instruct/base_prior.json
"""

import json
from pathlib import Path

import numpy as np

from tf.data.prompts import build_prompt
from tf.eval.forced import RESPONSES_FILE, ForcedResult, save_forced_responses
from tf.grading.alias import alias_match
from tf.labels import fit_beta_binomial
from tf.train.generate import make_generator
from tf.train.model import load_base_model, load_tokenizer, pick_device

from _common import base_parser, model_available, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="vLLM share of the GPU (nothing else is loaded)")
    args = ap.parse_args()
    cfg = resolve_config(args)
    if args.dry_run and not model_available(cfg.model.name):
        return
    tok = load_tokenizer(cfg.model.name)
    if args.dry_run:
        from tf.data.splits import load_dryrun_questions

        qs = load_dryrun_questions()
        gen = make_generator("hf", model=load_base_model(cfg.model.name, "float32", pick_device(True)), tokenizer=tok)
    else:
        from tf.data.splits import load_questions

        qs = load_questions("train", cfg.data.splits_dir, cfg.data.dataset, cfg.data.subset)
        if cfg.generation.backend == "vllm":
            gen = make_generator("vllm", model_name=cfg.model.name, gpu_memory_utilization=args.gpu_memory_utilization,
                                 dtype=cfg.model.dtype, enable_lora=False, seed=595)
        else:
            gen = make_generator("hf", model=load_base_model(cfg.model.name, cfg.model.dtype, pick_device()), tokenizer=tok)
    prompts = [build_prompt(tok, "forced", q["question"], enable_thinking=cfg.prompt.enable_thinking) for q in qs]
    groups = gen.generate(prompts, args.n, cfg.generation.max_new_tokens, 1.0, seed=595)
    texts = [[c.text for c in g] for g in groups]
    alias_correct = [[alias_match(t, q["aliases"], cfg.grading.match_mode) for t in ts] for q, ts in zip(qs, texts)]
    k = np.array([sum(c) for c in alias_correct])
    prior = fit_beta_binomial(k, args.n)
    out = args.out or Path(cfg.train.prior_path if not args.dry_run else "outputs/dryrun/prior/base_prior.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"alpha": prior.alpha, "beta": prior.beta, "n": args.n, "n_questions": len(qs), "model": cfg.model.name,
                               "graded_by": "alias"}, indent=1))
    np.save(out.with_name("base_train_k.npy"), k)
    save_forced_responses(out.with_name(RESPONSES_FILE), qs, ForcedResult(k=k, K=args.n, responses=texts, alias_correct=alias_correct),
                          cfg.grading.match_mode)
    print(f"prior alpha={prior.alpha:.3f} beta={prior.beta:.3f} (mean p {prior.alpha / (prior.alpha + prior.beta):.3f}, "
          f"{len(qs)} questions) -> {out}")


if __name__ == "__main__":
    main()
