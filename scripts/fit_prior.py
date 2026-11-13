"""Fit the beta-binomial prior to Base's correct counts on training questions (8 forced answers each)."""

import json
from pathlib import Path

import numpy as np

from tf.data.prompts import build_prompt
from tf.grading.alias import alias_match
from tf.labels import fit_beta_binomial
from tf.train.generate import make_generator
from tf.train.model import load_base_model, load_tokenizer, pick_device

from _common import base_parser, model_available, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = resolve_config(args)
    if args.dry_run and not model_available(cfg.model.name):
        return
    tok = load_tokenizer(cfg.model.name)
    if args.dry_run:
        from tf.data.splits import load_dryrun_questions

        qs = load_dryrun_questions()
        gen = make_generator("hf", model=load_base_model(cfg.model.name, "float32", pick_device(True)), tokenizer=tok)
    else:  # TODO(gpu)
        from tf.data.splits import load_questions

        qs = load_questions("train", cfg.data.splits_dir, cfg.data.dataset, cfg.data.subset)
        gen = make_generator(cfg.generation.backend, model=None, tokenizer=tok, model_name=cfg.model.name) if cfg.generation.backend == "vllm" \
            else make_generator("hf", model=load_base_model(cfg.model.name, cfg.model.dtype, pick_device()), tokenizer=tok)
    prompts = [build_prompt(tok, "forced", q["question"], enable_thinking=cfg.prompt.enable_thinking) for q in qs]
    groups = gen.generate(prompts, args.n, cfg.generation.max_new_tokens, 1.0, seed=595)
    k = np.array([sum(alias_match(c.text, q["aliases"], cfg.grading.match_mode) for c in g) for q, g in zip(qs, groups)])
    prior = fit_beta_binomial(k, args.n)
    out = args.out or Path(cfg.train.prior_path if not args.dry_run else "outputs/dryrun/prior/base_prior.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"alpha": prior.alpha, "beta": prior.beta, "n": args.n, "n_questions": len(qs), "model": cfg.model.name}, indent=1))
    np.save(out.with_name("base_train_k.npy"), k)
    print(f"prior alpha={prior.alpha:.3f} beta={prior.beta:.3f} -> {out}")


if __name__ == "__main__":
    main()
