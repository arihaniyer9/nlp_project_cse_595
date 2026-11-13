"""Cache last-token hidden states (all layers) on the probe prompt (and threshold prompts for transfer)."""

from pathlib import Path

from tf.probes.cache import cache_states
from tf.train.model import latest_checkpoint, load_base_model, load_tokenizer, pick_device

from _common import base_parser, model_available, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--splits", nargs="*", default=["train", "dev", "eval"])
    ap.add_argument("--transfer-thresholds", nargs="*", type=float, default=[0.25, 0.55, 0.85])
    args = ap.parse_args()
    cfg = resolve_config(args)
    if args.dry_run and not model_available(cfg.model.name):
        return
    tok = load_tokenizer(cfg.model.name)
    model = load_base_model(cfg.model.name, cfg.model.dtype, pick_device(args.dry_run))
    ck = None if args.base else (args.checkpoint or latest_checkpoint(cfg.output_dir()))
    if ck is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(Path(ck) / "adapter"))
    root = (Path(cfg.output_root) / f"base-{cfg.model.name.split('/')[-1]}" if args.base else cfg.output_dir()) / "probes"
    for split in (["dryrun"] if args.dry_run else args.splits):
        if args.dry_run:
            from tf.data.splits import load_dryrun_questions

            qs = load_dryrun_questions()
        else:  # TODO(gpu)
            from tf.data.splits import load_questions

            qs = load_questions(split, cfg.data.splits_dir, cfg.data.dataset, cfg.data.subset)
        p = cache_states(model, tok, qs, root / f"states_probe_{split}.npy", "probe", enable_thinking=cfg.prompt.enable_thinking)
        print(f"[probes] {p}")
        if split in ("eval", "dryrun"):
            for t in args.transfer_thresholds:
                cache_states(model, tok, qs, root / f"states_threshold{t}_{split}.npy", "threshold", t=t,
                             abstain_word=cfg.prompt.abstain_word, enable_thinking=cfg.prompt.enable_thinking)


if __name__ == "__main__":
    main()
