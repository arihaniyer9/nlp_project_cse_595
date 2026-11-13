"""Train one condition (rl | rl_target | rl_bonus | taps_accuracy). Resumes from the latest checkpoint."""

from tf.train.loop import run_training

from _common import base_parser, model_available, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps (for testing)")
    args = ap.parse_args()
    cfg = resolve_config(args)
    if args.dry_run and not model_available(cfg.model.name):
        return
    out = run_training(cfg, dry_run=args.dry_run, max_steps=args.max_steps)
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
