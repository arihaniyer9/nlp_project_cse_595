"""Calibrate the RL+Bonus delta with a 30-step run (configs/sweeps/calibrate_delta.yaml).

Writes outputs/<run_id>/delta_calibration.json. Copy the delta into configs/rl_bonus.yaml
(by creating a new config file; never edit a config whose run has started).
"""

from tf.train.loop import run_training

from _common import ROOT, base_parser, model_available, resolve_config


def main() -> None:
    ap = base_parser(__doc__)
    ap.set_defaults(config=ROOT / "configs" / "sweeps" / "calibrate_delta.yaml")
    args = ap.parse_args()
    cfg = resolve_config(args)
    if args.dry_run:
        cfg.train.condition = "rl_bonus"
        cfg.train.bonus_delta = 0.1
        if not model_available(cfg.model.name):
            return
    run_training(cfg, dry_run=args.dry_run, calibrate_delta=True)


if __name__ == "__main__":
    main()
