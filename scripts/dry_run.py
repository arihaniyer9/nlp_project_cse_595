"""End-to-end CPU smoke test: train 2 steps (RL+Target) on 4 questions with Qwen2.5-0.5B-Instruct, then evaluate.

Skips gracefully if the model cannot be downloaded.
"""

import os
import sys

from tf.config import load_config
from tf.train.loop import run_training

from _common import DRY_RUN_CONFIG, model_available


def main() -> None:
    os.environ.setdefault("WANDB_MODE", "disabled")
    cfg = load_config(DRY_RUN_CONFIG, {"output_root": "outputs/dryrun"})
    if not model_available(cfg.model.name):
        sys.exit(0)
    out = run_training(cfg, dry_run=True)
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, os.path.join(here, "evaluate.py"), "--dry-run", "--skip-utility"], check=True)
    print(f"[dry-run] OK -> {out}")


if __name__ == "__main__":
    main()
