"""Run logging: config hash and git commit to Weights & Biases (if enabled) and a local JSONL."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from tf.config import Config


def git_commit(repo_root: str | Path | None = None) -> str:
    """Current commit hash read from .git (no subprocess); "unknown" outside a repository."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    git = root / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head.split(" ", 1)[1]
            ref_file = git / ref
            if ref_file.exists():
                return ref_file.read_text().strip()
            packed = git / "packed-refs"
            for line in packed.read_text().splitlines() if packed.exists() else []:
                if line.endswith(" " + ref):
                    return line.split(" ", 1)[0]
            return "unknown"
        return head
    except OSError:
        return "unknown"


class RunLogger:
    """Logs metrics to ``<out_dir>/metrics.jsonl`` and, unless disabled, to W&B."""

    def __init__(self, cfg: Config, out_dir: Path, use_wandb: bool = True, job_type: str = "train"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.meta = {"config_hash": cfg.hash(), "git_commit": git_commit(), "run_id": cfg.run_id(), "job_type": job_type}
        (self.out_dir / "config.json").write_text(json.dumps({**self.meta, "config": cfg.to_dict()}, indent=1))
        self.path = self.out_dir / "metrics.jsonl"
        self.wandb = None
        if use_wandb and os.environ.get("WANDB_MODE") != "disabled":
            try:
                import wandb

                self.wandb = wandb.init(project=cfg.wandb_project, name=cfg.run_id(), id=cfg.run_id(), resume="allow",
                                        config={**cfg.to_dict(), **self.meta}, job_type=job_type, dir=str(self.out_dir))
            except Exception as e:  # noqa: BLE001 - logging must never kill a run
                print(f"[logger] W&B disabled: {e}")

    def log(self, metrics: dict, step: int) -> None:
        rec = {"step": step, "time": time.time(), **metrics}
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def finish(self) -> None:
        if self.wandb is not None:
            self.wandb.finish()
