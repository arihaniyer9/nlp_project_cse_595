"""Shared CLI helpers for scripts/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tf.config import Config, load_config, parse_overrides  # noqa: E402

DRY_RUN_CONFIG = ROOT / "configs" / "dryrun.yaml"


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. train.lr=5e-5")
    ap.add_argument("--dry-run", action="store_true", help="CPU smoke test with Qwen2.5-0.5B-Instruct and 4 bundled questions")
    return ap


def resolve_config(args) -> Config:
    path = DRY_RUN_CONFIG if args.dry_run else args.config
    overrides = parse_overrides(args.set)
    if args.dry_run:
        overrides.setdefault("output_root", "outputs/dryrun")
    return load_config(path, overrides)


def model_available(name: str) -> bool:
    """True if the model can be loaded (cached or downloadable); used to skip dry runs offline."""
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(name, allow_patterns=["config.json"])
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[dry-run] model {name} unavailable ({type(e).__name__}); skipping.")
        return False
