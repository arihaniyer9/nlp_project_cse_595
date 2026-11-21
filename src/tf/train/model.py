"""Model + tokenizer loading with LoRA, and checkpoint save/resume."""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch

from tf.config import Config


def pick_device(dry_run: bool = False) -> torch.device:
    if dry_run or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_base_model(name: str, dtype: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    if device.type == "cpu":
        torch_dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch_dtype)
    return model.to(device)


def load_policy(cfg: Config, device: torch.device, adapter_dir: str | Path | None = None):
    """Base model with a (new or loaded) LoRA adapter. Adapter weights are kept in fp32.

    TODO(gpu): confirm on V100 that fp16 base + fp32 LoRA params + GradScaler trains stably.
    """
    from peft import LoraConfig, PeftModel, get_peft_model

    base = load_base_model(cfg.model.name, cfg.model.dtype, device)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=cfg.model.lora_r,
            lora_alpha=cfg.model.lora_alpha,
            lora_dropout=cfg.model.lora_dropout,
            target_modules=list(cfg.model.lora_target_modules),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lcfg)
    for _n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if cfg.train.gradient_checkpointing:
        enable_gradient_checkpointing(model)
    return model


def enable_gradient_checkpointing(model) -> None:
    """Recompute activations in the backward pass instead of storing them (less memory, ~30% slower)."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def checkpoint_dir(out_dir: Path, step: int) -> Path:
    return out_dir / "checkpoints" / f"step_{step:05d}"


def latest_checkpoint(out_dir: Path) -> Path | None:
    ck = out_dir / "checkpoints"
    if not ck.exists():
        return None
    cands = sorted((p for p in ck.iterdir() if re.fullmatch(r"step_\d{5}", p.name) and (p / "state.pt").exists()), key=lambda p: p.name)
    return cands[-1] if cands else None


def save_checkpoint(out_dir: Path, step: int, model, optimizer, scaler, extra: dict) -> Path:
    d = checkpoint_dir(out_dir, step)
    d.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(d / "adapter")
    state = {
        "step": step,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
        "extra": extra,
    }
    # state.pt marks a checkpoint as complete (latest_checkpoint), so write it atomically: a run killed
    # mid-save (e.g. a Colab disconnect) must not leave a truncated state.pt that resume would pick up.
    tmp = d / "state.pt.tmp"
    torch.save(state, tmp)
    os.replace(tmp, d / "state.pt")
    (d / "meta.json").write_text(json.dumps({"step": step, **{k: v for k, v in extra.items() if isinstance(v, (int, float, str))}}, indent=1))
    return d


def load_checkpoint_state(d: Path, optimizer, scaler) -> dict:
    state = torch.load(d / "state.pt", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    return state
