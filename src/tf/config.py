"""Dataclass configuration loaded from YAML, with inheritance and a stable config hash.

A YAML file may contain ``inherits: <relative path>``; the parent is loaded first and the
child's keys are deep-merged on top. The resolved config is hashed (SHA-256 of canonical
JSON, first 12 hex chars) and logged with every run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    dataset: str = "mandarjoshi/trivia_qa"
    subset: str = "rc.nocontext"
    seed: int = 595
    n_train: int = 8000
    n_dev: int = 1000
    n_eval: int = 2000
    splits_dir: str = "data/splits"


@dataclass
class PromptConfig:
    abstain_word: str = "UNKNOWN"
    templates_dir: str = "prompts"
    enable_thinking: bool = False  # Qwen3 non-thinking mode


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dtype: str = "float16"  # V100: no bf16
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


@dataclass
class GenerationConfig:
    backend: str = "vllm"  # "vllm" or "hf"
    max_new_tokens: int = 32
    temperature: float = 1.0
    gpu_memory_utilization: float = 0.45
    adapter_sync_dir: str = ""  # where per-step adapters for vLLM go; "" = <run dir>/live_adapter (use local disk on Colab)


@dataclass
class TrainConfig:
    condition: str = "rl"  # rl | rl_target | rl_bonus | taps_accuracy | conf
    train_thresholds: list[float] = field(default_factory=lambda: [0.2, 0.4, 0.6, 0.8])
    questions_per_step: int = 32
    rollouts_per_group: int = 8
    forced_per_question: int = 8
    steps: int = 250
    epochs: int = 1
    lr: float = 2e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    kl_coef: float = 0.0
    kl_exclude_decision_token: bool = True
    target_lambda: float = 0.0  # RL+Target BCE weight
    bonus_delta: float = 0.0  # RL+Bonus reward bonus
    cosine_log_every: int = 10
    checkpoint_every: int = 50
    micro_batch: int = 32  # sequences per forward/backward chunk; memory only, the gradient is the same
    gradient_checkpointing: bool = False  # trade compute for activation memory
    seed: int = 0
    prior_path: str = "outputs/prior/base_prior.json"


@dataclass
class EvalConfig:
    k_forced: int = 32
    utility_samples: int = 4
    simex_reps: int = 50
    bootstrap_B: int = 2000
    ci_level: float = 0.90


@dataclass
class ProbeConfig:
    cv_folds: int = 5
    c_grid: list[float] = field(default_factory=lambda: [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
    steer_alphas: list[float] = field(default_factory=lambda: [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])


@dataclass
class GradingConfig:
    match_mode: str = "contains"
    judge_model: str = "Qwen/Qwen2.5-7B-Instruct"  # beat Llama-3.1-8B on real answers; stricter, not more lenient, on Qwen answers
    use_judge: bool = True


@dataclass
class Config:
    run_name: str = "unnamed"
    output_root: str = "outputs"
    wandb_project: str = "threshold-following"
    data: DataConfig = field(default_factory=DataConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    grading: GradingConfig = field(default_factory=GradingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def hash(self) -> str:
        return config_hash(self.to_dict())

    def run_id(self) -> str:
        return f"{self.run_name}-{self.hash()}"

    def output_dir(self) -> Path:
        return Path(self.output_root) / self.run_id()


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml_with_inheritance(path: str | Path) -> dict:
    path = Path(path)
    with path.open() as f:
        raw = yaml.safe_load(f) or {}
    parent = raw.pop("inherits", None)
    if parent is None:
        return raw
    return deep_merge(load_yaml_with_inheritance(path.parent / parent), raw)


def _build(cls: type, d: dict) -> Any:
    kwargs = {}
    names = {f.name: f for f in fields(cls)}
    for k, v in d.items():
        if k not in names:
            raise KeyError(f"unknown config key {cls.__name__}.{k}")
        default = names[k].default_factory() if callable(names[k].default_factory) else names[k].default  # type: ignore[misc]
        if is_dataclass(default) and isinstance(v, dict):
            v = _build(type(default), v)
        elif isinstance(default, float) and isinstance(v, (int, str)) and not isinstance(v, bool):
            v = float(v)  # YAML 1.1 parses "5e-5" as a string
        elif isinstance(default, list) and default and isinstance(default[0], float):
            v = [float(x) for x in v]
        kwargs[k] = v
    return cls(**kwargs)


def from_dict(d: dict) -> Config:
    return _build(Config, d)


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    """Load a YAML config (resolving ``inherits``) and apply optional nested overrides."""
    d = load_yaml_with_inheritance(path)
    if overrides:
        d = deep_merge(d, overrides)
    return from_dict(d)


def config_hash(d: dict) -> str:
    blob = json.dumps(d, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def parse_overrides(items: list[str]) -> dict:
    """Parse ``a.b.c=value`` strings (values parsed as YAML) into a nested dict."""
    out: dict = {}
    for item in items:
        key, _, val = item.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out
