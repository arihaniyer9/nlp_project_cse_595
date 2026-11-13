"""Sampling backends: vLLM with LoRA hot-loading (primary) and Hugging Face (fallback).

Both expose ``generate(prompts, n, max_new_tokens, temperature, seed)`` returning, per
prompt, a list of ``n`` :class:`Completion` objects. Prompts are already chat-rendered
strings (see :mod:`tf.data.prompts`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch


@dataclass
class Completion:
    text: str
    token_ids: list[int]


class Generator(Protocol):
    def generate(self, prompts: list[str], n: int, max_new_tokens: int, temperature: float, seed: int | None = None) -> list[list[Completion]]: ...

    def sync_adapter(self, adapter_dir: str | Path, step: int) -> None: ...


class HFGenerator:
    """Sampling with ``model.generate`` on the training model itself (always in sync)."""

    def __init__(self, model, tokenizer, batch_size: int = 64):
        self.model = model
        self.tok = tokenizer
        self.batch_size = batch_size
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

    def sync_adapter(self, adapter_dir: str | Path, step: int) -> None:  # noqa: ARG002 - same weights
        return None

    @torch.no_grad()
    def generate(self, prompts: list[str], n: int, max_new_tokens: int, temperature: float, seed: int | None = None) -> list[list[Completion]]:
        if seed is not None:
            torch.manual_seed(seed)
        was_training = self.model.training
        self.model.eval()
        out: list[list[Completion]] = []
        per_batch = max(1, self.batch_size // n)
        device = next(self.model.parameters()).device
        for i in range(0, len(prompts), per_batch):
            chunk = prompts[i : i + per_batch]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            gen = self.model.generate(
                **enc,
                do_sample=True,
                temperature=temperature,
                top_p=1.0,
                top_k=0,
                max_new_tokens=max_new_tokens,
                num_return_sequences=n,
                pad_token_id=self.tok.pad_token_id,
            )
            new = gen[:, enc["input_ids"].shape[1]:]
            for j in range(len(chunk)):
                group = []
                for r in range(n):
                    ids = new[j * n + r].tolist()
                    ids = _strip_after_eos(ids, self.tok)
                    group.append(Completion(text=self.tok.decode(ids, skip_special_tokens=True), token_ids=ids))
                out.append(group)
        if was_training:
            self.model.train()
        return out


def _strip_after_eos(ids: list[int], tok) -> list[int]:
    stops = {tok.eos_token_id, tok.pad_token_id}
    stops |= set(getattr(tok, "additional_special_tokens_ids", []) or [])
    im_end = tok.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in tok.get_vocab() else None
    if im_end is not None:
        stops.add(im_end)
    for k, t in enumerate(ids):
        if t in stops:
            return ids[: k + 1] if t == im_end or t == tok.eos_token_id else ids[:k]
    return ids


class VLLMGenerator:  # pragma: no cover - requires GPU + vllm
    """vLLM engine with the base model; the current LoRA adapter is hot-loaded per step.

    TODO(gpu): verify on V100 (compute capability 7.0): vLLM needs ``dtype="half"``, and
    recent vLLM releases may require ``enforce_eager=True`` on Volta. If vLLM fails, set
    ``generation.backend: hf`` and ``train.rollouts_per_group: 4`` (see RUNBOOK.md).
    """

    def __init__(self, model_name: str, max_lora_rank: int = 16, gpu_memory_utilization: float = 0.45, dtype: str = "half", max_model_len: int = 1024, seed: int = 0):
        from vllm import LLM

        self.llm = LLM(
            model=model_name,
            enable_lora=True,
            max_lora_rank=max_lora_rank,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            max_model_len=max_model_len,
            enforce_eager=True,  # TODO(gpu): try without on V100 once verified
            seed=seed,
        )
        self.tok = self.llm.get_tokenizer()
        self.lora_request = None

    def sync_adapter(self, adapter_dir: str | Path, step: int) -> None:
        """Hot-load the adapter saved at ``adapter_dir`` under a fresh LoRA id (ids must change)."""
        from vllm.lora.request import LoRARequest

        self.lora_request = LoRARequest(f"step{step}", step + 1, str(adapter_dir))

    def generate(self, prompts: list[str], n: int, max_new_tokens: int, temperature: float, seed: int | None = None) -> list[list[Completion]]:
        from vllm import SamplingParams

        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_new_tokens, seed=seed)
        outs = self.llm.generate(prompts, sp, lora_request=self.lora_request, use_tqdm=False)
        return [[Completion(text=c.text, token_ids=list(c.token_ids)) for c in o.outputs] for o in outs]


def make_generator(backend: str, model=None, tokenizer=None, model_name: str | None = None, **kw) -> Generator:
    if backend == "hf":
        return HFGenerator(model, tokenizer)
    if backend == "vllm":
        return VLLMGenerator(model_name, **kw)
    raise ValueError(f"unknown generation backend {backend!r}")
