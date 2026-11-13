"""Cache hidden states at the last prompt token, all layers.

Saved as float16 ``.npy`` arrays of shape (Q, n_layers + 1, d) (index 0 = embeddings) under
``outputs/<run_id>/probes/states_<prompt>_<split>.npy``. Cached activations are never committed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tf.data.prompts import build_prompt
from tf.train.losses import left_pad


@torch.no_grad()
def last_token_states(model, tok, prompts: list[str], batch_size: int = 16) -> np.ndarray:
    """Hidden states at the last prompt token for every layer, (Q, L+1, d) float16.

    TODO(gpu): batch size 16 is a guess for 1.5B on a V100; raise it if memory allows.
    """
    model.eval()
    device = next(model.parameters()).device
    out = []
    for s in range(0, len(prompts), batch_size):
        seqs = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts[s : s + batch_size]]
        ids, att = left_pad(seqs, tok.pad_token_id)
        hs = model(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True).hidden_states
        out.append(torch.stack([h[:, -1] for h in hs], dim=1).to(torch.float16).cpu().numpy())
    return np.concatenate(out)


def cache_states(model, tok, questions: list[dict], out_path: str | Path, prompt: str = "probe", t: float | None = None,
                 abstain_word: str = "UNKNOWN", enable_thinking: bool = False, batch_size: int = 16) -> Path:
    prompts = [build_prompt(tok, prompt, q["question"], t=t, abstain_word=abstain_word, enable_thinking=enable_thinking) for q in questions]  # type: ignore[arg-type]
    H = last_token_states(model, tok, prompts, batch_size)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, H)
    return out_path
