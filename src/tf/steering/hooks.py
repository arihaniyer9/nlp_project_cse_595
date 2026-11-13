"""Forward hooks that add a vector to the residual stream at the last prompt token."""

from __future__ import annotations

from contextlib import contextmanager

import torch


def decoder_layers(model):
    """Return the list of decoder blocks for Qwen2/Qwen3 (plain or PEFT-wrapped)."""
    m = model
    for attr in ("base_model", "model"):
        while hasattr(m, attr) and not hasattr(m, "layers"):
            m = getattr(m, attr)
    if not hasattr(m, "layers"):
        raise AttributeError("could not locate decoder layers")
    return m.layers


@contextmanager
def add_vector_at_last_token(model, layer: int, vector: torch.Tensor):
    """Add ``vector`` to the output of decoder block ``layer`` at sequence position -1.

    Layer indexing matches ``hidden_states`` from the cache: hidden_states[l] is the output of
    block l-1, so steering "at layer l" hooks block l-1. Only the prompt forward pass is
    affected (we read first-token logits; no generation under the hook).
    """
    block = decoder_layers(model)[layer - 1]

    def hook(_module, _inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        hs = hs.clone()
        hs[:, -1, :] += vector.to(hs.dtype).to(hs.device)
        return (hs, *out[1:]) if isinstance(out, tuple) else hs

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
