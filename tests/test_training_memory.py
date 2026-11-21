"""Memory-saving training changes (K3/K4): logits for completion positions only, micro-batch config,
degenerate-output stats, atomic checkpoints."""

from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tf.config import load_config  # noqa: E402
from tf.train.generate import Completion  # noqa: E402
from tf.train.loop import completion_stats  # noqa: E402
from tf.train.losses import completion_logprobs, first_token_abstain_logprob, left_pad  # noqa: E402

BASE = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


class TinyLM(torch.nn.Module):
    """Causal toy LM with the HF call signature; optionally rejects ``logits_to_keep`` like older models."""

    def __init__(self, vocab: int = 11, hidden: int = 6, accepts_keep: bool = True):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(vocab, hidden)
        self.mix = torch.nn.Linear(hidden, hidden)
        self.head = torch.nn.Linear(hidden, vocab)
        self.accepts_keep = accepts_keep

    def forward(self, input_ids, attention_mask, **kw):
        if "logits_to_keep" in kw and not self.accepts_keep:
            raise TypeError("unexpected keyword argument 'logits_to_keep'")
        h = torch.tanh(self.mix((self.emb(input_ids) * attention_mask[..., None]).cumsum(1)))
        keep = kw.get("logits_to_keep", 0)
        if keep:
            h = h[:, -keep:]
        return SimpleNamespace(logits=self.head(h))


def reference_logprobs(model, ids, att, cmask):
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    lp = torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return lp * cmask[:, 1:].to(lp.dtype)


def batch():
    prompts = [[1, 2, 3, 4], [5, 6], [7, 8, 9]]
    completions = [[3, 2], [4, 4, 4, 1], []]  # varying lengths, one empty
    ids, att = left_pad([p + c for p, c in zip(prompts, completions)], pad_id=0)
    cmask = torch.zeros_like(ids)
    for i, c in enumerate(completions):
        if c:
            cmask[i, ids.shape[1] - len(c):] = 1
    return ids, att, cmask


@pytest.mark.parametrize("accepts_keep", [True, False])
def test_completion_logprobs_matches_full_softmax_values_and_grads(accepts_keep):
    ids, att, cmask = batch()
    model = TinyLM(accepts_keep=accepts_keep)
    ref = reference_logprobs(model, ids, att, cmask)
    new = completion_logprobs(model, ids, att, cmask)
    assert new.shape == ref.shape
    assert torch.allclose(new, ref, atol=1e-6)
    g_ref = torch.autograd.grad(ref.sum(), model.head.weight)[0]
    g_new = torch.autograd.grad(completion_logprobs(model, ids, att, cmask).sum(), model.head.weight)[0]
    assert torch.allclose(g_new, g_ref, atol=1e-6)


def test_completion_logprobs_all_empty_completions_still_backprops():
    ids, att = left_pad([[1, 2, 3], [4, 5]], pad_id=0)
    out = completion_logprobs(TinyLM(), ids, att, torch.zeros_like(ids))
    assert float(out.abs().sum()) == 0.0 and out.requires_grad
    out.sum().backward()  # must not raise


def test_first_token_abstain_logprob_matches_full_logits():
    ids, att, _ = batch()
    model = TinyLM()
    lpa, lpn = first_token_abstain_logprob(model, ids, att, abstain_id=7)
    full = torch.log_softmax(model(input_ids=ids, attention_mask=att).logits[:, -1].float(), -1)[:, 7]
    assert torch.allclose(lpa, full, atol=1e-6)
    assert torch.allclose(lpa.exp() + lpn.exp(), torch.ones_like(lpa), atol=1e-5)


def test_micro_batch_and_sync_dir_defaults_and_overrides():
    cfg = load_config(BASE)
    assert cfg.train.micro_batch == 32 and cfg.train.gradient_checkpointing is False
    assert cfg.generation.adapter_sync_dir == ""
    cfg = load_config(BASE, {"train": {"micro_batch": 4}})
    assert cfg.train.micro_batch == 4


def test_completion_stats_flags_degenerate_outputs():
    T = 10
    comps = [
        Completion("Paris", [11, 12]),
        Completion("", []),
        Completion("a a a a a a a a a a", [5] * 10),
        Completion("UNKNOWN", [51378]),
    ]
    s = completion_stats(comps, T)
    assert s["train/empty_frac"] == pytest.approx(0.25)
    assert s["train/truncated_frac"] == pytest.approx(0.25)
    assert s["train/repetitive_frac"] == pytest.approx(0.25)
    assert s["train/mean_completion_tokens"] == pytest.approx(13 / 4)


def test_checkpoint_state_written_atomically(tmp_path):
    from tf.train.model import latest_checkpoint, save_checkpoint

    lin = torch.nn.Linear(2, 2)
    model = SimpleNamespace(save_pretrained=lambda d: d.mkdir(parents=True, exist_ok=True))
    opt = torch.optim.AdamW(lin.parameters())
    d = save_checkpoint(tmp_path, 5, model, opt, None, {"config_hash": "x"})
    assert (d / "state.pt").exists() and not (d / "state.pt.tmp").exists()
    # an interrupted save leaves only the .tmp file, which resume must ignore
    bad = tmp_path / "checkpoints" / "step_00010"
    bad.mkdir(parents=True)
    (bad / "state.pt.tmp").write_bytes(b"partial")
    assert latest_checkpoint(tmp_path) == d
