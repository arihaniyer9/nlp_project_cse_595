import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tf.train.advantage import drgrpo_loss_numpy  # noqa: E402
from tf.train.losses import drgrpo_pg_loss, drop_first_completion_token, left_pad, target_bce  # noqa: E402


def test_pg_loss_matches_numpy_reference_and_microbatches_sum():
    rng = np.random.default_rng(0)
    lp = rng.normal(-1, 0.3, (6, 5))
    mask = (rng.random((6, 5)) < 0.8).astype(float)
    adv = rng.normal(size=6)
    ref = drgrpo_loss_numpy(lp, mask, adv, 5)
    full = drgrpo_pg_loss(torch.tensor(lp), torch.tensor(mask), torch.tensor(adv), 5, 6)
    parts = sum(drgrpo_pg_loss(torch.tensor(lp[s:s + 2]), torch.tensor(mask[s:s + 2]), torch.tensor(adv[s:s + 2]), 5, 6) for s in (0, 2, 4))
    assert float(full) == pytest.approx(ref) and float(parts) == pytest.approx(ref)


def test_target_bce_on_fixed_logits():
    # vocab of 3, abstain id 2; P(abstain) = softmax(logits)[2]
    logits = torch.tensor([[0.0, 0.0, 2.0], [1.0, 1.0, -1.0]], requires_grad=True)
    logp = torch.log_softmax(logits, -1)
    lpa = logp[:, 2]
    lpn = torch.log1p(-lpa.exp())
    y = torch.tensor([1, 0])  # first should answer, second should abstain
    loss = target_bce(lpa, lpn, y)
    p_abs = torch.softmax(logits, -1)[:, 2].detach().numpy()
    expected = -(np.log(1 - p_abs[0]) + np.log(p_abs[1])) / 2
    assert float(loss.detach()) == pytest.approx(expected, rel=1e-6)
    loss.backward()
    # gradient pushes abstain logit down for row 0 (y=answer) and up for row 1 (y=abstain)
    assert logits.grad[0, 2] > 0 and logits.grad[1, 2] < 0


def test_left_pad_and_drop_first():
    ids, att = left_pad([[1, 2, 3], [4]], pad_id=0)
    assert ids.tolist() == [[1, 2, 3], [0, 0, 4]] and att.tolist() == [[1, 1, 1], [0, 0, 1]]
    m = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 0]])
    assert drop_first_completion_token(m).tolist() == [[0, 0, 1, 1], [0, 0, 0, 0]]
