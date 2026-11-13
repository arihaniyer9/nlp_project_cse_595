import numpy as np
import pytest

from tf.train.advantage import drgrpo_loss_numpy, group_advantages, loss_normalizer


def test_zero_mean_per_group_no_std_scaling():
    r = np.array([[1.0, 0.0, 0.0, -1.0], [0.8, 0.8, 0.8, 0.8], [5.0, -5.0, 0.0, 0.0]])
    a = group_advantages(r)
    assert np.allclose(a.mean(axis=1), 0)
    assert np.allclose(a[1], 0)
    assert np.allclose(a[2], [5, -5, 0, 0])  # not divided by std


def test_normalizer_constant():
    assert loss_normalizer(32, 1024) == 32 * 1024
    with pytest.raises(ValueError):
        loss_normalizer(0, 3)


def test_loss_independent_of_sequence_length():
    lp = np.full((2, 4), -1.0)
    mask = np.array([[1, 1, 1, 1], [1, 0, 0, 0]], dtype=float)
    adv = np.array([1.0, 1.0])
    # sum of A*logp*mask = -(4 + 1) ; normalized by 4*2
    assert drgrpo_loss_numpy(lp, mask, adv, 4) == pytest.approx(5 / 8)


def test_rejects_1d():
    with pytest.raises(ValueError):
        group_advantages(np.zeros(4))
