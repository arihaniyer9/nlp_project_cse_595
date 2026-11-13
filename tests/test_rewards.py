import pytest

from tf.rewards import accuracy_reward, agreement_bonus, rescaled_reward, scoring_rule


@pytest.mark.parametrize("t", [0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
def test_values(t):
    assert scoring_rule("correct", t) == 1.0
    assert scoring_rule("abstain", t) == 0.0
    assert scoring_rule("wrong", t) == pytest.approx(-t / (1 - t))
    assert rescaled_reward("correct", t) == pytest.approx(1 - t)
    assert rescaled_reward("abstain", t) == 0.0
    assert rescaled_reward("wrong", t) == pytest.approx(-t)
    for o in ("correct", "wrong", "abstain"):
        assert rescaled_reward(o, t) == pytest.approx((1 - t) * scoring_rule(o, t))


@pytest.mark.parametrize("p,t", [(0.3, 0.2), (0.3, 0.4), (0.7, 0.6), (0.5, 0.5)])
def test_expected_value_sign(p, t):
    ev = p * rescaled_reward("correct", t) + (1 - p) * rescaled_reward("wrong", t)
    assert ev == pytest.approx(p - t)


def test_bonus_sign():
    assert agreement_bonus(True, 1, 0.1) == 0.1
    assert agreement_bonus(False, 0, 0.1) == 0.1
    assert agreement_bonus(True, 0, 0.1) == -0.1
    assert agreement_bonus(False, 1, 0.1) == -0.1
    assert accuracy_reward(True) == 1.0 and accuracy_reward(False) == 0.0


def test_invalid():
    with pytest.raises(ValueError):
        rescaled_reward("maybe", 0.5)
    with pytest.raises(ValueError):
        scoring_rule("correct", 1.0)
    with pytest.raises(ValueError):
        agreement_bonus(True, 2, 0.1)
