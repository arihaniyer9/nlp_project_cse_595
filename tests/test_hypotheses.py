import pytest

from tf.stats import hypotheses as H


@pytest.mark.parametrize(
    "reg,dauc,label",
    [
        ((-0.01, 0.002), (-0.01, 0.01), H.NOT_TESTABLE),
        ((-0.02, -0.005), (-0.015, 0.012), H.EQUIVALENT),
        ((-0.02, -0.005), (0.03, 0.06), H.CHANGED),
        ((-0.02, -0.005), (-0.08, -0.03), H.CHANGED),
        ((-0.02, -0.005), (-0.01, 0.04), H.INCONCLUSIVE),
    ],
)
def test_h1(reg, dauc, label):
    assert H.h1(reg, dauc).outcome == label


@pytest.mark.parametrize(
    "closer,db,label",
    [
        ((0.05, 0.3), (0.1, 0.5), H.SUPPORTED),
        ((0.05, 0.3), (-0.5, -0.1), H.SUPPORTED),
        ((-0.1, 0.3), (0.1, 0.5), H.NOT_SUPPORTED),
        ((0.05, 0.3), (-0.1, 0.2), H.NOT_SUPPORTED),
    ],
)
def test_h2(closer, db, label):
    assert H.h2(closer, db, vw_target=(0.9, 1.1), vw_bonus=(0.4, 0.6)).outcome == label


@pytest.mark.parametrize(
    "reg,score,label",
    [
        ((-0.001, 0.01), (0.0, 0.01), H.NOT_TESTABLE),
        ((0.01, 0.03), (-0.008, 0.004), H.SUPPORTED),
        ((0.01, 0.03), (-0.02, 0.004), H.NOT_SUPPORTED),
    ],
)
def test_h3(reg, score, label):
    assert H.h3(reg, score).outcome == label


@pytest.mark.parametrize(
    "reg,d,label",
    [
        ((-0.01, 0.01), (-0.02, -0.01), H.NOT_TESTABLE),
        ((0.01, 0.03), (-0.02, -0.001), H.SUPPORTED),
        ((0.01, 0.03), (-0.02, 0.003), H.NOT_SUPPORTED),
    ],
)
def test_h4(reg, d, label):
    assert H.h4(reg, d).outcome == label


def test_bad_ci_and_serialization():
    with pytest.raises(ValueError):
        H.h1((0.1, -0.1), (0, 0))
    d = H.h1((-0.02, -0.01), (-0.01, 0.01)).to_dict()
    assert d["hypothesis"] == "H1" and d["outcome"] == H.EQUIVALENT


def test_missing_inputs_outcome():
    o = H.missing_inputs("H3", ["Base eval/m_q.npy"])
    assert o.outcome == H.NOT_TESTABLE and "m_q" in o.reason and o.to_dict()["inputs"] == {}
