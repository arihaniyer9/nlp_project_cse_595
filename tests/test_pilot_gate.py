import numpy as np

from tf.pilot.gate import CandidateResult, choose, report_markdown


def _cand(name, auc, frac, vlo):
    n = 1000
    m = int(frac * n)
    p = np.concatenate([np.full(m, 0.5), np.full(n - m, 0.95)])
    return CandidateResult(name, auc, p, (vlo, vlo + 0.5), sec_per_step=60.0)


def test_smallest_passing_chosen():
    res = [_cand("small", 0.65, 0.4, 0.1), _cand("mid", 0.75, 0.3, 0.2), _cand("large", 0.8, 0.5, 0.3)]
    chosen, why = choose(res)
    assert chosen.model == "mid" and "smallest" in why


def test_none_pass_picks_closest():
    res = [_cand("small", 0.6, 0.1, -0.2), _cand("mid", 0.72, 0.1, 0.1), _cand("large", 0.69, 0.2, -0.1)]
    chosen, why = choose(res)
    assert chosen.model == "mid" and "uncertain" in why
    md = report_markdown(res)
    assert "Chosen model:** mid" in md and md.count("fail") >= 3


def test_pending_auroc_blocks_choice_and_is_reported():
    res = [_cand("small", None, 0.24, -0.1), _cand("mid", None, 0.19, 0.2)]
    chosen, why = choose(res)
    assert chosen is None and "pending" in why.lower() and "auroc" in why
    md = report_markdown(res)
    assert "not yet (pending inputs)" in md and "pending / fail / fail" in md and "pending / fail / pass" in md


def test_pending_on_larger_model_does_not_block_smaller_pass():
    res = [_cand("small", 0.75, 0.3, 0.1), _cand("mid", None, 0.3, 0.1)]
    chosen, _ = choose(res)
    assert chosen.model == "small"


def test_provisional_choice_when_outcome_does_not_depend_on_pending():
    from tf.pilot.gate import provisional

    res = [_cand("small", None, 0.24, -0.1), _cand("mid", None, 0.19, 0.12), _cand("large", None, 0.13, -0.08)]
    msg = provisional(res)
    assert msg.startswith("Provisional: mid is chosen whether")
    assert provisional([_cand("small", 0.8, 0.3, 0.1)]) is None
