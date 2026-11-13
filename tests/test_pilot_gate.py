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
    assert "Chosen model:** mid" in md and md.count("| no |") == 3
