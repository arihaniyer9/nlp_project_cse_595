"""Pre-registered decision rules for H1-H4.

Every rule takes 90% bootstrap CIs (as (low, high) tuples) and returns a
:class:`HypothesisOutcome`. If a precondition fails, the outcome is ``"not testable"``.
These functions are frozen at the ``v-prereg`` tag; see PREREGISTRATION.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CI = tuple[float, float]

NOT_TESTABLE = "not testable"
EQUIVALENT = "equivalent"
CHANGED = "changed"
INCONCLUSIVE = "inconclusive"
SUPPORTED = "supported"
NOT_SUPPORTED = "not supported"

H1_MARGIN = 0.02
H3_MARGIN = 0.01


@dataclass
class HypothesisOutcome:
    """Labeled outcome of a hypothesis test."""

    hypothesis: str
    outcome: str
    reason: str
    inputs: dict[str, CI] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"hypothesis": self.hypothesis, "outcome": self.outcome, "reason": self.reason, "inputs": {k: list(v) for k, v in self.inputs.items()}}


def _check_ci(name: str, ci: CI) -> CI:
    lo, hi = float(ci[0]), float(ci[1])
    if lo > hi:
        raise ValueError(f"{name}: CI low {lo} > high {hi}")
    return lo, hi


def missing_inputs(hypothesis: str, missing: list[str]) -> HypothesisOutcome:
    """Outcome when a hypothesis cannot be computed because runs or files are missing."""
    return HypothesisOutcome(hypothesis, NOT_TESTABLE, "missing inputs: " + "; ".join(missing))


def entirely_below(ci: CI, x: float) -> bool:
    return ci[1] < x


def entirely_above(ci: CI, x: float) -> bool:
    return ci[0] > x


def excludes(ci: CI, x: float) -> bool:
    return entirely_below(ci, x) or entirely_above(ci, x)


def h1(regret_target_minus_rl: CI, delta_auroc: CI, margin: float = H1_MARGIN) -> HypothesisOutcome:
    """H1 (knowing vs acting).

    Precondition: CI(regret_RL+Target - regret_RL) < 0 entirely.
    Then CI(delta AUROC) within [-margin, margin] -> "equivalent"; entirely outside -> "changed";
    otherwise "inconclusive".
    """
    r = _check_ci("regret diff", regret_target_minus_rl)
    d = _check_ci("delta AUROC", delta_auroc)
    inputs = {"regret_target_minus_rl": r, "delta_auroc": d}
    if not entirely_below(r, 0.0):
        return HypothesisOutcome("H1", NOT_TESTABLE, "RL+Target does not have significantly lower regret than RL", inputs)
    if d[0] >= -margin and d[1] <= margin:
        return HypothesisOutcome("H1", EQUIVALENT, f"delta-AUROC CI within +/-{margin}", inputs)
    if d[1] < -margin or d[0] > margin:
        return HypothesisOutcome("H1", CHANGED, f"delta-AUROC CI entirely outside +/-{margin}", inputs)
    return HypothesisOutcome("H1", INCONCLUSIVE, f"delta-AUROC CI overlaps the +/-{margin} boundary", inputs)


def h2(closer_to_one_diff: CI, delta_b_bonus_vs_rl: CI, vw_target: CI | None = None, vw_bonus: CI | None = None) -> HypothesisOutcome:
    """H2 (target vs reward).

    ``closer_to_one_diff`` is the CI of |v/w_Bonus - 1| - |v/w_Target - 1| (paired bootstrap);
    RL+Target is "closer to 1" if this CI is entirely above 0. ``delta_b_bonus_vs_rl`` is the
    CI of b_Bonus - b_RL. "supported" iff both conditions hold. ``vw_target`` and ``vw_bonus``
    are reported only.
    """
    c = _check_ci("closer-to-one diff", closer_to_one_diff)
    db = _check_ci("delta b", delta_b_bonus_vs_rl)
    inputs: dict[str, CI] = {"closer_to_one_diff": c, "delta_b_bonus_vs_rl": db}
    if vw_target is not None:
        inputs["vw_target"] = _check_ci("vw_target", vw_target)
    if vw_bonus is not None:
        inputs["vw_bonus"] = _check_ci("vw_bonus", vw_bonus)
    closer = entirely_above(c, 0.0)
    b_shift = excludes(db, 0.0)
    if closer and b_shift:
        return HypothesisOutcome("H2", SUPPORTED, "RL+Target v/w closer to 1 and RL+Bonus shifts b", inputs)
    parts = []
    if not closer:
        parts.append("RL+Target v/w not significantly closer to 1")
    if not b_shift:
        parts.append("RL+Bonus change in b not significant")
    return HypothesisOutcome("H2", NOT_SUPPORTED, "; ".join(parts), inputs)


def h3(regret_base_minus_target: CI, score_recal_minus_target: CI, margin: float = H3_MARGIN) -> HypothesisOutcome:
    """H3 (cheap fix).

    Precondition: CI(regret_Base - regret_RL+Target) > 0 entirely.
    "supported" if the lower bound of CI(score_recalibrated - score_RL+Target) > -margin,
    where score = -regret.
    """
    r = _check_ci("regret diff", regret_base_minus_target)
    s = _check_ci("score diff", score_recal_minus_target)
    inputs = {"regret_base_minus_target": r, "score_recal_minus_target": s}
    if not entirely_above(r, 0.0):
        return HypothesisOutcome("H3", NOT_TESTABLE, "RL+Target does not significantly beat Base", inputs)
    if s[0] > -margin:
        return HypothesisOutcome("H3", SUPPORTED, f"recalibrated Base within {margin} of RL+Target", inputs)
    return HypothesisOutcome("H3", NOT_SUPPORTED, f"recalibrated Base may be more than {margin} below RL+Target", inputs)


def h4(regret_base_minus_target: CI, conf_minus_half_target_reduction: CI) -> HypothesisOutcome:
    """H4 (stretch).

    Precondition as H3. ``conf_minus_half_target_reduction`` is the CI of
    reduction_Conf - 0.5 * reduction_RL+Target, with reduction_X = regret_Base - regret_X.
    "supported" if its upper bound < 0.
    """
    r = _check_ci("regret diff", regret_base_minus_target)
    d = _check_ci("reduction diff", conf_minus_half_target_reduction)
    inputs = {"regret_base_minus_target": r, "conf_minus_half_target_reduction": d}
    if not entirely_above(r, 0.0):
        return HypothesisOutcome("H4", NOT_TESTABLE, "RL+Target does not significantly beat Base", inputs)
    if entirely_below(d, 0.0):
        return HypothesisOutcome("H4", SUPPORTED, "Conf reduces regret by less than half as much as RL+Target", inputs)
    return HypothesisOutcome("H4", NOT_SUPPORTED, "Conf reduction not significantly below half of RL+Target's", inputs)
