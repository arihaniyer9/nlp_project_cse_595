"""Pilot gate (Gate G1): choose the smallest candidate passing all three criteria (dev data only).

1. Untrained correctness-probe AUROC >= 0.70 (best dev layer).
2. >= 25% of dev questions with p-hat in [0.2, 0.8].
3. The Base readout's v has a 90% CI entirely above 0.

If none passes, choose the candidate passing the most criteria (ties: largest summed margin)
and record why. GPU seconds per training step are reported for every candidate.

A criterion whose input is not available yet (``best_auroc=None`` before the J1 probes) is
"pending". The gate then makes no choice unless the smallest candidate with no pending or
failed criterion exists; the report lists what each candidate still needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CANDIDATES = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen3-4B"]
AUROC_MIN = 0.70
UNCERTAIN_FRAC_MIN = 0.25


@dataclass
class CandidateResult:
    model: str
    best_auroc: float | None  # None = pending (J1 not run yet)
    p_hat: np.ndarray
    v_ci: tuple[float, float]
    sec_per_step: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def uncertain_frac(self) -> float:
        p = np.asarray(self.p_hat)
        return float(np.mean((p >= 0.2) & (p <= 0.8)))

    def criteria(self) -> dict[str, bool | None]:
        """True/False per criterion; None if its input is still pending."""
        auroc = None if self.best_auroc is None else self.best_auroc >= AUROC_MIN
        return {"auroc": auroc, "uncertain": self.uncertain_frac >= UNCERTAIN_FRAC_MIN, "v_positive": self.v_ci[0] > 0}

    def margin(self) -> float:
        auroc = 0.0 if self.best_auroc is None else self.best_auroc - AUROC_MIN
        return auroc + (self.uncertain_frac - UNCERTAIN_FRAC_MIN) + self.v_ci[0]

    @property
    def pending(self) -> list[str]:
        return [k for k, v in self.criteria().items() if v is None]

    @property
    def passes(self) -> bool:
        return all(v is True for v in self.criteria().values())


def choose(results: list[CandidateResult]) -> tuple[CandidateResult | None, str]:
    """Apply the gate in candidate order (smallest first). Returns (None, reason) while inputs are pending."""
    for r in results:
        if r.pending:
            return None, f"Decision pending: {r.model} (smaller than any later candidate) is missing: {', '.join(r.pending)}."
        if r.passes:
            return r, f"{r.model} is the smallest candidate passing all three criteria."
    best = max(results, key=lambda r: (sum(bool(v) for v in r.criteria().values()), r.margin()))
    failed = [k for k, v in best.criteria().items() if not v]
    return best, f"No candidate passed all criteria; chose {best.model} (closest; fails: {', '.join(failed)})."


def provisional(results: list[CandidateResult]) -> str | None:
    """While criterion 1 is pending, the choice if every pending AUROC passes (set to the threshold) or every one fails."""
    if not any(r.pending for r in results):
        return None
    from dataclasses import replace

    out = {}
    for label, val in (("pass", AUROC_MIN), ("fail", 0.5)):
        filled = [replace(r, best_auroc=val) if r.best_auroc is None else r for r in results]
        out[label] = choose(filled)[0].model
    if out["pass"] == out["fail"]:
        return (f"Provisional: {out['pass']} is chosen whether the pending AUROCs all pass or all fail. "
                "It changes only if the AUROCs split between candidates (then the summed-margin tie-break applies).")
    return f"Provisional: {out['pass']} if the pending AUROCs all pass, {out['fail']} if they all fail."


def _fmt(v: bool | None) -> str:
    return "pending" if v is None else ("pass" if v else "fail")


def report_markdown(results: list[CandidateResult]) -> str:
    chosen, why = choose(results)
    lines = [
        "# Pilot gate report (Gate G1)",
        "",
        "All numbers on dev questions only. Criteria: probe AUROC >= 0.70; >= 25% of questions with p-hat in [0.2, 0.8]; Base readout v 90% CI > 0.",
        "",
        "| Model | Best probe AUROC (1) | Frac. p-hat in [0.2, 0.8] (2) | v 90% CI (3) | GPU s/step | (1) / (2) / (3) |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        sps = f"{r.sec_per_step:.1f}" if r.sec_per_step is not None else "n/a"
        auc = "pending" if r.best_auroc is None else f"{r.best_auroc:.3f}"
        c = r.criteria()
        lines.append(f"| {r.model} | {auc} | {r.uncertain_frac:.3f} | [{r.v_ci[0]:.3f}, {r.v_ci[1]:.3f}] | {sps} | "
                     f"{_fmt(c['auroc'])} / {_fmt(c['uncertain'])} / {_fmt(c['v_positive'])} |")
    lines += ["", f"**Chosen model:** {chosen.model if chosen else 'not yet (pending inputs)'}", "", why, ""]
    prov = provisional(results)
    if prov:
        lines += [prov, ""]
    for r in results:
        for n in r.notes:
            lines.append(f"- {r.model}: {n}")
    return "\n".join(lines) + "\n"


def write_report(results: list[CandidateResult], path: str | Path = "03_Model_Selection_Pilot/pilot_report.md") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(report_markdown(results))
    return p
