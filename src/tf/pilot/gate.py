"""Pilot gate (Gate G1): choose the smallest candidate passing all three criteria (dev data only).

1. Untrained correctness-probe AUROC >= 0.70 (best dev layer).
2. >= 25% of dev questions with p-hat in [0.2, 0.8].
3. The Base readout's v has a 90% CI entirely above 0.

If none passes, choose the candidate passing the most criteria (ties: largest summed margin)
and record why. GPU seconds per training step are reported for every candidate.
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
    best_auroc: float
    p_hat: np.ndarray
    v_ci: tuple[float, float]
    sec_per_step: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def uncertain_frac(self) -> float:
        p = np.asarray(self.p_hat)
        return float(np.mean((p >= 0.2) & (p <= 0.8)))

    def criteria(self) -> dict[str, bool]:
        return {"auroc": self.best_auroc >= AUROC_MIN, "uncertain": self.uncertain_frac >= UNCERTAIN_FRAC_MIN, "v_positive": self.v_ci[0] > 0}

    def margin(self) -> float:
        return (self.best_auroc - AUROC_MIN) + (self.uncertain_frac - UNCERTAIN_FRAC_MIN) + self.v_ci[0]

    @property
    def passes(self) -> bool:
        return all(self.criteria().values())


def choose(results: list[CandidateResult]) -> tuple[CandidateResult, str]:
    """Apply the gate in candidate order (smallest first)."""
    for r in results:
        if r.passes:
            return r, f"{r.model} is the smallest candidate passing all three criteria."
    best = max(results, key=lambda r: (sum(r.criteria().values()), r.margin()))
    failed = [k for k, v in best.criteria().items() if not v]
    return best, f"No candidate passed all criteria; chose {best.model} (closest; fails: {', '.join(failed)})."


def report_markdown(results: list[CandidateResult]) -> str:
    chosen, why = choose(results)
    lines = [
        "# Pilot gate report (Gate G1)",
        "",
        "All numbers on dev questions only. Criteria: probe AUROC >= 0.70; >= 25% of questions with p-hat in [0.2, 0.8]; Base readout v 90% CI > 0.",
        "",
        "| Model | Best probe AUROC | Frac. p-hat in [0.2, 0.8] | v 90% CI | GPU s/step | Passes |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        sps = f"{r.sec_per_step:.1f}" if r.sec_per_step is not None else "n/a"
        lines.append(f"| {r.model} | {r.best_auroc:.3f} | {r.uncertain_frac:.3f} | [{r.v_ci[0]:.3f}, {r.v_ci[1]:.3f}] | {sps} | {'yes' if r.passes else 'no'} |")
    lines += ["", f"**Chosen model:** {chosen.model}", "", why, ""]
    for r in results:
        for n in r.notes:
            lines.append(f"- {r.model}: {n}")
    return "\n".join(lines) + "\n"


def write_report(results: list[CandidateResult], path: str | Path = "docs/pilot_report.md") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(report_markdown(results))
    return p
