"""Report figures, rendered from ``outputs/results.json`` (or a mock fixture).

Figures:
1. ``answer_rate_vs_t``: mean answer probability vs threshold per condition (with CI bands),
   training thresholds marked.
2. ``regret_bars``: total regret per condition with CIs, plus miscalibration/inconsistency.
3. ``auroc_by_layer``: correctness-probe eval AUROC by layer per condition.
4. ``vw_forest``: forest plot of readout v/w (and b) per condition with CIs.
5. ``steering``: observed vs predicted change in abstention log-odds.

``results.json`` schema (produced by R6, see docs/DESIGN.md#results-schema)::

    {"thresholds": [...10...], "train_thresholds": [...],
     "conditions": {name: {
        "answer_rate": {"mean": [...], "ci_low": [...], "ci_high": [...]},
        "regret": {"estimate", "ci_low", "ci_high"},
        "miscalibration": {...}, "inconsistency": {...},
        "auroc_by_layer": {"dev": [...], "eval": [...]},
        "readout": {"v_over_w": {...}, "b": {...}, "w": {...}},
        "steering": {"alpha": [...], "observed": [...], "predicted": [...]}   # optional
     }},
     "hypotheses": [HypothesisOutcome.to_dict(), ...]}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed condition -> color mapping (categorical slots in fixed order; never re-assigned
# when a condition is missing, so colors stay stable across figures).
CONDITION_ORDER = ["Base", "RL", "RL+Target", "RL+Bonus", "TAPS", "Conf", "Base-recal"]
CONDITION_COLORS = {
    "Base": "#2a78d6",
    "RL": "#eb6834",
    "RL+Target": "#1baf7a",
    "RL+Bonus": "#eda100",
    "TAPS": "#e87ba4",
    "Conf": "#008300",
    "Base-recal": "#6250d6",
}
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"


def _style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _ordered(conds: dict) -> list[str]:
    known = [c for c in CONDITION_ORDER if c in conds]
    return known + sorted(c for c in conds if c not in CONDITION_ORDER)


def _color(c: str) -> str:
    return CONDITION_COLORS.get(c, "#888888")


def answer_rate_vs_t(results: dict, ax: plt.Axes | None = None) -> plt.Figure:
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(4.5, 3.2))
    t = np.asarray(results["thresholds"])
    for tt in results.get("train_thresholds", []):
        ax.axvline(tt, color=GRID, linewidth=1.0, linestyle="--", zorder=0)
    ax.plot([0, 1], [1, 0], color=TEXT_SECONDARY, linewidth=1.0, linestyle=":", label="_nolegend_")
    for c in _ordered(results["conditions"]):
        ar = results["conditions"][c].get("answer_rate")
        if ar is None:
            continue
        ax.fill_between(t, ar["ci_low"], ar["ci_high"], color=_color(c), alpha=0.15, linewidth=0)
        ax.plot(t, ar["mean"], color=_color(c), linewidth=2, marker="o", markersize=3.5, label=c)
    ax.set_xlabel("threshold t")
    ax.set_ylabel("mean answer probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    fig.tight_layout()
    return fig


def regret_bars(results: dict, ax: plt.Axes | None = None) -> plt.Figure:
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(5, 3.2))
    conds = [c for c in _ordered(results["conditions"]) if "regret" in results["conditions"][c]]
    x = np.arange(len(conds))
    width = 0.26
    parts = [("regret", "total", 1.0), ("miscalibration", "miscal.", 0.55), ("inconsistency", "incons.", 0.3)]
    for j, (key, _label, alpha) in enumerate(parts):
        est, lo, hi = [], [], []
        for c in conds:
            d = results["conditions"][c].get(key, {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan})
            est.append(d["estimate"])
            lo.append(d["estimate"] - d["ci_low"])
            hi.append(d["ci_high"] - d["estimate"])
        ax.bar(x + (j - 1) * width, est, width * 0.92, color=[_color(c) for c in conds], alpha=alpha,
               edgecolor="white", linewidth=1)
        ax.errorbar(x + (j - 1) * width, est, yerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=2)
    ax.set_xticks(x, conds, rotation=20, ha="right")
    ax.set_ylabel("regret (90% CI)")
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=TEXT_SECONDARY, alpha=a, label=lab) for _, lab, a in parts]
    ax.legend(handles=handles, frameon=False, fontsize=7, title="component (opacity)", title_fontsize=7)
    _style(ax)
    fig.tight_layout()
    return fig


def auroc_by_layer(results: dict, split: str = "eval", ax: plt.Axes | None = None) -> plt.Figure:
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(4.5, 3.2))
    for c in _ordered(results["conditions"]):
        a = results["conditions"][c].get("auroc_by_layer")
        if not a:
            continue
        y = np.asarray(a[split], dtype=float)
        ax.plot(np.arange(len(y)), y, color=_color(c), linewidth=2, label=c)
    ax.axhline(0.5, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    ax.set_xlabel("layer")
    ax.set_ylabel(f"probe AUROC ({split})")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    fig.tight_layout()
    return fig


def vw_forest(results: dict) -> plt.Figure:
    conds = [c for c in _ordered(results["conditions"]) if "readout" in results["conditions"][c]]
    fig, axes = plt.subplots(1, 2, figsize=(6, 0.45 * len(conds) + 1.2), sharey=True)
    for ax, key, ref, title in [(axes[0], "v_over_w", 1.0, "v / w"), (axes[1], "b", 0.0, "b (abstention bias)")]:
        for i, c in enumerate(conds):
            d = results["conditions"][c]["readout"][key]
            ax.errorbar(d["estimate"], i, xerr=[[d["estimate"] - d["ci_low"]], [d["ci_high"] - d["estimate"]]],
                        fmt="o", color=_color(c), ecolor=_color(c), markersize=6, elinewidth=2, capsize=0)
        ax.axvline(ref, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
        ax.set_title(title, fontsize=9, color=TEXT)
        _style(ax)
    axes[0].set_yticks(range(len(conds)), conds)
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


def steering(results: dict) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4, 3.2))
    lim = 0.0
    for c in _ordered(results["conditions"]):
        s = results["conditions"][c].get("steering")
        if not s:
            continue
        ax.plot(s["predicted"], s["observed"], color=_color(c), marker="o", markersize=5, linewidth=2, label=c)
        lim = max(lim, np.max(np.abs(s["predicted"])), np.max(np.abs(s["observed"])))
    lim = lim * 1.1 or 1.0
    ax.plot([-lim, lim], [-lim, lim], color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    ax.set_xlabel("predicted change in abstain log-odds")
    ax.set_ylabel("observed change")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    fig.tight_layout()
    return fig


FIGURES = {
    "answer_rate_vs_t": answer_rate_vs_t,
    "regret_bars": regret_bars,
    "auroc_by_layer": auroc_by_layer,
    "vw_forest": vw_forest,
    "steering": steering,
}


def render_all(results: dict, out_dir: str | Path, fmt: str = "pdf") -> list[Path]:
    """Render every figure into ``out_dir``; returns the written paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in FIGURES.items():
        fig = fn(results)
        p = out / f"{name}.{fmt}"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths


def _ci(est: float, half: float) -> dict[str, float]:
    return {"estimate": float(est), "ci_low": float(est - half), "ci_high": float(est + half)}


def make_mock_results(seed: int = 0, n_layers: int = 28) -> dict:
    """Synthetic results in the results.json schema, for developing figures before real runs."""
    rng = np.random.default_rng(seed)
    t = [round(0.05 + 0.1 * i, 2) for i in range(10)]
    tt = np.asarray(t)
    spec = {"Base": (0.3, 2.0, 0.08), "RL": (0.0, 4.0, 0.05), "RL+Target": (0.0, 7.0, 0.03), "RL+Bonus": (-0.3, 4.5, 0.045), "TAPS": (0.0, 6.0, 0.035)}
    conds = {}
    for c, (bias, slope, reg) in spec.items():
        mean = 1 / (1 + np.exp(-(slope * (0.5 - tt) - bias)))
        layers = np.arange(n_layers)
        auc = 0.55 + 0.2 * np.exp(-((layers - 0.6 * n_layers) ** 2) / (2 * (n_layers / 4) ** 2)) + rng.normal(0, 0.005, n_layers)
        vw = 0.4 + slope / 12
        conds[c] = {
            "answer_rate": {"mean": mean.tolist(), "ci_low": (mean - 0.04).clip(0, 1).tolist(), "ci_high": (mean + 0.04).clip(0, 1).tolist()},
            "regret": _ci(reg, 0.006),
            "miscalibration": _ci(reg * 0.6, 0.004),
            "inconsistency": _ci(reg * 0.35, 0.003),
            "auroc_by_layer": {"dev": auc.tolist(), "eval": (auc - 0.005).tolist()},
            "readout": {"v_over_w": _ci(vw, 0.08), "b": _ci(bias, 0.1), "w": _ci(slope / 3, 0.2)},
        }
        if c in ("RL", "RL+Target"):
            alpha = [-2, -1, -0.5, 0.5, 1, 2]
            pred = [a * 0.8 for a in alpha]
            conds[c]["steering"] = {"alpha": alpha, "predicted": pred, "observed": [p * (0.9 if c == "RL+Target" else 0.5) for p in pred]}
    return {"thresholds": t, "train_thresholds": [0.2, 0.4, 0.6, 0.8], "conditions": conds, "hypotheses": []}


def load_results(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
