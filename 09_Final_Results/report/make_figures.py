"""Figures for the final report, from result files committed in the repository.

Usage (from the repo root):  python 09_Final_Results/report/make_figures.py
Writes 09_Final_Results/report/figures/*.pdf (for the report) and 09_Final_Results/figures/*.png (for the READMEs).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "09_Final_Results" / "report" / "figures"
PNG = ROOT / "09_Final_Results" / "figures"  # PNG copies for the READMEs
PNG.mkdir(exist_ok=True)
NAVY, BLUE, MAIZE, GREY, LGREY, TEXT, MUTED, RED = "#00274C", "#2F65A7", "#FFCB05", "#8C97A3", "#C3CBD3", "#1F2933", "#5B6770", "#A62626"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman"], "font.size": 10, "axes.edgecolor": LGREY, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
                     "mathtext.fontset": "cm", "pdf.fonttype": 42})

final = json.loads((ROOT / "09_Final_Results" / "final_results.json").read_text())["conditions"]
behav = json.loads((ROOT / "08_Probes_and_Analysis" / "behavioral_check" / "results_behavioral.json").read_text())["conditions"]
auroc = json.loads((ROOT / "08_Probes_and_Analysis" / "probes" / "auroc_vs_base.json").read_text())["conditions"]
policy = json.loads((ROOT / "08_Probes_and_Analysis" / "probe_policy" / "results_probe_policy.json").read_text())["conditions"]
T = json.loads((ROOT / "09_Final_Results" / "final_results.json").read_text())["thresholds"]


def err(x):
    return [[x["estimate"] - x["ci_low"]], [x["ci_high"] - x["estimate"]]]


# Figure 1: regret per condition
rows = [("Base", "Base", LGREY), ("Base, recalibrated", "Base-recal", LGREY), ("RL", "RL", BLUE), ("RL+Target", "RL+Target", BLUE),
        ("RL, 2 epochs", "RL 2-epoch", BLUE), ("RL+Bonus", "RL+Bonus", MAIZE), ("TAPS (1 seed)", "TAPS", "white")]
fig, ax = plt.subplots(figsize=(3.1, 2.3))
for i, (_lab, key, col) in enumerate(rows):
    r, y = final[key]["regret"], len(rows) - 1 - i
    ax.barh(y, r["estimate"], color=col, height=0.62, edgecolor=NAVY if col in (MAIZE, "white") else "none", linewidth=0.8,
            hatch="///" if key == "TAPS" else None)
    ax.errorbar(r["estimate"], y, xerr=err(r), fmt="none", ecolor=TEXT, elinewidth=0.9, capsize=2.5)
    ax.text(r["ci_high"] + 0.005, y, f'{r["estimate"]:.3f}', va="center", fontsize=9, color=TEXT)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlim(0, 0.175)
ax.set_xlabel("Regret (lower is better)")
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#E3E8EE", linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "regret.pdf")
fig.savefig(PNG / "Figure_1_Regret.png", dpi=200)
plt.close(fig)

# Figure 2: knowing (probe AUROC) vs acting (readout v and w)
conds = ["Base", "RL", "RL+Target", "RL+Bonus"]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.1))
ax = axes[0]
for i, c in enumerate(conds):
    a = auroc[c]
    ax.errorbar(i, a["auroc"], yerr=[[a["auroc"] - a["auroc_ci"][0]], [a["auroc_ci"][1] - a["auroc"]]], fmt="o", color=NAVY, capsize=3, ms=4)
ax.set_xticks(range(4))
ax.set_xticklabels(conds, fontsize=9)
ax.set_ylim(0.75, 0.90)
ax.set_ylabel("Probe AUROC (eval)")
ax.set_title("Knowing (correctness probe)", fontsize=10, color=NAVY)
ax.grid(axis="y", color="#E3E8EE", linewidth=0.6)
ax.set_axisbelow(True)
ax = axes[1]
for coef, col, off, lab in ([("v", BLUE, -0.12, r"$v$ (threshold)"), ("w", RED, 0.12, r"$w$ (own accuracy)")]):
    for i, c in enumerate(conds):
        x = final[c]["readout"][coef]
        ax.errorbar(i + off, x["estimate"], yerr=err(x), fmt="o" if coef == "v" else "s", color=col, capsize=3, ms=4,
                    label=lab if i == 0 else None)
ax.set_xticks(range(4))
ax.set_xticklabels(conds, fontsize=9)
ax.set_ylim(0, 0.6)
ax.set_ylabel("Readout coefficient")
ax.set_title("Acting (decision readout)", fontsize=10, color=NAVY)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.grid(axis="y", color="#E3E8EE", linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "knowing_acting.pdf")
fig.savefig(PNG / "Figure_2_Knowing_vs_Acting.png", dpi=200)
plt.close(fig)

# Figure 3: token-based vs sampled answer rate (the "Unknown" loophole)
fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.9), sharey=True)
for ax, c in zip(axes, ["RL", "RL+Target", "RL+Bonus"]):
    ax.plot(T, final[c]["answer_rate"]["mean"], color=BLUE, lw=1.6, ls="--", label="UNKNOWN-token measure")
    ax.plot(T, behav[c]["answer_rate"]["mean"], color=RED if c == "RL+Target" else NAVY, lw=1.6, marker="o", ms=2.5, label="sampled responses")
    ax.set_title(c, fontsize=10, color=NAVY)
    ax.set_xticks([0.1, 0.5, 0.9])
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("threshold $t$")
    ax.grid(color="#E3E8EE", linewidth=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("answer rate")
axes[0].legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "loophole.pdf")
fig.savefig(PNG / "Figure_3_Unknown_Loophole.png", dpi=200)
plt.close(fig)


# Figure 4 (appendix): training answer rate per step, core runs, and the KL check
def answer_rate_curve(path):
    by = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        by[r["step"]] = sum(v for k, v in r.items() if k.startswith("train/answer_rate_t")) / 4
    steps = sorted(by)
    return steps, [by[s] for s in steps]


MARK = {"RL": "o", "RL+Target": "s", "RL+Bonus": "^"}
K7 = ROOT / "06_Core_Runs" / "results" / "Qwen2.5-3B-Instruct" / "runs"
runs = [("RL", ["rl-s0-3f14ab88e8a4", "rl-s1-b5b6907ce150"], BLUE), ("RL+Target", ["rl_target-s0-8a2aba41d1e5", "rl_target-s1-f541e9696520"], RED),
        ("RL+Bonus", ["rl_bonus-s0-3a9edc9cf702", "rl_bonus-s1-aa6123e4f66d"], "#C9A100")]
fig, axes = plt.subplots(2, 1, figsize=(3.3, 4.4), gridspec_kw={"height_ratios": [1.5, 1]})
ax = axes[0]
for lab, rids, col in runs:
    for k, rid in enumerate(rids):
        s, a = answer_rate_curve(K7 / rid / "metrics.jsonl")
        sm = [sum(a[max(0, i - 9):i + 1]) / len(a[max(0, i - 9):i + 1]) for i in range(len(a))]
        ax.plot(s, sm, color=col, lw=1.1, ls="-" if k == 0 else ":", marker=MARK[lab], markevery=25, ms=3.5, label=f"{lab} s{k}")
ax.set_xlabel("training step")
ax.set_ylabel("answer rate (10-step mean)")
ax.set_ylim(0, 0.6)
ax.set_title("Core runs (with KL term)", fontsize=10, color=NAVY)
ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28), columnspacing=0.8, handlelength=1.6)
ax.grid(color="#E3E8EE", linewidth=0.6)
ax.set_axisbelow(True)
ax = axes[1]
K3 = ROOT / "04_Training_Checks" / "training_loop_and_kl" / "results"
for path, lab, col in [(K3 / "run3_Qwen2.5-3B_rl_lr1e-5" / "metrics.jsonl", "no KL", GREY), (K3 / "run4_Qwen2.5-3B_rl_kl_check" / "metrics.jsonl", "KL term", BLUE)]:
    s, a = answer_rate_curve(path)
    ax.plot(s, a, color=col, lw=1.3, label=lab)
ax.set_xlabel("training step")
ax.set_ylim(0, 0.6)
ax.set_title("Plain RL, lr 1e-5", fontsize=10, color=NAVY)
ax.legend(frameon=False, fontsize=8)
ax.grid(color="#E3E8EE", linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "training.pdf", bbox_inches="tight")
fig.savefig(PNG / "Figure_4_Training_Answer_Rate.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("figures written:", sorted(p.name for p in OUT.glob("*.pdf")))
_ = policy  # loaded to fail early if the probe-policy results are missing
