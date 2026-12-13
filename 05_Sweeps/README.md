# Step 5: configuration sweeps

[Project overview](../README.md) | Before: [Step 4, training checks](../04_Training_Checks/) | After: [Step 6, core runs](../06_Core_Runs/)

## Question

Which learning rate and which weight λ of the RL+Target loss give the lowest dev regret?

## Code and results

| File or folder | What it holds |
|---|---|
| [`K6_Sweeps.ipynb`](K6_Sweeps.ipynb) | Colab notebook that runs all seven sweep configurations (50 steps each, L4) and evaluates them on dev |
| [`sweeps.md`](sweeps.md) | The sweep table, the selection rule and notes |
| [`results/Qwen2.5-3B-Instruct/`](results/Qwen2.5-3B-Instruct/) | Per-run configs, the summary (`k6_summary.json`, `k6_report.md`) and training curves |

Sweep configs: [`../configs/sweeps/`](../configs/sweeps/). Selected configs:
[`../configs/rl_selected.yaml`](../configs/rl_selected.yaml),
[`../configs/rl_target_selected.yaml`](../configs/rl_target_selected.yaml),
[`../configs/rl_bonus_selected.yaml`](../configs/rl_bonus_selected.yaml).

## Result

Dev regret after 50 steps (1,000 dev questions, alias grading):

| Condition | Setting | Dev regret |
|---|---|---|
| RL | lr 1e-5 | 0.110 |
| RL | **lr 2e-5 (selected)** | 0.098 |
| RL | lr 5e-5 | 0.123 |
| RL+Target | λ = 0.1 | 0.126 |
| RL+Target | **λ = 0.3 (selected)** | 0.109 |
| RL+Target | λ = 1.0 | 0.116 |
| RL+Bonus | δ = 48.5 (calibrated, only setting) | 0.099 |
| Untrained model | | 0.143 |

No sweep run collapsed. RL+Bonus varied noticeably between two runs of the same configuration (0.086 and 0.099),
an early sign of the seed variation seen later.
