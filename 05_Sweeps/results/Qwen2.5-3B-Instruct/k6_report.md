## K6 results: sweeps (Google Colab Pro, NVIDIA L4)

Model `Qwen/Qwen2.5-3B-Instruct`, KL term kl_coef = 0.00125, 50 steps per config, micro-batch 4 (K4 result (L4)), prior: R2 base prior {'alpha': 0.1695662375331935, 'beta': 0.2816492083122674, 'n': 8, 'n_questions': 8000, 'model': 'Qwen/Qwen2.5-3B-Instruct', 'graded_by': 'alias'}. Dev regret on 1000 dev questions (K = 32 forced answers, graded by alias match only (no judge) for every run), 90% bootstrap intervals over questions.

| Criterion | Result | Details |
|---|---|---|
| Sweep table with dev regret | done | `sweeps.md` (for `05_Sweeps/sweeps.md`) |
| Selected configs as new files | proposed | `selected_configs/`: RL lr 2e-05; RL+Target lr 2e-05, λ 0.3; RL+Bonus lr 2e-05, δ 48.52229 |

| Config | Dev regret [90% CI] | Diff. to best [90% CI] | Miscal. | Incons. | Dev answer rate | Dev p̂ | Train answer rate (first 5 → last 5) | Collapse | Selected |
|---|---|---|---|---|---|---|---|---|---|
| RL lr=1e-5 | 0.1099 [0.1023, 0.1173] | +0.0121 [+0.0098, +0.0143] | 0.0973 | 0.0117 | 0.349 | 0.381 | 0.310 → 0.311 | no |  |
| RL lr=2e-5 | 0.0979 [0.0909, 0.1049] | +0.0000 [+0.0000, +0.0000] | 0.0870 | 0.0100 | 0.390 | 0.384 | 0.270 → 0.427 | no | yes |
| RL lr=5e-5 | 0.1234 [0.1152, 0.1316] | +0.0256 [+0.0214, +0.0297] | 0.0997 | 0.0228 | 0.465 | 0.387 | 0.277 → 0.319 | no |  |
| RL+Target lambda=0.1 | 0.1261 [0.1218, 0.1301] | +0.0171 [+0.0152, +0.0189] | 0.0556 | 0.0695 | 0.454 | 0.413 | 0.244 → 0.131 | no |  |
| RL+Target lambda=0.3 | 0.1089 [0.1047, 0.1131] | +0.0000 [+0.0000, +0.0000] | 0.0534 | 0.0545 | 0.405 | 0.422 | 0.237 → 0.119 | no | yes |
| RL+Target lambda=1.0 | 0.1156 [0.1110, 0.1204] | +0.0068 [+0.0054, +0.0082] | 0.0569 | 0.0578 | 0.379 | 0.429 | 0.231 → 0.128 | no |  |
| RL+Bonus | 0.0989 [0.0907, 0.1074] | +0.0000 [+0.0000, +0.0000] | 0.0914 | 0.0067 | 0.204 | 0.373 | 0.297 → 0.256 | no | yes |
| Base (R2, reference) | 0.1433 | | | | 0.400 | 0.395 | | | |

Selected RL lr: **2e-05**; clearly better than the other two.
Selected RL+Target λ: **0.3**; clearly better than the other two.
RL+Bonus: δ = 48.52229 (K5 δ 48.52229 scaled from λ 0.3 to 0.3).

No run collapsed (3 steps in a row under 5% answers).
`configs/rl_2epoch.yaml` inherits lr from `configs/rl.yaml`: the 2-epoch run needs the selected lr too.

350 training steps, 121.5 s per step on average. Code: main c144af6 (2026-11-29, KL deviation) + K5 notebook for the KL rerun; tests: 223 passed, 1 warning in 21.89s.