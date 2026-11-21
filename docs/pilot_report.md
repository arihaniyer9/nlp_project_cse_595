# Pilot gate report (Gate G1)

All numbers on dev questions only. Criteria: probe AUROC >= 0.70; >= 25% of questions with p-hat in [0.2, 0.8]; Base readout v 90% CI > 0.

| Model | Best probe AUROC (1) | Frac. p-hat in [0.2, 0.8] (2) | v 90% CI (3) | GPU s/step | (1) / (2) / (3) |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B-Instruct | pending | 0.244 | [-0.099, -0.088] | 41.9 | pending / fail / fail |
| Qwen/Qwen2.5-3B-Instruct | pending | 0.193 | [0.118, 0.139] | 93.6 | pending / fail / pass |
| Qwen/Qwen3-4B | pending | 0.133 | [-0.088, -0.069] | 111.5 | pending / fail / fail |

**Chosen model:** not yet (pending inputs)

Decision pending: Qwen/Qwen2.5-1.5B-Instruct (smaller than any later candidate) is missing: auroc.

Provisional: Qwen/Qwen2.5-3B-Instruct is chosen whether the pending AUROCs all pass or all fail. It changes only if the AUROCs split between candidates (then the summed-margin tie-break applies).

- Qwen/Qwen2.5-1.5B-Instruct: readout (SIMEX): b = 0.815, v = -0.093 [-0.099, -0.088], w = 0.159; naive v CI [-0.098, -0.087]; mean answer prob 0.256 at t=0.05 vs 0.338 at t=0.95
- Qwen/Qwen2.5-3B-Instruct: readout (SIMEX): b = 0.255, v = 0.127 [0.118, 0.139], w = 0.173; naive v CI [0.116, 0.137]; mean answer prob 0.494 at t=0.05 vs 0.342 at t=0.95
- Qwen/Qwen3-4B: readout (SIMEX): b = -2.396, v = -0.078 [-0.088, -0.069], w = 0.214; naive v CI [-0.088, -0.069]; mean answer prob 0.838 at t=0.05 vs 0.876 at t=0.95
