# Sweeps

Selection by dev regret after 50 steps (PREREGISTRATION.md §10). Filled in by task K6 (2026-11-30): Qwen2.5-3B-Instruct, KL term kl_coef = 0.00125 (Deviation 2026-11-29), 1,000 dev questions, K = 32 forced answers, 90% bootstrap intervals over questions. All 7 runs were scored on dev the same way: alias match only (no judge; Deviation 2026-11-30).

| Condition | Config | lr | λ | δ | Dev regret [90% CI] | Dev grading | Selected |
|---|---|---|---|---|---|---|---|
| RL | sweeps/rl_lr1e-5.yaml | 1e-5 | | | 0.1099 [0.1023, 0.1173] | alias match only (no judge) | |
| RL | sweeps/rl_lr2e-5.yaml | 2e-5 | | | 0.0979 [0.0909, 0.1049] | alias match only (no judge) | yes |
| RL | sweeps/rl_lr5e-5.yaml | 5e-5 | | | 0.1234 [0.1152, 0.1316] | alias match only (no judge) | |
| RL+Target | sweeps/rl_target_lambda0.1.yaml | 2e-5 | 0.1 | | 0.1261 [0.1218, 0.1301] | alias match only (no judge) | |
| RL+Target | sweeps/rl_target_lambda0.3.yaml | 2e-5 | 0.3 | | 0.1089 [0.1047, 0.1131] | alias match only (no judge) | yes |
| RL+Target | sweeps/rl_target_lambda1.0.yaml | 2e-5 | 1.0 | | 0.1156 [0.1110, 0.1204] | alias match only (no judge) | |
| RL+Bonus | sweeps/rl_bonus_calibrated.yaml | 2e-5 | | 48.52229 | 0.0989 [0.0907, 0.1074] | alias match only (no judge) | yes (only config) |

Base (untrained, R2 dev answers): dev regret 0.1433.

**Selection.** Within each stage, the winner's paired difference to every other config has a 90% CI above 0: RL lr 1e-5 +0.0121 [0.0098, 0.0143], lr 5e-5 +0.0256 [0.0214, 0.0297]; RL+Target λ 0.1 +0.0171 [0.0152, 0.0189], λ 1.0 +0.0068 [0.0054, 0.0082]. No run collapsed (3 steps in a row under 5% answers).

**Selected configs** (new files, used by the core runs):

| File | Inherits | Values |
|---|---|---|
| `configs/rl_selected.yaml` | `rl.yaml` | lr 2e-5 |
| `configs/rl_target_selected.yaml` | `rl_target.yaml` | lr 2e-5, λ 0.3 |
| `configs/rl_bonus_selected.yaml` | `rl_bonus.yaml` | lr 2e-5, δ 48.52229 |

The winners equal the defaults already in `rl.yaml` (lr 2e-5) and `rl_target.yaml` (λ 0.3), so `rl_2epoch.yaml` (inherits lr from `rl.yaml`) already uses the selected lr. `rl_bonus.yaml` still has the placeholder δ 0.1; use `rl_bonus_selected.yaml`.

**δ for RL+Bonus:** the K5 calibration with KL gave δ = 48.52229 for λ = 0.3 (all 30 steps, no collapse; `04_Training_Checks/delta_calibration/results/Qwen2.5-3B-Instruct_kl/`). δ is matched to λ · BCE in RL+Target, and H2 compares those two conditions, so RL+Bonus uses the δ matched to the selected λ. Both gradients scale linearly with their coefficient (no std normalization in the advantages), so δ = 48.52229 · λ / 0.3 with no new calibration: 16.2 for λ = 0.1, 48.5 for λ = 0.3, 161.7 for λ = 1.0. Selected λ = 0.3, so δ = 48.52229. `sweeps/rl_bonus_calibrated.yaml` inherits the placeholder, so the sweep run passed δ as an override (`train.bonus_delta=48.52229`); the run ID `sweep_rl_bonus_calibrated-42a4183792df` includes it.

**Run-to-run variation in RL+Bonus.** RL+Bonus was trained twice with the same config and seed, because the first run's files were lost (Drive full). First run: dev regret 0.0859 [0.0787, 0.0931], dev answer rate 0.335. Second run (reported above): 0.0989 [0.0907, 0.1074], answer rate 0.204. Forced accuracy was the same (p̂ 0.371 and 0.373); the second model abstains more. vLLM sampling on the GPU is not bit-reproducible, and RL+Bonus amplifies small differences: its reward per step is about 10–30 (RL+Target: about 0.05), and its training answer rate moved between 0.09 and 0.62 within one run. This does not change any selection (RL+Bonus has one config), but it is a large seed-level variance for the core runs and the H2 comparison. The other six runs reproduced exactly when the notebook was rerun.

**Notes.**
- Non-finite gradient norm at one step each (RL+Bonus step 5, RL+Target λ 1.0 step 1); `Trainer` skips the optimizer step when the norm is not finite.
- RL+Target λ 1.0 retrained steps 21–50 twice after interrupted sessions (step 30–50 checkpoints lost when Drive was full). Its dev score comes from the first complete run; the three passes agree within 0.016 in training answer rate per step.
- 350 training steps, 121.5 s per step on average (L4, micro-batch 4). Notebook and results: `05_Sweeps/`.
