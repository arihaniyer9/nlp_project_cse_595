## K7 core runs: rohit (Google Colab, NVIDIA L4)

Model `Qwen/Qwen2.5-3B-Instruct`, micro-batch 4, checkpoints every 10 steps, prior α 0.1696 / β 0.2816. Code: main c87bc1a (2026-11-30, K6 selected configs); tests: 229 passed, 1 warning in 22.36s.

| Run | Run ID | Steps | Answer rate (first 5 → last 5) | Collapse | Reward (first 5 → last 5) | KL (last 5) | s/step | GPU h |
|---|---|---|---|---|---|---|---|---|
| rl-s0 | `rl-s0-3f14ab88e8a4` | 250/250 | 0.261 → 0.202 | no | -0.007 → 0.030 | 0.457 | 117.0 | 8.2 |
| rl_target-s0 | `rl_target-s0-8a2aba41d1e5` | 250/250 | 0.241 → 0.277 | from step 210 | -0.000 → 0.034 | 9.032 | 126.7 | 8.8 |
| rl_bonus-s1 | `rl_bonus-s1-aa6123e4f66d` | 250/250 | 0.312 → 0.269 | no | 14.685 → 20.056 | 2.729 | 121.1 | 8.4 |

Share zips (for R6): `share/K7_rl-s0.zip`, `share/K7_rl_target-s0.zip`, `share/K7_rl_bonus-s1.zip`

Compute log rows:

| Date | Job ID | Run ID | Config | Seed | Status | GPU-hours | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-04 | Colab (rohit, NVIDIA L4) | rl-s0-3f14ab88e8a4 | configs/rl_selected.yaml | 0 | finished | 8.2 | answer rate 0.26 -> 0.20; collapse: no |
| 2026-12-04 | Colab (rohit, NVIDIA L4) | rl_target-s0-8a2aba41d1e5 | configs/rl_target_selected.yaml | 0 | finished | 8.8 | answer rate 0.24 -> 0.28; collapse: step 210 |
| 2026-12-04 | Colab (rohit, NVIDIA L4) | rl_bonus-s1-aa6123e4f66d | configs/rl_bonus_selected.yaml | 1 | finished | 8.4 | answer rate 0.31 -> 0.27; collapse: no |
