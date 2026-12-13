## K7 core runs: jatin (Google Colab, NVIDIA L4)

Model `Qwen/Qwen2.5-3B-Instruct`, micro-batch 4, checkpoints every 10 steps, prior α 0.1696 / β 0.2816. Code: main c87bc1a (2026-11-30, K6 selected configs); tests: 229 passed, 1 warning in 22.15s.

| Run | Run ID | Steps | Answer rate (first 5 → last 5) | Collapse | Reward (first 5 → last 5) | KL (last 5) | s/step | GPU h |
|---|---|---|---|---|---|---|---|---|
| rl-s1 | `rl-s1-b5b6907ce150` | 250/250 | 0.300 → 0.369 | no | -0.024 → 0.053 | 0.706 | 120.2 | 8.6 |
| rl_target-s1 | `rl_target-s1-f541e9696520` | 250/250 | 0.285 → 0.115 | from step 45 | -0.022 → 0.014 | 4.760 | 125.2 | 9.0 |
| rl_2epoch-s0 | `rl_2epoch-s0-6f6b4077456b` | 500/500 | 0.262 → 0.321 | no | -0.007 → 0.079 | 0.977 | 119.1 | 16.8 |

Share zips (for R6): `share/K7_rl-s1.zip`, `share/K7_rl_target-s1.zip`, `share/K7_rl_2epoch-s0.zip`

Compute log rows:

| Date | Job ID | Run ID | Config | Seed | Status | GPU-hours | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-06 | Colab (jatin, NVIDIA L4) | rl-s1-b5b6907ce150 | configs/rl_selected.yaml | 1 | finished | 8.6 | answer rate 0.30 -> 0.37; collapse: no |
| 2026-12-06 | Colab (jatin, NVIDIA L4) | rl_target-s1-f541e9696520 | configs/rl_target_selected.yaml | 1 | finished | 9.0 | answer rate 0.28 -> 0.11; collapse: step 45 |
| 2026-12-06 | Colab (jatin, NVIDIA L4) | rl_2epoch-s0-6f6b4077456b | configs/rl_2epoch.yaml | 0 | finished | 16.8 | answer rate 0.26 -> 0.32; collapse: no |
