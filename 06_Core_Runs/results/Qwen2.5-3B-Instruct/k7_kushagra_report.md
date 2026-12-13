## K7 core runs: kushagra (Google Colab, NVIDIA L4)

Model `Qwen/Qwen2.5-3B-Instruct`, micro-batch 4, checkpoints every 10 steps, prior α 0.1696 / β 0.2816. Code: main c87bc1a (2026-11-30, K6 selected configs); tests: 229 passed, 1 warning in 22.02s.

| Run | Run ID | Steps | Answer rate (first 5 → last 5) | Collapse | Reward (first 5 → last 5) | KL (last 5) | s/step | GPU h |
|---|---|---|---|---|---|---|---|---|
| rl_bonus-s0 | `rl_bonus-s0-3a9edc9cf702` | 250/250 | 0.300 → 0.357 | no | 17.604 → 25.794 | 1.883 | 117.9 | 8.3 |

Share zips (for R6): `share/K7_rl_bonus-s0.zip`

Compute log rows:

| Date | Job ID | Run ID | Config | Seed | Status | GPU-hours | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-03 | Colab (kushagra, NVIDIA L4) | rl_bonus-s0-3a9edc9cf702 | configs/rl_bonus_selected.yaml | 0 | finished | 8.3 | answer rate 0.30 -> 0.36; collapse: no |
