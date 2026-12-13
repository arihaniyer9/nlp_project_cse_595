# Compute log

One row per training run of [Step 6](README.md).

| Date | Job ID | Run ID | Config | Seed | Status | GPU-hours | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-03 | Colab (jatin, NVIDIA L4) | rl-s1-b5b6907ce150 | configs/rl_selected.yaml | 1 | finished | 8.6 | answer rate 0.30 -> 0.37; collapse: no |
| 2026-12-03 | Colab (kushagra, group account, NVIDIA L4) | rl_bonus-s0-3a9edc9cf702 | configs/rl_bonus_selected.yaml | 0 | finished | 8.3 | K7 core run, 250/250 steps; answer rate 0.30 -> 0.36; collapse: no; resumed once from step 80 (3 steps redone, included in the GPU hours); 8.65 runtime hours; notes in results/rl_bonus_s0_notes.md |
| 2026-12-04 | Colab (jatin, NVIDIA L4) | rl_target-s1-f541e9696520 | configs/rl_target_selected.yaml | 1 | finished | 9.0 | answer rate 0.28 -> 0.11; collapse: step 45 |
| 2026-12-05 | Colab (jatin, NVIDIA L4) | rl_2epoch-s0-6f6b4077456b | configs/rl_2epoch.yaml | 0 | finished | 16.8 | answer rate 0.26 -> 0.32; collapse: no |
| 2026-12-04 | Colab (rohit, NVIDIA L4) | rl-s0-3f14ab88e8a4 | configs/rl_selected.yaml | 0 | finished | 8.2 | answer rate 0.26 -> 0.20; collapse: no |
| 2026-12-04 | Colab (rohit, NVIDIA L4) | rl_target-s0-8a2aba41d1e5 | configs/rl_target_selected.yaml | 0 | finished | 8.8 | answer rate 0.24 -> 0.28; collapse: step 210 |
| 2026-12-04 | Colab (rohit, NVIDIA L4) | rl_bonus-s1-aa6123e4f66d | configs/rl_bonus_selected.yaml | 1 | finished | 8.4 | answer rate 0.31 -> 0.27; collapse: no |
