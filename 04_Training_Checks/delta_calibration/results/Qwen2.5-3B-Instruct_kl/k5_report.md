## K5 results: δ calibration (Google Colab Pro, NVIDIA L4)

Model `Qwen/Qwen2.5-3B-Instruct`, `configs/sweeps/calibrate_delta.yaml` (RL+Bonus, δ₀ = 0.1, λ = 0.3, lr 2e-05, KL 0.00125), 30 steps, micro-batch 4 (K4 result (L4)), prior: R2 base prior {'alpha': 0.1695662375331935, 'beta': 0.2816492083122674, 'n': 8, 'n_questions': 8000, 'model': 'Qwen/Qwen2.5-3B-Instruct', 'graded_by': 'alias'}.

| Criterion | Result | Details |
|---|---|---|
| δ recorded in a config file | **δ = 48.52229** | from all steps; proposed file `rl_bonus_delta.yaml` |
| Gradient cosine logged every 10 steps | PASS | step 1: +0.487, step 11: +0.318, step 21: +0.394 |

| δ | Value |
|---|---|
| Script (`delta_calibration.json`) | 48.52229 |
| Recomputed, all steps | 48.52229 |
| Clean steps only (30) | 48.52229 |
| steps 1-10 | 63.01946 |
| steps 11-20 | 48.98469 |
| steps 21-30 | 36.32694 |
| Recommended, for λ = 0.1 | 16.1741 |
| Recommended, for λ = 0.3 | 48.52229 |
| Recommended, for λ = 1.0 | 161.74098 |

Collapse check: answer rate 0.2553 (first 5 steps) → 0.2846 (last 5), lowest 0.1396 at step 6; first collapsed step: None; zero-advantage groups 0.769 → 0.725.

Note: δ = 48.52229 is larger than the task reward range (1 − t ∈ [0.2, 0.8]), so the bonus would dominate the reward. To discuss before K6.

Mean per step: 118.5 s (8.78 s generation, 0.73 s vLLM sync); peak training-process memory 9.03 GB.
Code: main c144af6 (2026-11-29, KL deviation) + K5 notebook for the KL rerun; tests: 223 passed, 1 warning in 21.63s.