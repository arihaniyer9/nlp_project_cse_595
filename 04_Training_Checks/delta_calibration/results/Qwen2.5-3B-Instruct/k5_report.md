## K5 results: δ calibration (Google Colab Pro, NVIDIA L4)

Model `Qwen/Qwen2.5-3B-Instruct`, `configs/sweeps/calibrate_delta.yaml` (RL+Bonus, δ₀ = 0.1, λ = 0.3, lr 2e-05), 30 steps, micro-batch 4 (K4 result (L4)), prior: R2 base prior {'alpha': 0.1695662375331935, 'beta': 0.2816492083122674, 'n': 8, 'n_questions': 8000, 'model': 'Qwen/Qwen2.5-3B-Instruct', 'graded_by': 'alias'}.

| Criterion | Result | Details |
|---|---|---|
| δ recorded in a config file | **δ = 127.20776** | from clean steps; proposed file `rl_bonus_delta.yaml` |
| Gradient cosine logged every 10 steps | PASS | step 1: +0.487, step 11: +0.227, step 21: +nan |

| δ | Value |
|---|---|
| Script (`delta_calibration.json`) | 240.79172 |
| Recomputed, all steps | 240.79172 |
| Clean steps only (15) | 127.20776 |
| steps 1-10 | 97.32383 |
| steps 11-20 | 583.75249 |
| steps 21-30 | 7224.34871 |
| Recommended, for λ = 0.1 | 42.40259 |
| Recommended, for λ = 0.3 | 127.20776 |
| Recommended, for λ = 1.0 | 424.02588 |

Collapse check: answer rate 0.2301 (first 5 steps) → 0.0006 (last 5), lowest 0.0 at step 16; first collapsed step: 16; zero-advantage groups 0.781 → 0.997.

Note: δ = 127.20776 is larger than the task reward range (1 − t ∈ [0.2, 0.8]), so the bonus would dominate the reward. To discuss before K6.

Mean per step: 86.79 s (7.57 s generation, 0.73 s vLLM sync); peak training-process memory 8.76 GB.
Code: main 58c63a9 (2026-11-26) + K3 notebook update for the lr 1e-5 check; tests: 200 passed, 1 warning in 18.67s.