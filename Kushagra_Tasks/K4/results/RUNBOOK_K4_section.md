## K4 results: seconds per training step (Google Colab Pro)

Condition timed: `rl_target` (upper bound for the core conditions); vLLM generation, `gpu_memory_utilization` 0.45, float16, 1280 completions per step; mean of the timed steps after one warm-up step.

| Model | GPU | Micro-batch | Grad. checkpointing | s/step | Generation | Learning | vLLM sync | Peak train mem (GB) | h per 250 steps | h for full plan (3,380 steps) |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | L4 | 8 | no | **41.9** | 7.7 | 33.7 | 0.4 | 6.93 | 2.91 | 39.3 |
| Qwen2.5-3B-Instruct | L4 | 4 | no | **93.6** | 8.6 | 84.5 | 0.5 | 9.46 | 6.5 | 87.9 |
| Qwen3-4B | L4 | 4 | no | **111.5** | 9.8 | 101.1 | 0.5 | 11.59 | 7.74 | 104.7 |

Micro-batch attempts (largest first):

- Qwen2.5-1.5B-Instruct (L4): 32 OOM, 16 OOM, 8 fits
- Qwen2.5-3B-Instruct (L4): 32 OOM, 16 OOM, 8 OOM, 4 fits
- Qwen3-4B (L4): 32 OOM, 16 OOM, 8 OOM, 4 fits

Notes:
- Placeholder prior Beta(1, 1); the R2 prior changes labels only, not the computation.
- `step_time.json` per candidate and GPU is in `K4/results/<gpu>/<model>/` for `scripts/pilot.py`.
- Code: 1067d8b + local branch kushagra/k1-k4 (K1-K4 + A2 prompt fixes, uncommitted); tests: 1 failed, 158 passed, 1 warning in 16.39s.