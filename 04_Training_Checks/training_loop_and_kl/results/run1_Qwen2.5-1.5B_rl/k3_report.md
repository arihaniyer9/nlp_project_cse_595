## K3 results: 20-step sanity run with interrupted resume (Google Colab Pro, NVIDIA L4)

Model `Qwen/Qwen2.5-1.5B-Instruct`, `configs/rl.yaml`, 20 steps, checkpoint every 5, micro-batch 8 (K4 result (L4)), gradient checkpointing off, prior: placeholder Beta(1, 1). Phase A was killed with SIGKILL (process group) after the step-10 checkpoint; phase B reran the same command.

| Criterion | Result | Details |
|---|---|---|
| reward rises | PASS | steps_1_5: -0.0274; steps_16_20: 0.0; slope_per_step: 0.00178 |
| answer rate varies with t | CHECK | t=0.2: 0.023; t=0.4: 0.023; t=0.6: 0.026; t=0.8: 0.032 |
| no degenerate outputs | PASS | max_empty_frac: 0.0; max_repetitive_frac: 0.0; max_truncated_frac: 0.0453; mean_completion_tokens: 4.7 |
| resume verified | PASS | log_line: [train] resumed from /content/drive/MyDrive/Kushagra Tasks/K3/results/runs/k3_sanity-2005985c9940/checkpoints/step_00010 at step 10; steps_logged: 20; duplicate_steps: 0; loss_scale_step_10: 65536.0; loss_scale_step_11: 65536.0 |

Mean per step: 37.01 s total (5.66 s generation, 0.68 s vLLM sync); peak training-process memory 6.11 GB.
Code: 1067d8b + local branch kushagra/k1-k4 (K1-K4 + A2 prompt fixes, uncommitted); tests: 1 failed, 158 passed, 1 warning in 16.53s.