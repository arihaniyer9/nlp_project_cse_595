## K3 results: 20-step sanity run with interrupted resume (Google Colab Pro, NVIDIA L4)

Model `Qwen/Qwen2.5-1.5B-Instruct`, `configs/rl_target.yaml`, 20 steps, checkpoint every 5, micro-batch 8 (K4 result (L4)), gradient checkpointing off, prior: placeholder Beta(1, 1). Phase A was killed with SIGKILL (process group) after the step-10 checkpoint; phase B reran the same command.

| Criterion | Result | Details |
|---|---|---|
| reward rises | CHECK | steps_1_5: -0.0585; steps_16_20: -0.0646; slope_per_step: -0.00081 |
| no abstention collapse | PASS | answer_rate_last5: 0.2703; zero_adv_groups_last5: 0.359; first_step_with_no_answers: None; p_abstain_first_step: 0.832; p_abstain_last_step: 0.784 |
| answer rate varies with t | CHECK | t=0.2: 0.236; t=0.4: 0.228; t=0.6: 0.246; t=0.8: 0.25 |
| no degenerate outputs | PASS | max_empty_frac: 0.0; max_repetitive_frac: 0.0008; max_truncated_frac: 0.0312; mean_completion_tokens: 4.8 |
| resume verified | PASS | log_line: [train] resumed from /content/drive/MyDrive/Kushagra Tasks/K3/results/Qwen2.5-1.5B-Instruct_rl_target/runs/k3_sanity-a6461e0ac8f7/checkpoints/step_00010 at step 10; steps_logged: 20; duplicate_steps: 0; loss_scale_step_10: 65536.0; loss_scale_step_11: 65536.0 |

Mean per step: 43.32 s total (7.28 s generation, 0.7 s vLLM sync); peak training-process memory 6.9 GB.
Code: 1067d8b + local branch kushagra/k1-k4 (K1-K4 + A2 fixes + per-prompt vLLM seeds, uncommitted); tests: 1 failed, 158 passed, 1 warning in 16.75s.