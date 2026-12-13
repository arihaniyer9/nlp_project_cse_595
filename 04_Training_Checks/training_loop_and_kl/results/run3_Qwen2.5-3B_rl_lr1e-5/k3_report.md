## K3 results: 30-step run (Google Colab Pro, NVIDIA L4)

Model `Qwen/Qwen2.5-3B-Instruct`, `configs/sweeps/rl_lr1e-5.yaml`, 30 steps, checkpoint every 10, micro-batch 4 (K4 result (L4)), gradient checkpointing off, prior: R2 base prior {'alpha': 0.1695662375331935, 'beta': 0.2816492083122674, 'n': 8, 'n_questions': 8000, 'model': 'Qwen/Qwen2.5-3B-Instruct', 'graded_by': 'alias'}. The run went straight through (no resume test).

| Criterion | Result | Details |
|---|---|---|
| reward rises | PASS | first_5_steps: -0.0144; last_5_steps: 0.0245; slope_per_step: 0.00159 |
| no abstention collapse | PASS | answer_rate_last5: 0.1646; zero_adv_groups_last5: 0.78; first_step_with_no_answers: None; p_abstain_first_step: 0.599; p_abstain_last_step: 0.812 |
| answer rate varies with t | PASS | t=0.2: 0.174; t=0.4: 0.161; t=0.6: 0.149; t=0.8: 0.126 |
| no degenerate outputs | PASS | max_empty_frac: 0.0; max_repetitive_frac: 0.0008; max_truncated_frac: 0.0437; mean_completion_tokens: 3.9 |
| resume verified | SKIP | note: not tested in this run (RESUME_TEST = False); verified in K3 runs 1 and 2; steps_logged: 30; duplicate_steps: 0 |

Mean per step: 91.35 s total (8.39 s generation, 0.73 s vLLM sync); peak training-process memory 8.94 GB.
Code: main 58c63a9 (2026-11-26) + K3 notebook update for the lr 1e-5 check; tests: 200 passed, 1 warning in 17.55s.