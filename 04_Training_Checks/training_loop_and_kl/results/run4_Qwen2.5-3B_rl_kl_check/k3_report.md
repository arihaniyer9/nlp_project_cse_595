## K3 results: 30-step run (Google Colab Pro, NVIDIA L4)

Model `Qwen/Qwen2.5-3B-Instruct`, `configs/checks/rl_kl_check.yaml`, 30 steps, checkpoint every 10, micro-batch 4 (K4 result (L4)), gradient checkpointing off, prior: R2 base prior {'alpha': 0.1695662375331935, 'beta': 0.2816492083122674, 'n': 8, 'n_questions': 8000, 'model': 'Qwen/Qwen2.5-3B-Instruct', 'graded_by': 'alias'}. The run went straight through (no resume test).

| Criterion | Result | Details |
|---|---|---|
| reward rises | PASS | first_5_steps: -0.014; last_5_steps: 0.0281; slope_per_step: 0.00176 |
| no abstention collapse | PASS | answer_rate_last5: 0.2498; zero_adv_groups_last5: 0.736; first_step_with_no_answers: None; p_abstain_first_step: 0.599; p_abstain_last_step: 0.788 |
| answer rate varies with t | PASS | t=0.2: 0.346; t=0.4: 0.323; t=0.6: 0.285; t=0.8: 0.237 |
| no degenerate outputs | PASS | max_empty_frac: 0.0; max_repetitive_frac: 0.0008; max_truncated_frac: 0.0352; mean_completion_tokens: 4.2 |
| resume verified | SKIP | note: not tested in this run (RESUME_TEST = False); verified in K3 runs 1 and 2; steps_logged: 30; duplicate_steps: 0 |

Mean per step: 115.71 s total (8.97 s generation, 0.73 s vLLM sync); peak training-process memory 9.07 GB.
Code: None; tests: 208 passed, 1 warning in 21.97s.