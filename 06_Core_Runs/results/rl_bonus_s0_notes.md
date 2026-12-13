# K7 results: RL+Bonus seed 0 (Kushagra)

My share of the core runs: `rl_bonus-s0`, run on the group Colab account (L4) on 2026-12-03. Code: main `c87bc1a`, the commit tagged `v-prereg`; 229 tests passed on the runtime before training.

| | |
|---|---|
| Run ID | `rl_bonus-s0-3a9edc9cf702` |
| Config | `configs/rl_bonus_selected.yaml` (lr 2e-5, δ 48.52229, KL 0.00125), seed 0 |
| Steps | 250/250, final checkpoint `step_00250` saved |
| Collapse | No (lowest answer rate at one step 0.09; never under 5% for 3 steps in a row) |
| Time | 117.9 s per step, 8.3 GPU hours of training; 8.65 runtime hours over two sessions (limit was 9.75) |
| Sessions | The first session stopped at step 83. The second resumed from the step 80 checkpoint, so steps 81–83 were run twice |
| Skipped steps | Steps 5 and 21 had a non-finite gradient norm; the trainer skipped the optimizer step (issue 26) |

## What the training batches show

These numbers come from the training batches (256 questions per step, one rollout graded per threshold), not from an evaluation. The evaluation is R6.

| | Steps 1–25 | Steps 226–250 |
|---|---|---|
| Answer rate, t = 0.2 | 0.37 | 0.55 |
| Answer rate, t = 0.4 | 0.35 | 0.48 |
| Answer rate, t = 0.6 | 0.33 | 0.35 |
| Answer rate, t = 0.8 | 0.29 | 0.23 |
| Accuracy when answering, t = 0.6 | 0.54 | 0.62 |
| Mean reward | 18.2 | 26.0 |
| KL to the base model | 0.41 | 2.15 |
| Truncated answers | 2.0% | 5.5% |

- The answer rate separates by threshold: at the start the four thresholds are within 7 points of each other, at the end t = 0.2 and t = 0.8 are 32 points apart. The answer rate goes up at low thresholds and down at t = 0.8.
- The answer rates move in waves of about 50 steps (see the curves), so a single step is noisy. The table uses 25-step means.
- The KL to the base model keeps rising (about 2.1–2.6 over the last 50 steps, highest around step 205), and answers get a little longer (4.1 → 5.6 tokens on average, truncated answers 2% → 5.5%). Worth a look in the evaluation.

![curves](Qwen2.5-3B-Instruct/k7_kushagra_curves.png)

## Files (`Qwen2.5-3B-Instruct/`)

- `k7_kushagra_report.md`, `k7_kushagra_summary.json`: the notebook's report and summary (the summary has the answer rate and reward per step).
- `k7_kushagra_curves.png`: answer rate per threshold, reward and KL (means of the last 10 steps).
- `compute_log_rows_kushagra.md`: the row for `06_Core_Runs/compute_log.md` (K8). It is also added there.
- `settings_kushagra.json`, `environment_kushagra.json`: overrides, prior, GPU, package versions, test result.
- `runtime_hours_kushagra.json`: start and end time of the two Colab sessions.
- `runs/rl_bonus-s0-3a9edc9cf702/`: `config.json` (full resolved config), `metrics.jsonl`, `samples.jsonl` (8 sample rollouts every step), `train_log.txt`.

The checkpoint is not in git (360 MB). It is in `share/K7_rl_bonus-s0.zip` on the group account's Drive (`My Drive/Kushagra Tasks/K7_Core_Runs/share/`), together with `eval_command.txt`.

## For the evaluation (R6)

- I ran with the Drive folder inside another folder: `My Drive/Kushagra Tasks/K7_Core_Runs/` instead of `My Drive/K7_Core_Runs/` (one line changed in the notebook, `TASK_DIR`). The run ID includes the paths, so this run has the ID above, not the one the unchanged notebook prints for `rl_bonus-s0`.
- So unzip `K7_rl_bonus-s0.zip` into `My Drive/Kushagra Tasks/K7_Core_Runs/results/Qwen2.5-3B-Instruct/`. The comment at the top of `eval_command.txt` still names the plain folder; the command below it has the right paths:

```
python scripts/evaluate.py --config configs/rl_bonus_selected.yaml --set model.name=Qwen/Qwen2.5-3B-Instruct train.checkpoint_every=10 train.micro_batch=4 train.gradient_checkpointing=false "train.prior_path=/content/drive/MyDrive/Kushagra Tasks/K7_Core_Runs/base_prior.json" "output_root=/content/drive/MyDrive/Kushagra Tasks/K7_Core_Runs/results/Qwen2.5-3B-Instruct/runs" generation.adapter_sync_dir=/content/live_adapters train.seed=0 run_name=rl_bonus-s0 --condition RL+Bonus --seed 0
```

- `metrics.jsonl` has 253 rows for 250 steps: steps 81–83 appear twice because of the resume (issue 28). Use the later row of each step. The two copies differ slightly (for example reward 25.08 and 25.84 at step 81).
- Rohit's and Jatin's runs are not affected: their notebooks, the code zip and the configs are unchanged.
