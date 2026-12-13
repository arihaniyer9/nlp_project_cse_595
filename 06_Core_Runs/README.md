# Step 6: core training runs

[Project overview](../README.md) | Before: [Step 5, sweeps](../05_Sweeps/) | After: [Step 7, evaluation](../07_Evaluation/)

## What was run

Seven LoRA training runs of Qwen2.5-3B-Instruct with the selected configurations, 250 steps (one epoch) each,
on Colab L4 GPUs, about 68 GPU hours in total. Plus one TAPS run.

| Condition | Config | Seeds | What it adds to RL |
|---|---|---|---|
| RL | [`rl_selected.yaml`](../configs/rl_selected.yaml) | 0, 1 | (Dr. GRPO on the threshold reward, KL term) |
| RL+Target | [`rl_target_selected.yaml`](../configs/rl_target_selected.yaml) | 0, 1 | A cross-entropy loss (λ = 0.3) on the first-token answer-or-abstain decision |
| RL+Bonus | [`rl_bonus_selected.yaml`](../configs/rl_bonus_selected.yaml) | 0, 1 | A reward bonus of ±δ (δ = 48.5) when the decision matches the label |
| RL, 2 epochs | [`rl_2epoch.yaml`](../configs/rl_2epoch.yaml) | 0 | 500 steps instead of 250, to check undertraining |
| TAPS | [`taps_accuracy.yaml`](../configs/taps_accuracy.yaml) | 0 | Not RL on the threshold: accuracy-only training, then a calibrated probe decides |

## Code and results

| File or folder | What it holds |
|---|---|
| `K7_Core_Runs_*.ipynb` | The three Colab notebooks that trained the runs, one per account. [`Running_the_Notebooks.md`](Running_the_Notebooks.md) explains how they were run |
| [`base_prior.json`](base_prior.json) | The beta-binomial prior (fitted to the untrained model) used for the decision label |
| [`results/Qwen2.5-3B-Instruct/runs/`](results/Qwen2.5-3B-Instruct/runs/) | Per run: `config.json`, `metrics.jsonl` (every training step) and `samples.jsonl` (sampled rollouts) |
| [`results/Qwen2.5-3B-Instruct/`](results/Qwen2.5-3B-Instruct/) | Per-account reports, environments, runtimes and the evaluation commands |
| [`compute_log.md`](compute_log.md) | One row per run: account, GPU hours, answer rate, collapse check |
| [`taps/`](taps/) | The TAPS run, its probes and the calibrated selector |

Checkpoints (about 360 MB per run) are not in git.

## Result

No RL or RL+Bonus run collapsed. Both RL+Target runs fell below 5% answers for three steps in a row during training
(seed 1 from step 45), which [Step 8](../08_Probes_and_Analysis/) traces to the model abstaining with "Unknown"
instead of `UNKNOWN`. Training curves are in Figure 4 of the report.
