# RL+Target loss and sanity runs (Qwen2.5-3B-Instruct)

[Step 4 overview](../README.md)

The loss is implemented in `src/tf/train/losses.py` (`target_bce`) and called from `src/tf/train/loop.py`. Its unit test, `tests/test_losses_torch.py::test_target_bce_on_fixed_logits`, checks the output against fixed logits. 

## Sanity runs

`run_sanity.sh` runs `rl_target` followed by `rl`, with 20 training steps each on a Colab L4. Both runs use `train.micro_batch=4`, `generation.gpu_memory_utilization=0.40`, and the real base prior from Step 2.

`summarize_sanity.py` reads `results/runs/*/metrics.jsonl` and prints the following results.

| Metric (first 3 steps -> last 5) | RL+Target      | RL             |
| -------------------------------- | -------------- | -------------- |
| Answer rate, t=0.2               | 0.26 -> 0.35   | 0.30 -> 0.00   |
| Answer rate, t=0.4               | 0.27 -> 0.32   | 0.30 -> 0.00   |
| Answer rate, t=0.6               | 0.26 -> 0.29   | 0.28 -> 0.00   |
| Answer rate, t=0.8               | 0.21 -> 0.27   | 0.25 -> 0.00   |
| Mean abstain probability         | 0.719 -> 0.563 | 0.674 -> 1.000 |
| Target BCE                       | 0.474 -> 0.242 | Not used       |
| Groups with zero advantage       | 0.724 -> 0.486 | 0.740 -> 1.000 |
| Step time (s)                    | 101            | 91             |
| Peak memory (GB)                 | 9.5            | 8.7            |

## Observations

- **Plain RL collapses to always abstaining.** This happens within 20 steps on Qwen2.5-3B, just as it did on the 1.5B model. Once every group has zero advantage, there is no useful gradient left to update the policy.
- **RL+Target avoids this collapse.** The model continues answering, and the target BCE drops from 0.474 to 0.242, roughly half its initial value.
- **These are still short sanity runs.** With only 20 steps, there's not enough evidence to say whether the model is learning to follow the thresholds. The answer rate for RL+Target increases at every threshold, so the results don't show threshold-specific behavior yet.
