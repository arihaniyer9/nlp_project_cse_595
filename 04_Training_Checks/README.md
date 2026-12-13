# Step 4: training checks

[Project overview](../README.md) | Before: [Step 3, model selection](../03_Model_Selection_Pilot/) | After: [Step 5, sweeps](../05_Sweeps/)

## Question

Does the training loop work on a real GPU, how long does a step take, and does RL train stably when abstaining
is an option?

## Code and results

| Folder | What it holds |
|---|---|
| [`training_loop_and_kl/`](training_loop_and_kl/) | Colab notebook for the Dr. GRPO training loop (checkpointing, resume after a hard kill, logging, memory) and four short runs. `run3` is plain RL at learning rate 1e-5 and `run4` the same run with the KL term; Figure 4 of the report compares them |
| [`step_time/`](step_time/) | GPU time per training step for each candidate on an L4: 41.9 s (1.5B), 93.6 s (3B), 111.5 s (4B) |
| [`sanity_runs/`](sanity_runs/) | 20-step sanity runs of RL and RL+Target on the 3B model, and the RL+Target loss test |
| [`delta_calibration/`](delta_calibration/) | Calibration of the RL+Bonus reward δ: the first run without the KL term (collapsed) and the rerun with it |

Training code: [`../src/tf/train/`](../src/tf/train/) and [`../scripts/train.py`](../scripts/train.py);
δ calibration: [`../scripts/calibrate_delta.py`](../scripts/calibrate_delta.py).

## Results

- **Plain RL collapses to always abstaining.** On both the 1.5B and the 3B model, the answer rate fell to almost
  zero within 20 steps. Once every rollout in a group abstains, all rewards are equal and the gradient vanishes.
  A lower learning rate only slowed the collapse: at 1e-5 the answer rate fell from 0.31 (steps 1–5) to 0.08
  (steps 11–20).
- **A KL term prevents it.** A KL penalty toward the untrained model (k3 estimator, coefficient 0.00125) kept the
  answer rate at 0.33 in the same run. It is used in RL, RL+Target and RL+Bonus and was added as a documented
  deviation before any sweep or evaluation result.
- **δ for RL+Bonus.** Matching the bonus gradient on the decision token to the RL+Target loss (λ = 0.3) gave
  δ = 48.52 over 30 steps with the KL term. The first calibration, without it, was corrupted by the collapse.
