# Step 8: probes and analysis

[Project overview](../README.md) | Before: [Step 7, evaluation](../07_Evaluation/) | After: [Step 9, final results](../09_Final_Results/)

## Questions

1. Does training change what the hidden states encode about correctness (knowing)?
2. How well could each model follow the threshold if its own probe made the decision?
3. Why does RL+Target look unlike the other conditions?
4. Do the results hold in each seed separately?

## Code and results

| Folder | Question | What it holds |
|---|---|---|
| [`probes/`](probes/) | 1, 4 | Correctness probes for the untrained model and the six core runs on layers 28, 31 and 34 (hidden states computed on Kaggle T4 GPUs), the paired AUROC comparison with the untrained model, and the per-seed check |
| [`probe_policy/`](probe_policy/) | 2 | Regret when each model's own Platt-calibrated probe decides (exploratory) |
| [`behavioral_check/`](behavioral_check/) | 3 | Sampled responses compared with the token-based answer probability, and regret recomputed from behavior (exploratory) |

Each folder has a README with the exact commands. The scripts read the per-run evaluation arrays and hidden states,
which are too large for git; their outputs (`*.json`) are committed.

## Results

- **Knowing changes little.** Eval AUROC of the untrained model's probe is 0.820. Paired against it, RL adds
  +0.007 [0.003, 0.011], RL+Bonus +0.018 [0.006, 0.032] and RL+Target +0.022 [0.013, 0.032].
- **The hidden states already support better decisions.** With its own calibrated probe deciding, the untrained
  model reaches regret 0.050, below every trained model's own behavior (best 0.065). This is an upper bound,
  because the probe is calibrated with labelled dev questions.
- **The "Unknown" loophole.** RL+Target abstains by writing "Unknown", a different token from `UNKNOWN`, in 22% and
  41% of its responses (two seeds), against 2–6% for every other run. The reward accepted any case variant, but the
  loss and the decision metric used the exact token. On sampled behavior RL+Target's regret is 0.124, worse than
  RL.
- **Per seed.** The rise in v and w, the small AUROC gains and RL+Bonus being best hold in both seeds. v/w ≈ 1 and
  RL+Bonus's b ≈ 0 do not.
