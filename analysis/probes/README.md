# J4 correctness probes (RL, RL+Target, RL+Bonus × 2 seeds)

Added 2026-12-07 (Arihan). Protocol as in PREREGISTRATION §16 and `scripts/fit_probes.py`, with one deviation: only hidden-state layers 28, 31 and 34 were cached and fitted (Deviation 2026-12-07; no Colab units left, so the hidden states were computed on free Kaggle T4 GPUs and the arrays kept small). The best layer is chosen on dev among these three.

## How it was run

1. Kaggle (`probes_kaggle.ipynb`, code snapshot `c87bc1a` = `v-prereg`): for each run, `scripts/evaluate.py --split train --k-forced 8 --skip-utility` (alias-graded correct counts on the 8,000 train questions) and `scripts/cache_probes.py` (last-token states of the threshold-free probe prompt on train, dev and eval, and of the threshold prompt at t = 0.25, 0.55, 0.85 on eval), keeping layers 28, 31, 34.
2. Locally: `fit_probes_sliced.py` fits one L2 logistic probe per layer (C by 5-fold CV on train questions, each question weighted by its correct counts; dev/eval targets are the R6 judged counts, K = 32), picks the best dev layer, writes `eval_scores.npy` / `dev_scores.npy` into the run folders, and copies `auroc_by_layer.csv` and `summary.json` to `results/<run_id>/`.
3. `scripts/aggregate_results.py` with R6's run list and the probe scores: `results_with_probes.json` (identical to `Rohit_Tasks/R6/results.json` except for the probe-based entries).

## Results

| Run | Best layer | Dev AUROC | Eval AUROC | Transfer AUROC (t = 0.25 / 0.55 / 0.85) |
|---|---|---|---|---|
| RL s0 / s1 | 31 / 31 | 0.835 / 0.833 | 0.827 / 0.826 | 0.77 / 0.77 / 0.76 · 0.76 / 0.76 / 0.76 |
| RL+Target s0 / s1 | 28 / 28 | 0.850 / 0.842 | 0.842 / 0.842 | 0.84 / 0.84 / 0.84 · 0.84 / 0.84 / 0.84 |
| RL+Bonus s0 / s1 | 31 / 31 | 0.837 / 0.846 | 0.829 / 0.846 | 0.78 / 0.77 / 0.76 · 0.81 / 0.81 / 0.81 |

Reference: Base (J1, dev only) best layer 31, dev AUROC 0.833 (layers 28 / 31 / 34: 0.827 / 0.833 / 0.817); TAPS (J3) best layer 28, dev 0.847, eval 0.838.

Condition-level eval AUROC (mean over seeds, 90% bootstrap CI over seeds and questions; `results_with_probes.json`): RL 0.826 [0.815, 0.837], RL+Target 0.842 [0.831, 0.852], RL+Bonus 0.838 [0.823, 0.852].

- **H1 stays "not testable"**: its precondition (RL+Target has lower regret than RL) fails, 0.002 [−0.006, 0.009]. Its probe input is reported anyway: AUROC(RL+Target) − AUROC(RL) = +0.015 [0.008, 0.023], which would be "inconclusive" under the H1 rule (the CI is neither inside nor outside ±0.02).
- Descriptively, every trained model's dev AUROC is within about +0.02 of Base's (0.833), while the readout's v and w roughly double with training (`Rohit_Tasks/R6/results.json`). A paired comparison with Base on the eval questions needs Base's probe on the same layers (Base hidden states being cached on Kaggle; Base train counts from R2 `base_train_k.npy`).
- Transfer: probes trained on threshold-free states keep their AUROC on threshold-prompt states for RL+Target (0.84) but lose 0.04–0.07 for RL and RL+Bonus.

## Files

- `fit_probes_sliced.py`: the fitting script (inputs: Kaggle output and R6 eval counts).
- `results/<run_id>/auroc_by_layer.csv`, `results/<run_id>/summary.json`: per-run probe results.
- `results_with_probes.json`: aggregation with probe scores (secondary readout, probe AUROC per condition, H1 inputs).
