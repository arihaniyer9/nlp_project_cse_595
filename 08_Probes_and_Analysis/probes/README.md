# Correctness probes (untrained model, RL, RL+Target, RL+Bonus × 2 seeds)

[Step 8 overview](../README.md)

Protocol as in PREREGISTRATION §16 and `scripts/fit_probes.py`, with one deviation: only hidden-state layers 28, 31 and 34 were cached and fitted (Deviation 2026-12-07; no Colab units left, so the hidden states were computed on free Kaggle T4 GPUs and the arrays kept small). The best layer is chosen on dev among these three.

## How it was run

1. Kaggle ([`probes_kaggle.ipynb`](probes_kaggle.ipynb) for the core runs, [`probes_base_kaggle.ipynb`](probes_base_kaggle.ipynb) for the untrained model; code snapshot `c87bc1a` = `v-prereg`): for each run, `scripts/evaluate.py --split train --k-forced 8 --skip-utility` (alias-graded correct counts on the 8,000 train questions) and `scripts/cache_probes.py` (last-token states of the threshold-free probe prompt on train, dev and eval, and of the threshold prompt at t = 0.25, 0.55, 0.85 on eval), keeping layers 28, 31, 34.
2. Locally: `fit_probes_sliced.py` fits one L2 logistic probe per layer (C by 5-fold CV on train questions, each question weighted by its correct counts; dev/eval targets are the R6 judged counts, K = 32), picks the best dev layer, writes `eval_scores.npy` / `dev_scores.npy` into the run folders, and copies `auroc_by_layer.csv` and `summary.json` to `results/<run_id>/`.
3. `scripts/aggregate_results.py` with R6's run list and the probe scores: `results_with_probes.json` (identical to `07_Evaluation/results.json` except for the probe-based entries).

## Results

| Run | Best layer | Dev AUROC | Eval AUROC | Transfer AUROC (t = 0.25 / 0.55 / 0.85) |
|---|---|---|---|---|
| RL s0 / s1 | 31 / 31 | 0.835 / 0.833 | 0.827 / 0.826 | 0.77 / 0.77 / 0.76 · 0.76 / 0.76 / 0.76 |
| RL+Target s0 / s1 | 28 / 28 | 0.850 / 0.842 | 0.842 / 0.842 | 0.84 / 0.84 / 0.84 · 0.84 / 0.84 / 0.84 |
| RL+Bonus s0 / s1 | 31 / 31 | 0.837 / 0.846 | 0.829 / 0.846 | 0.78 / 0.77 / 0.76 · 0.81 / 0.81 / 0.81 |
| Base (same pipeline) | 31 | 0.833 | 0.819 | 0.75 / 0.75 / 0.74 |

Base was cached on Kaggle with the same code (no adapter) and fitted with R2's train counts (`base_train_k.npy`); its dev AUROCs (0.8266 / 0.8330 / 0.8170 at layers 28 / 31 / 34) reproduce J1's, which checks the Kaggle pipeline. TAPS (J3): best layer 28, dev 0.847, eval 0.838.

Condition-level eval AUROC (mean over seeds, 90% bootstrap CI over seeds and questions; `results_with_probes.json`): RL 0.826 [0.815, 0.837], RL+Target 0.842 [0.831, 0.852], RL+Bonus 0.838 [0.823, 0.852].

- **H1 stays "not testable"**: its precondition (RL+Target has lower regret than RL) fails, 0.002 [−0.006, 0.009]. Its probe input is reported anyway: AUROC(RL+Target) − AUROC(RL) = +0.015 [0.008, 0.023], which would be "inconclusive" under the H1 rule (the CI is neither inside nor outside ±0.02).
- **Paired comparison with Base** (descriptive, `compare_to_base.py` → `auroc_vs_base.json`; two-level bootstrap, B = 2,000, 90% CIs, the proposal's ±0.02 margin):

  | Condition | Eval AUROC | Minus Base | vs ±0.02 |
  |---|---|---|---|
  | Base | 0.820 [0.807, 0.831] | – | – |
  | RL | 0.827 [0.815, 0.837] | +0.007 [+0.003, +0.011] | within (unchanged) |
  | RL+Target | 0.842 [0.831, 0.852] | +0.022 [+0.013, +0.032] | inconclusive |
  | RL+Bonus | 0.838 [0.823, 0.852] | +0.018 [+0.006, +0.032] | inconclusive |

  The aggregation's preregistered secondary result, AUROC(RL+Target) − AUROC(Base), gives the same +0.022 [0.013, 0.032]. Training changes probe AUROC by at most about +0.02–0.03, while the readout's v and w roughly double (`07_Evaluation/results.json`). See also `08_Probes_and_Analysis/probe_policy/` (what a probe-readout policy on each model's own states achieves).
- Transfer: probes trained on threshold-free states keep their AUROC on threshold-prompt states for RL+Target (0.84) but lose 0.04–0.07 for RL and RL+Bonus.

## Per seed (`per_seed.py` → `per_seed.json`)

Readout and regret per seed from `08_Probes_and_Analysis/behavioral_check/results_token_seed{0,1}.json` (preregistered token-based metrics); probe AUROC minus Base per run, paired bootstrap over eval questions (B = 2,000, 90% CI).

| Run | Regret | v | w | b | v/w | Probe AUROC − Base |
|---|---|---|---|---|---|---|
| Base | 0.141 | 0.13 | 0.18 | +0.18 | 0.72 | – |
| RL s0 / s1 | 0.096 / 0.105 | 0.35 / 0.23 | 0.31 / 0.29 | +0.81 / +0.54 | 1.15 / 0.77 | +0.008 [+0.004, +0.011] / +0.006 [+0.002, +0.011] |
| RL+Target s0 / s1 | 0.102 / 0.102 | 0.30 / 0.26 | 0.32 / 0.33 | −0.48 / −0.41 | 0.94 / 0.80 | +0.023 [+0.013, +0.032] / +0.022 [+0.013, +0.031] |
| RL+Bonus s0 / s1 | 0.068 / 0.063 | 0.52 / 0.38 | 0.44 / 0.48 | −0.40 / +0.40 | 1.18 / 0.79 | +0.010 [+0.003, +0.016] / +0.027 [+0.019, +0.035] |

Holds in both seeds: v and w rise above Base in every run (acting); probe AUROC gains over Base are small in every run (+0.006 to +0.027; RL within ±0.02 in both); RL+Bonus has the lowest regret; RL leans toward abstaining (b > 0). Does not hold per seed: v/w near 1 (seed 0: 0.94–1.18 for every condition, seed 1: 0.77–0.80) and RL+Bonus having no bias (its pooled b ≈ 0 averages −0.40 and +0.40).

## Files

- `fit_probes_sliced.py`: the fitting script (inputs: Kaggle output and R6 eval counts).
- `results/<run_id>/auroc_by_layer.csv`, `results/<run_id>/summary.json`: per-run probe results.
- `results_with_probes.json`: aggregation with probe scores, including Base's (secondary readout, probe AUROC per condition, H1 inputs).
- `compare_to_base.py`, `auroc_vs_base.json`: paired AUROC differences to Base.
- `results/base-Qwen2.5-3B-Instruct/`: Base's probe on the same layers.
- `per_seed.py`, `per_seed.json`: the per-seed check above.
