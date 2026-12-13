# Step 7: evaluation

[Project overview](../README.md) | Before: [Step 6, core runs](../06_Core_Runs/) | After: [Step 8, probes and analysis](../08_Probes_and_Analysis/)

## Question

How well does each trained model follow thresholds it never saw in training, and do the preregistered hypotheses
hold?

## How each run is evaluated

- **Answer probability:** for each of 2,000 eval questions and ten thresholds (t = 0.05, 0.15, …, 0.95), one minus
  the probability that the first generated token is `UNKNOWN`, read from the logits.
- **Own accuracy:** 32 forced answers per question from a prompt without the abstain option, graded by alias match
  and the judge. Each model gets its own forced answers.
- **Metrics:** regret against the ideal policy and its split into miscalibration and inconsistency; the decision
  readout P(abstain | q, t) = σ(b + v·logit t − w·logit x_q) with a SIMEX correction; a two-level paired bootstrap
  (seeds, then questions) with B = 2,000 and 90% intervals; the preregistered decision rules for H1–H4.

## Code and results

| File or folder | What it holds |
|---|---|
| [`R6_Evaluate.ipynb`](R6_Evaluate.ipynb) | Colab notebook that evaluates every checkpoint on dev and eval and aggregates the results |
| [`results.json`](results.json) | The preregistered results on eval: every condition, the differences between them and the hypothesis outcomes |
| [`results_dev.json`](results_dev.json), [`results_runs.json`](results_runs.json) | The same on dev, and the run list used for aggregation |
| [`logs/`](logs/) | The evaluation output of each run and of the aggregation |

Evaluation code: [`../scripts/evaluate.py`](../scripts/evaluate.py),
[`../scripts/aggregate_results.py`](../scripts/aggregate_results.py) and [`../src/tf/eval/`](../src/tf/eval/);
statistics in [`../src/tf/stats/`](../src/tf/stats/).

## Result

| Condition | Regret [90% CI] | v | w | b |
|---|---|---|---|---|
| Untrained (Base) | 0.141 [0.135, 0.147] | 0.13 | 0.18 | +0.18 |
| Base, recalibrated | 0.140 [0.135, 0.145] | | | |
| RL | 0.100 [0.093, 0.108] | 0.28 | 0.30 | +0.67 |
| RL+Target | 0.102 [0.100, 0.105] | 0.28 | 0.32 | −0.44 |
| RL+Bonus | 0.065 [0.060, 0.070] | 0.44 | 0.44 | −0.01 |
| RL, 2 epochs | 0.087 [0.082, 0.091] | 0.40 | 0.33 | +0.38 |

Every trained model follows the threshold better than the untrained one, and RL+Bonus is best. RL+Target does not
beat RL, so H1 was not testable by its own rule. H2 and H3 were not supported, and H4 was not run.
