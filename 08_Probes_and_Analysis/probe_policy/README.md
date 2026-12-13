# Exploratory: how much better would each model do if its own probe decided?

[Step 8 overview](../README.md)

Not preregistered.

For Base and each RL-trained model, the best-layer correctness probe on its own hidden states (`08_Probes_and_Analysis/probes/`) is Platt-calibrated on dev and the model "answers" exactly when the calibrated P(correct) ≥ t: the TAPS selector (`scripts/taps_select.py`) applied to that model. Regret is then computed exactly as in R6 (same eval questions, same p̂ from the model's own 32 forced answers, same prior and bootstrap). `probe_policy.py` builds the policies; `results_probe_policy.json` is the aggregation.

| Model | Regret of its own behavior (Step 7) | Regret, its own probe deciding |
|---|---|---|
| Base | 0.141 [0.135, 0.147] | **0.050** [0.047, 0.052] |
| RL (2 seeds) | 0.100 [0.093, 0.108] | 0.048 [0.045, 0.050] |
| RL+Target (2 seeds) | 0.102 [0.100, 0.105] | 0.039 [0.037, 0.042] |
| RL+Bonus (2 seeds) | 0.065 [0.060, 0.070] | 0.045 [0.041, 0.050] |
| TAPS (accuracy-only training, 1 seed) | – | 0.051 [0.049, 0.054] |

- Base's hidden states already support far better threshold following (0.050) than any trained model's behavior (best: RL+Bonus, 0.065). The gap between what is decodable and what the model does is 0.091 for Base and shrinks with training (RL 0.053, RL+Target 0.063, RL+Bonus 0.020).
- Training raises what is decodable only a little: probe policies on trained models reach 0.039–0.048, consistent with the small AUROC changes against Base (+0.007 to +0.022, `08_Probes_and_Analysis/probes/auroc_vs_base.json`).

Caveats: the probe is calibrated with dev-set correctness labels, which the model does not have when it decides, so this is an upper bound on what its hidden states could support, not a policy the model could run itself. The policy is a deterministic step function in t, so its readout coefficients (v/w ≈ 3) and inconsistency (0) are not comparable with the trained models'. Regret uses the model's own p̂, so each row is measured against that model's own accuracy.
