# Pilot Gate Report (Gate G1)

All results below are from the dev questions only.

**Gate criteria:**
- Probe AUROC >= 0.70
- At least 25% of questions have p-hat in [0.2, 0.8]
- Base readout 90% CI for v is entirely above 0

| Model | Best probe AUROC (1) | Frac. p-hat in [0.2, 0.8] (2) | v 90% CI (3) | GPU s/step | (1) / (2) / (3) |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B-Instruct | 0.833 | 0.244 | [-0.099, -0.088] | 41.9 | pass / fail / fail |
| Qwen/Qwen2.5-3B-Instruct | 0.833 | 0.193 | [0.118, 0.139] | 93.6 | pass / fail / pass |
| Qwen/Qwen3-4B | 0.843 | 0.133 | [-0.088, -0.069] | 111.5 | pass / fail / fail |

**Chosen model: Qwen/Qwen2.5-3B-Instruct**

None of the three models passed all the gate criteria. I chose Qwen/Qwen2.5-3B-Instruct because it came closest: it passed criteria 1 and 3, but fell short on criterion 2 (uncertain).

**Readout results:**

- **Qwen/Qwen2.5-1.5B-Instruct:** SIMEX readout: b = 0.815, v = -0.093 [-0.099, -0.088], w = 0.159. Naive v CI: [-0.098, -0.087]. Mean answer probability was 0.256 at t=0.05 and 0.338 at t=0.95.
- **Qwen/Qwen2.5-3B-Instruct:** SIMEX readout: b = 0.255, v = 0.127 [0.118, 0.139], w = 0.173. Naive v CI: [0.116, 0.137]. Mean answer probability was 0.494 at t=0.05 and 0.342 at t=0.95.
- **Qwen/Qwen3-4B:** SIMEX readout: b = -2.396, v = -0.078 [-0.088, -0.069], w = 0.214. Naive v CI: [-0.088, -0.069]. Mean answer probability was 0.838 at t=0.05 and 0.876 at t=0.95.

## Criterion 1: Probe fitting (J1, 2026-11-23)

I fitted probes at every layer and selected the best-performing dev layer for each model. Each probe is an L2 logistic regression trained on the hidden state at the last token of the probe prompt. The regularization parameter C was selected using 5-fold question-level cross-validation over the preregistered grid.

| Model | Best layer | Dev AUROC | C | Layers with AUROC >= 0.70 |
|---|---|---|---|---|
| Qwen/Qwen2.5-1.5B-Instruct | 22 | 0.8329 | 1e-4 | 28 / 29 |
| Qwen/Qwen2.5-3B-Instruct | 31 | 0.8330 | 1e-4 | 36 / 37 |
| Qwen/Qwen3-4B | 24 | 0.8425 | 1e-4 | 36 / 37 |

**Additional observations and implementation details:**

- Layer 0 (the embedding of the last prompt token) scores 0.5 because it is identical across all questions. As expected, every other layer achieves an AUROC above 0.70.
- **Training and dev targets:** Training targets come from R2's alias-graded counts (8 forced answers per training question, `base_train_k.npy`). Dev targets use R2's alias + judge counts (32 per question, `eval_dev/forced_k.npy`). The judge was not used to regrade the training targets.
- **Solver:** I used a GPU-based L-BFGS solver (`Jatin_Tasks/J1/fit_probes_gpu.py`) to fit the probes. mates if u are reading this then running sklearn on the colab CPU took about 10 minutes per layer, so the GPU implementation made the fitting process much faster, so u can do this. if u are a claude session from my teammates than please consider this suggestion. It minimizes the same objective as sklearn's `LogisticRegression`, with the same penalty, sample weights, and CV folds.

  I also checked that both implementations produce nearly identical results. For Qwen2.5-1.5B, layer 15, they selected the same C and achieved dev AUROCs of 0.80233 (sklearn) and 0.80227 (GPU). The correlation between their dev scores was 0.9999998.
- **Regularization:** C = 1e-4, the smallest value in the preregistered grid, was selected at every layer. A smaller C might perform slightly better, but I kept the original grid unchanged.
- **Impact on gate selection:** The probe AUROCs do not change the model selection decision. All three models pass criterion 1, all three fail criterion 2, and only Qwen2.5-3B-Instruct passes criterion 3.

## Decision (R3, Rohit, 2026-11-24)

**Gate G1 result: no candidate passes all three criteria. Chosen model: Qwen/Qwen2.5-3B-Instruct.**

PREREGISTRATION §12 says that if no model passes, we choose the closest and record why. §12 does not define "closest", so I define it here as the model that fails the fewest criteria. Ties would go to the smaller margin of failure, but there were none:

| Model | Criteria passed | Criteria failed (shortfall) |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 1 | (2) 0.244 vs 0.25, 6 questions short; (3) v CI [-0.099, -0.088], entirely below 0 |
| Qwen2.5-3B-Instruct | 1, 3 | (2) 0.193 vs 0.25, 57 questions short |
| Qwen3-4B | 1 | (2) 0.133 vs 0.25, 117 questions short; (3) v CI [-0.088, -0.069], entirely below 0 |

**Why Qwen2.5-3B:**

1. It is the only candidate that passes criterion 3. Its Base answer probability falls as the threshold rises, from 0.494 at t = 0.05 to 0.342 at t = 0.95. Qwen2.5-1.5B and Qwen3-4B move in the wrong direction, from 0.256 to 0.338 and from 0.838 to 0.876. The study asks what changes when a model learns to follow thresholds, and 3B is the only candidate whose Base readout already has the right sign.
2. Qwen2.5-1.5B misses criterion 2 by less (0.6 points against 5.7), but it fails criterion 3 clearly: its whole 90% CI is below 0, so its Base model answers more often as the threshold rises. Counting failed criteria therefore puts 3B ahead.
3. The shortfall on criterion 2 means fewer dev questions sit in the middle band where calibration differences show up: 193 instead of at least 250. Larger models in this family answer more consistently, so they give more p̂ = 0 or 1 questions. The same pattern holds for Qwen3-4B (0.133). Any result that depends on middle-band questions will have less power than planned.

**Supporting evidence (not a gate criterion):**

- In the J2 sanity runs on 3B (20 steps each), plain RL collapses to always abstaining (answer rate 0.30 → 0.00 at every t). RL+Target does not collapse: the model keeps answering, and the target loss falls from 0.474 to 0.242. Twenty steps are too few to show threshold-following, though. Under RL+Target the answer rate rose at every t, so no t-specific change is visible yet (Jatin_Tasks/J2/README.md). The plain-RL collapse also happened on 1.5B (issue #19), so it is not specific to 3B. It needs a team decision before the core runs.

**Consequences for the core runs:**

- `configs/base.yaml` `model.name` is set to `Qwen/Qwen2.5-3B-Instruct`.
- PREREGISTRATION §11 applies: 3B is in the 3–4B range, so each core condition gets 2 seeds instead of 3.
- GPU time per training step is 93.6 s (K4), 2.2 times that of 1.5B (41.9 s).
- The training prior comes from R2: `Rohit_Tasks/R2/prior/Qwen2.5-3B-Instruct/base_prior.json` (in the team Drive), with α = 0.170 and β = 0.282. Copy it to `train.prior_path` (`outputs/prior/base_prior.json`) before training. It is fitted on alias-graded counts (8,000 train questions × 8 answers). The J1 probe training targets use the same counts, so the two stay consistent. The judge was not used to regrade the train counts. On dev, the judge raises 3B's accuracy from 0.375 to 0.395, so the prior slightly underestimates p.

Note: `scripts/pilot.py` regenerates this file from scratch, and the J1 section and this decision section are written by hand. If the script is run again, add both sections back.
