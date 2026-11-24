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
