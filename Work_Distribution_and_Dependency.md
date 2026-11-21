# Work Distribution and Dependencies

Who does what, in which order, and which task waits on which. The task definitions, dates and acceptance criteria are in [docs/TASKS.md](docs/TASKS.md); this page shows the flow between them.

Last updated: 2026-11-19.

---

## 1. Milestones

```
M0 Setup & data ──► M1 Pilot: choose the model (Gate G1) ──► M2 Training loop ready ──► M3 Sweeps + core runs queued (Gate G2)
   (Nov 12–15)            (by Nov 18)                            (by Nov 21)                   (by Nov 25)
                                                                                                    │
M6 Stretch goals + final report ◄── M5 Hypothesis tests + presentation ◄── M4 Runs evaluated + probes ◄┘
   (by Dec 16)                          (by Dec 6)                             (by Dec 2)
```

| Milestone | Tasks |
|---|---|
| **M0** Setup & data | A1, A2, A3, K1 |
| **M1** Pilot & model choice (Gate G1) | K2, K4, J1, R1, R2, R3 |
| **M2** Training loop ready | K3, J2, A4 |
| **M3** Sweeps done, core runs queued (Gate G2) | K5, K6, K7, R5 |
| **M4** Runs evaluated, probes done | K8, J3, J4, R4, R6, A5 |
| **M5** Hypothesis tests & presentation ready | J5, R7, A6 |
| **M6** Stretch goals & final report | J6, R8, A7, S3 |

## 2. Critical path

A delay in any of these delays everything after it:

**K4 + J1 + R2 → R3 (model choice) → K3 → J2 → K5 → K6 → K7 → K8 → R6 + J4 → R7 → A6 / S3**

```
           ┌─ K4 (step time) ─┐
K1 → K2 ───┤                  ├─► R3: choose model ─► K3 ─► J2 ─► K5 ─► K6 ─► K7 ─► K8 ─┬─► R6 ─┐
           │  J1 (probes) ────┤                                                           └─► J4 ─┼─► R7 ─► A6, S3
           └─ R2 (p̂, prior) ──┘                                                                   │
                                                                              R5 (frozen rules) ──┘
```

---

## 3. Per person

### Arihan: data, grading, figures, writing

| Order | Task | Dates | Needs from | Gives to |
|---|---|---|---|---|
| 1 | **A1** Data splits (8k/1k/2k, seed 595) | Nov 13–14 | n/a | Everyone (question IDs) |
| 2 | **A3** Alias-match grader | Nov 14–15 | n/a | Everyone (correct/wrong grading) |
| 3 | **A2** Prompt templates + abstain-token check | Nov 13–15 | Review (Kushagra) | R2, J1, K3, all evaluation |
| 4 | **A4** 200-item hand-label audit of grader and judge | Nov 17–20 | **R1** (judge) | Confidence in all grading |
| 5 | **A5** Figures module (mock, then real results) | Nov 23–Dec 1 | **R6** for real results | A6, final report |
| 6 | **A6** Presentation slides | Dec 2–6 | A5, **R7** | Presentation |
| 7 | **A7** Final report: LaTeX, related work, figures, formatting | Dec 9–16 | A6 | Final report |

### Jatin: probes, RL+Target, TAPS, steering

| Order | Task | Dates | Needs from | Gives to |
|---|---|---|---|---|
| 1 | **J1** Pilot probes: cache states, correctness-probe AUROC per layer, all three candidates | Nov 15–18 | GPU setup (K1, RUNBOOK) | **R3** (gate criterion 1) |
| 2 | **J2** RL+Target loss (λ · BCE on the decision token) | Nov 17–21 | **K3** | **K5**, K6, K7 |
| 3 | **J3** TAPS: accuracy-only config + Platt-calibrated probe selector | Nov 21–28 | **K3** | TAPS run (K7), results |
| 4 | **J4** Probes for every trained condition | Nov 26–Dec 2 | **K8** (finished checkpoints) | **R7** (H1) |
| 5 | **J5** Steering experiments + slope CIs | Nov 30–Dec 4 | J4 | R7 |
| 6 | **J6** *(stretch)* Threshold-token activation patching | Dec 9–14 | J4 | Final report |
| — | **S3** Method section (with Kushagra) | Dec 9–16 | R7 | Final report |

Note: the RL+Target BCE term already exists in `src/tf/train/loop.py` (`target_bce` for `condition: rl_target`), so J2 is mainly verification and tests of that code.

### Rohit: judge, forced answers, prior, statistics, results

| Order | Task | Dates | Needs from | Gives to |
|---|---|---|---|---|
| 1 | **R1** Local LLM judge for alias mismatches | Nov 13–17 | n/a | A4, all grading |
| 2 | **R2** Forced answers (K = 32) and p̂ on dev; beta-binomial prior | Nov 14–18 | Final forced prompt (A2), GPU setup | **R3** (gate criterion 2), **K3** (real prior), all training |
| 3 | **R3** Pilot gate report (Gate G1): chooses the model | Nov 18 | **R2, J1, K4** | **Everyone** (the model for all training) |
| 4 | **R5** Two-level bootstrap + H1–H4 decision rules, frozen before results | Nov 20–25 | n/a | R7 |
| 5 | **R4** Regret decomposition, readout + SIMEX, utility on real outputs | Nov 18–27 | R2 | R6, R7, **K6** (dev regret for sweep selection) |
| 6 | **R6** Evaluate every checkpoint → `outputs/results.json` | Nov 28–Dec 2 | R4, **K8** | R7, A5 |
| 7 | **R7** Run H1–H3, results section draft | Dec 3–5 | R5, R6, **J4** | A6, final report |
| 8 | **R8** *(stretch)* Conf condition + H4 | Dec 9–14 | R7 | Final report |

Notes:
- R2 uses the forced-answer prompt, whose wording was amended on 2026-11-19 (see PREREGISTRATION.md Deviations).
- R4/R6 compute m_q (H3) with the abstain-option prompt.
- K6 selects sweep configs by dev regret, so R4's regret code must be usable by about Nov 24.

### Kushagra: GPU environment, generation, training, runs

| Order | Task | Dates | Needs from | Gives to |
|---|---|---|---|---|
| 1 | **K1** GPU environment, W&B, vLLM, LoRA hot-loading test | Nov 12–14 | n/a | Everyone (RUNBOOK setup) |
| 2 | **K2** Generation wrapper (vLLM + HF fallback) | Nov 13–16 | K1 | K3, K4, R2 |
| 3 | **K4** GPU time per training step, every candidate | Nov 16–18 | K2 | **R3** (model choice) |
| 4 | **K3** Training loop: Dr. GRPO, LoRA, fp16, checkpoint/resume, logging | Nov 15–21 | K2; ideally the **R3** model and **R2** prior | **J2, J3**, K5–K7 |
| 5 | **K5** RL+Bonus + δ calibration with gradient-cosine logging | Nov 19–23 | K3, **J2** | K6 |
| 6 | **K6** Sweeps for all conditions, select configs on dev regret | Nov 22–24 | K3, K5, J2, **R4** | K7 |
| 7 | **K7** Queue all core runs (Gate G2) | Nov 24–25 | K6; compute plan | K8 |
| 8 | **K8** Monitor runs, resubmit failures, compute log | Nov 25–Dec 2 | K7 | **J4, R6** (finished checkpoints) |
| — | **A2 review** Prompt templates | Nov 13–15 | A2 | A2 approval |
| — | **S3** Method section (with Jatin) | Dec 9–16 | R7 | Final report |

### Shared

| Task | Who | When |
|---|---|---|
| **S1** Code review: every PR reviewed by one other member | Everyone | Ongoing |
| **S2** Weekly sync (30 min, Sundays), notes in `docs/meetings/` | Everyone | Sundays |
| **S3** Final report sections: Method (Kushagra, Jatin), Results (Rohit), Intro / related work / formatting (Arihan) | Everyone | Dec 9–16 (after R7) |

---

## 4. Who unblocks whom

| Waiting task | Waits on | Why |
|---|---|---|
| **R3** model choice | K4, J1, R2 | The three inputs to Gate G1 (step time; probe AUROC; uncertain-question fraction and readout v) |
| **R2** forced answers | Final forced prompt (A2) | p̂ must come from the final prompt wording |
| **K3** final check | R3 model, R2 prior | The loop can be tested earlier on any candidate with a placeholder prior; the final check uses the chosen model |
| **J2, J3** | K3 | Both extend the training loop |
| **K5** δ calibration | K3, J2 | δ is calibrated against the RL+Target BCE gradient |
| **K6** sweeps | K3, K5, J2, R4 | Sweep selection uses dev regret from R4 |
| **K7** core runs | K6, compute plan | Selected configs; GPU budget for ~11 runs |
| **J4, R6** | K8 | Need finished checkpoints of every run |
| **R7** H1–H3 | R5, R6, J4 | Frozen rules, evaluated results, trained-model probes |
| **A6, S3** | R7 (and A5 for A6) | Slides and report need the hypothesis outcomes |
| **A4** grading audit | R1 | Audits the judge too |
| All GPU work (J1, R1, R2, …) | K1 setup | Same Colab Pro + vLLM setup (RUNBOOK section 1) |

---

## 5. Compute

All GPU work uses one shared Colab Pro account (about 100 compute units per month), so GPU jobs should not run at the same time. Runtimes should be disconnected after use, and each job's unit usage noted in `docs/compute_log.md`.

The training budget per candidate model is in [docs/RUNBOOK.md](docs/RUNBOOK.md) section 1 (K4 results):

| Model | Training steps (full plan) | Hours on an L4 | Compute units |
|---|---|---|---|
| Qwen2.5-1.5B | 3,380 | ~39 | ~67 |
| Qwen2.5-3B | 3,380 | ~88 | ~150 |
| Qwen3-4B | 3,380 | ~105 | ~180 |
