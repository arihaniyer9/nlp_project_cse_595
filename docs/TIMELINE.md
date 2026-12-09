# Timeline

Project dates: 2026-11-12 to 2026-12-16. Presentations: 2026-12-07 (Mon) and 2026-12-09 (Wed); the slot is not yet known, so everything is ready by 2026-12-07. Final report: 2026-12-16. Thanksgiving is 2026-11-26: all core training runs are queued by 2026-11-25.

## Status (updated 2026-12-09)

| Item | Planned | Status |
|---|---|---|
| M0 Setup & data | Nov 15 | Done (A1, A2, A3, K1) |
| G1 model choice | Nov 18 | **All inputs in (Nov 23).** J1 probe AUROCs 0.833 / 0.833 / 0.843 pass criterion 1 for all three; criterion 2 fails for all; criterion 3 passes only for Qwen2.5-3B. **Done (Nov 24): Qwen2.5-3B-Instruct chosen** as closest (`docs/pilot_report.md`); set in `configs/base.yaml`. |
| A4 grading audit | Nov 20 | Done Nov 22: agreement 0.975 [0.950, 0.988] on 200 hand-labelled answers (`docs/grading_audit.md`). |
| K3 / J2 training loop | Nov 21 | J2 done Nov 23: 20-step sanity runs on Qwen2.5-3B; plain RL collapses to always-abstain on 3B as on 1.5B, RL+Target does not (team decision needed before K6). J3 (TAPS run) done Nov 23. **Decided Nov 29:** a KL term in all RL conditions (Deviation; in a 30-step check on 3B it kept the answer rate at 0.33 where the same run without it fell to 0.08). |
| G2 core runs queued | Nov 25 | **Missed** (Nov 25 and Nov 27). Proposed new target **Dec 1**: K5 rerun with the KL term (~1 GPU h), then K6 sweeps (~11 GPU h), then `v-prereg` and the first core run. **Nov 30:** K5 and K6 done (δ 48.52229; selected lr 2e-5, λ 0.3; `docs/sweeps.md`). Still needed before the first core run: the `v-prereg` tag and compute (below). |
| Compute for M4 | Dec 2 | **At risk.** With the KL term a 3B step takes ~116–122 s on an L4. Still to run: K5 30 + K6 350 + core 3 × 2 seeds × 250 + 2-epoch RL 500 = 2,380 steps ≈ 77 GPU h ≈ 130 units (an L4 costs ~1.7 units/h; the account has ~100 per month), before evaluation. On one GPU, runs started Dec 1 finish ~Dec 4–5 at the earliest. Needs a team decision: more units or a second account, and/or dropping or shortening the 2-epoch RL check (16 h). **Nov 30:** K5 and K6 used ~12 GPU h; 2,000 steps remain (≈ 67 GPU h ≈ 115 units) and the shared account has 17 units left, enough for about one run. |

| G2 core runs and M4 | Nov 25 / Dec 2 | **Done late.** `v-prereg` tagged on `c87bc1a` (Nov 30); the 7 core runs trained Dec 3–5 on three Colab accounts (~68 GPU h); R6 evaluated all of them Dec 7 (`Rohit_Tasks/R6/results.json`); the shared account ran out of units. |
| J4 probes | Dec 2 | **Done Dec 7** on free Kaggle T4 GPUs, layers 28, 31, 34 only (Deviation 2026-12-07), for Base and the six RL / RL+Target / RL+Bonus runs (`analysis/probes/`). TAPS (J3) added to the results (`analysis/final_results.json`). |
| M5 hypotheses and presentation | Dec 6 | H1 not testable (precondition fails), H2 and H3 not supported, H4 not run. Exploratory: probe AUROC changes little vs Base while the readout's v and w roughly double; a probe-readout policy on Base's hidden states reaches regret 0.050; RL+Target abstains with "Unknown" (issue 30); per-seed check done Dec 9. Slides final (`presentation/25-slides.pdf`). Steering (J5), patching (J6) and Conf/H4 (R8) not run: no compute. |
| M6 final report | Dec 16 | In progress. |

Compute moved from the cluster to one shared Colab Pro account (L4, about 100 units per month); see RUNBOOK section 1.

## Milestones

| Milestone | Due | Contents | Tasks |
|---|---|---|---|
| M0 Setup & data | 2026-11-15 | Splits, prompts, grader, cluster environment | A1, A2, A3, K1 |
| M1 Pilot & model choice (**Gate G1**) | 2026-11-18 | Judge, generation wrapper, pilot measurements, gate report | K2, K4, J1, R1, R2, R3 |
| M2 Training loop ready | 2026-11-21 | Training loop, RL+Target loss, grading audit | A4, K3, J2 |
| M3 Sweeps done, core runs queued (**Gate G2**) | 2026-11-25 | δ calibration, sweeps, all core runs queued, statistics frozen (`v-prereg`) | K5, K6, K7, R5 |
| M4 Runs evaluated, probes done | 2026-12-02 | Runs finished, evaluation, `results.json`, probes, TAPS, figures | A5, K8, J3, J4, R4, R6 |
| M5 Hypothesis tests & presentation ready | 2026-12-06 | H1–H3 outcomes, steering, slides | A6, J5, R7 |
| M6 Stretch goals & final report | 2026-12-16 | Activation patching, Conf/H4, final report | A7, J6, R8, S3 |

## Week-by-week

| Week | Dates | Goal | Exit criterion |
|---|---|---|---|
| 1 | Nov 12–18 | Setup, data, grader, pilot | Gate G1: model chosen, vLLM status known |
| 2 | Nov 19–25 | Training loop, sweeps, launch | Gate G2: all core runs queued |
| 3 | Nov 26–Dec 2 | Runs finish; evaluation and probes | `results.json` and probe tables exist |
| 4 | Dec 3–9 | Hypothesis tests, steering, presentation (Dec 7 / Dec 9) | H1–H3 outcomes with CIs by Dec 5; slides final by Dec 6 |
| 5 | Dec 10–16 | Stretch goals, final report | Report submitted Dec 16 |

## Gates

**G1: model choice (2026-11-18).** Inputs: probe AUROC per layer per candidate (J1), p̂ distribution on dev (R2), Base readout v CI (R3), GPU seconds per step (K4), vLLM status (K1). Rule: the smallest of Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Qwen3-4B passing all three criteria in PREREGISTRATION.md §12. Output: `docs/pilot_report.md` and the model name set in a new `configs/base.yaml` revision (before any core run).

**G2: runs queued (2026-11-25).** Inputs: sweep table (`docs/sweeps.md`), calibrated δ, selected configs committed, `v-prereg` tag. Output: every core job submitted (RL, RL+Target, RL+Bonus × seeds; TAPS; 2-epoch RL) and `docs/compute_log.md` started.

## Current week (Nov 12–18)

| Day | Arihan | Kushagra | Jatin | Rohit |
|---|---|---|---|---|
| Thu Nov 12 | Repo setup | K1: cluster environment, W&B project | Read DESIGN.md; cluster access | Read DESIGN.md; cluster access |
| Fri Nov 13 | A1: splits; A2: prompt templates | K1: vLLM on V100; K2: generation wrapper | Cluster environment from K1 | R1: judge prompt and model |
| Sat Nov 14 | **A1 due**; A3: grader tests | **K1 due** (RUNBOOK updated, fallback decided); K2 | Probe caching script on Base (dry run) | R1; R2: forced answers on dev |
| Sun Nov 15 | **A2, A3 due (M0)**; weekly sync | K2; K3: training loop; weekly sync | J1: cache states for candidates; weekly sync | R1, R2; weekly sync |
| Mon Nov 16 | Review K2 PR | **K2 due**; K3; K4: step timing | J1: fit probes per layer | R1; R2: prior fit |
| Tue Nov 17 | A4: sample 200 items | K3; K4 | J1; J2: RL+Target loss | **R1 due**; R2; Base readout v CI |
| Wed Nov 18 | A4: hand labels | **K4 due**; K3 | **J1 due** | **R2, R3 due**: pilot report. **Gate G1** |

## Fallbacks

- If vLLM fails on V100, use HF generation with 4 rollouts per threshold.
- If no model passes the gate, take the closest and record it in `docs/pilot_report.md`.
- If compute runs over, drop to 2 seeds first, then drop the 2-epoch check.

Any fallback taken is recorded as a dated entry in the Deviations section of PREREGISTRATION.md.
