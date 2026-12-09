# Changelog

Dated log of every change to the repository: who, what, and where. Method changes are also recorded in the Deviations table of PREREGISTRATION.md; task status is in docs/TASKS.md.

## 2026-12-09 (Arihan, per-seed check and final docs)

- **Per-seed check** (`analysis/probes/per_seed.py` → `per_seed.json`): readout and regret per seed (from the per-seed aggregations in `analysis/behavioral_check/`) and probe AUROC minus Base per run (paired bootstrap). Holds in both seeds: v and w rise above Base in every run; probe AUROC gains over Base are +0.006 to +0.027 (RL within ±0.02 in both seeds); RL+Bonus has the lowest regret (0.068 / 0.063); RL leans toward abstaining. Does not hold per seed: v/w near 1 (seed 0: 0.94–1.18, seed 1: 0.77–0.80) and RL+Bonus having no bias (b = −0.40 / +0.40). Table in `analysis/probes/README.md`.
- **Final slides:** `presentation/25-slides.pdf`, the team's edited version of the generated deck (title with full names, simplified research-question, methods and results slides, "Unknown" caveat, Base probe-policy line, remaining and future work). `presentation/25-slides.pptx` stays as the earlier generated draft.
- **Docs brought up to date:** TIMELINE status (G2/M4 done late, J4 done, M5 outcomes, M6 in progress); README results summary, layout and documentation list; DESIGN (probes as run: layers 28, 31, 34; steering not run); RUNBOOK (J4 on Kaggle and the local analysis scripts); issues 25 (RL+Bonus b flips sign across seeds) and 30 (the fix: sum the three abstain tokens or make the reward strict); TASKS (A6 done; status lines for A5, R7, J5, J6, R8).

## 2026-12-07 (Arihan, Base probe, TAPS row, probe-readout policies)

- **Base probe on layers 28, 31, 34** (Kaggle, same code, no adapter; R2 `base_train_k.npy`): dev AUROC 0.8266 / 0.8330 / 0.8170, reproducing J1; eval AUROC 0.819. **Paired AUROC difference to Base** (`analysis/probes/compare_to_base.py`, two-level bootstrap): RL +0.007 [0.003, 0.011] (within ±0.02), RL+Target +0.022 [0.013, 0.032], RL+Bonus +0.018 [0.006, 0.032] (both inconclusive against ±0.02). The aggregation's preregistered secondary AUROC(RL+Target) − AUROC(Base) agrees.
- **TAPS row** from Jatin's J3 files: the stored `answer_probs.npy` reproduces exactly from the probe scores and the dev Platt fit. Final aggregation with every condition in `analysis/final_results.json`: TAPS regret 0.051 [0.049, 0.054] (1 seed, descriptive reference), the lowest of all conditions; its readout (v/w 3.0) and inconsistency (0) reflect a deterministic step policy and are not comparable with the trained models'.
- **Slides updated** (`presentation/25-slides.pptx`): the plan slide is now a status table (probes, TAPS and the "Unknown" check done; per-seed checks and reviewer questions to do; Conf, steering and more seeds not done), and slide 6's knowing line gives the probe result (AUROC +0.007 to +0.022 over Base; a probe on Base's own hidden states reaches regret 0.050). Slide 6 speaker notes: v/w for Base corrected to 0.72 (as in the table), and the probe-policy result described as an upper bound compared with the trained models' own behaviour.
- **Exploratory: probe-readout policy on each model's own hidden states** (`analysis/probe_policy/`): the TAPS selector applied to Base and to each RL model. Base 0.050 [0.047, 0.052] against 0.141 for Base's own behavior; RL 0.048, RL+Target 0.039, RL+Bonus 0.045. Base's hidden states already support better threshold following than any trained model's behavior (best RL+Bonus, 0.065); training mostly closes the gap between what is decodable and what the model does. Upper bound: the probe is calibrated with dev labels.

## 2026-12-07 (Arihan, J4 probes)

- **J4 probes for the six core runs** (RL, RL+Target, RL+Bonus × 2 seeds), layers 28, 31 and 34 only (Deviation 2026-12-07). Train-split forced answers and hidden states computed on free Kaggle T4 GPUs (`v-prereg` code, about 40 min per run); probes fitted locally with `analysis/probes/fit_probes_sliced.py` (same objective and CV as `scripts/fit_probes.py`, layer numbers kept). Best layer 31 for RL and RL+Bonus, 28 for RL+Target; eval AUROC 0.826–0.846 per run. Per-run results in `analysis/probes/results/`, summary in `analysis/probes/README.md`.
- **Aggregation with probe scores** (`analysis/probes/results_with_probes.json`): condition eval AUROC RL 0.826 [0.815, 0.837], RL+Target 0.842 [0.831, 0.852], RL+Bonus 0.838 [0.823, 0.852]. H1 stays "not testable" (precondition: RL+Target does not beat RL on regret); its probe input AUROC(RL+Target) − AUROC(RL) = +0.015 [0.008, 0.023]. Every trained model's dev AUROC is within about +0.02 of Base's (J1, 0.833).
- **Base probe pending:** Base's train counts (`base_train_k.npy`, R2) obtained; Base hidden states on layers 28, 31, 34 are being cached on Kaggle for a paired AUROC comparison with Base on the eval questions.
- Deviation row (probes on 3 layers; steering, Conf/H4 and patching not run); TASKS J4 status; README folder list.

## 2026-12-07 (Arihan, slides revised)

- **`presentation/25-slides.pptx` revised after team feedback** (9 slides): title is the proposal's title; related work is a neutral summary of the proposal's references in three groups (why models guess, training models to abstain, inside the model) with an "Our contributions" box; the methods slide defines regret and the decision readout with their formulas (rendered as images in TeX style); the regret chart and the token-vs-sampled answer-rate chart are matplotlib figures (no percentage callouts); the second results slide is framed by the research question instead of H1–H3; the plan slide is a status table of the remaining work (probes, TAPS row, "Unknown" write-up) plus what is not being done; new references slide with the proposal's 15 references. The earlier related-work slide cited Kadavath et al. (2022), which is not in the proposal; removed.

## 2026-12-07 (Arihan, local reproduction and behavior check)

- **R6 reproduced locally.** With copies of every run's `eval/` and `eval_dev/` (Rohit's Drive) and Base's R2 folders, `scripts/aggregate_results.py` with R6's run list and settings gives a `results.json` identical to `Rohit_Tasks/R6/results.json` (959 of 959 values).
- **New finding (issue 30): RL+Target abstains with "Unknown".** The preregistered metrics use the exact `UNKNOWN` token; the reward also accepts "Unknown". RL+Target's sampled responses use the variant 22% (s0) and 41% (s1) of the time (other runs 2–6%), so its token-based answer rate overstates how often it answers (t = 0.05: 0.67 / 0.64 token, 0.45 / 0.17 sampled).
- **Exploratory behavior check** (`analysis/behavioral_check/`, not preregistered): regret recomputed with `answer_probs` replaced by the fraction of the 4 sampled utility responses that answer. RL+Target 0.124 [0.104, 0.145] (token-based 0.102), worse than RL (+0.025 [0.003, 0.047]); RL 0.099, RL+Bonus 0.063, RL 2-epoch 0.085, Base 0.136. Per seed, token-based: RL+Target 0.1025 / 0.1022, so the seed-1 collapse is invisible to the token metric; behavior: 0.106 / 0.143.
- **Slides corrected:** slide 6 said the RL+Target seed-1 collapse pulls down the pooled RL+Target result; per seed, token-based regret is the same for both seeds. Slide 6 now states the "Unknown" loophole and the behavior-based regret; the plan slide lists the behavior check and that TAPS only needs its row added (J3 already evaluated it). `presentation/25-slides.pptx` rebuilt.
- Docs: issue 30 in `Kushagra_Tasks/Issues_in_Repo.md`, README folder list (`analysis/`, `presentation/`).

## 2026-12-07 (Arihan, K7/K8 close-out and J4 setup)

- **K7 and K8 done.** Rohit's share of the core runs added from his Drive (`Rohit Tasks/R6/K7_Core_Runs`): training files (config, metrics, samples) of rl-s0, rl_target-s0 and rl_bonus-s1 in `Kushagra_Tasks/K7/results/Qwen2.5-3B-Instruct/runs/`, and his report, summary, environment, settings, runtime hours, compute log rows and training logs next to Jatin's and Kushagra's in `Kushagra_Tasks/K7/results/Qwen2.5-3B-Instruct/`. Each config reproduces its run ID and has the selected values (lr 2e-5; λ 0.3; δ 48.52229; KL 0.00125). All 7 core runs now have training files in the repo.
- **Compute log:** Rohit's own rows for the same three runs (8.2, 8.8 and 8.4 GPU h). Total for the 7 core runs: about 68 GPU h.
- **Finding:** RL+Target seed 0 also had 3 steps in a row under 5% answers (at step 210) before recovering to 0.28; seed 1 fell from step 45 and stayed low. Both RL+Target seeds were unstable during training; no RL or RL+Bonus run was.
- **J4 (probes) on Kaggle:** no Colab units left, so the probe job runs on free Kaggle GPUs. It computes the train-split forced answers and caches hidden states for the six RL / RL+Target / RL+Bonus runs, keeping layers 28, 31 and 34 only (around Base's best layer 31; the layers J3 used for TAPS). The probe fit runs afterwards on CPU, once each run's `eval/` and `eval_dev/` counts are copied from Rohit's Drive. Fitting 3 layers instead of all is a deviation, to be recorded with the probe results.
- **TASKS:** K7, K8 ticked; R5 and R6 ticked in `scripts/github/tasks_data.py` (they had been ticked only by hand in `docs/TASKS.md`, which `render_tasks.py` would overwrite); status lines for A6 and J4.
- Verified locally that Rohit's R2 Base `eval/` and `eval_dev/` reproduce R6's Base numbers (regret 0.1408, recalibrated Base 0.1400).

## 2026-12-07 (Arihan)

- **Presentation slides (A6):** `presentation/25-slides.pptx`, on the course template, 8 slides for the 5-minute talk (title, introduction, relation to previous work, methods, two results slides, plan, thanks), with speaker notes naming a suggested speaker and timing per slide. Numbers come from `Rohit_Tasks/R6/results.json` (eval, judged grading): regret Base 0.141, Base-recal 0.140, RL 0.100, RL+Target 0.102, RL+Bonus 0.065, RL 2-epoch 0.087; H1 not testable (its precondition fails: RL+Target − RL regret +0.002 [−0.006, 0.009]), H2 not supported (RL+Bonus shifts b, RL+Target not closer to v/w = 1), H3 not supported. The answer-rate chart shows RL+Target seed 1 against seed 0 (per-seed utility answer rates in `results.json`); that seed's training answer rate fell from 0.28 to 0.11 from step 45 (`Kushagra_Tasks/K7/results/Qwen2.5-3B-Instruct/k7_jatin_report.md`).

## 2026-12-07 (Rohit, R6)

- **R6 done: every core run evaluated** (Colab L4, judge Qwen2.5-7B-Instruct): RL, RL+Target and RL+Bonus seeds 0 and 1, plus RL 2-epoch seed 0, each at its final checkpoint (step 250), on eval (2,000 questions) and dev (1,000 questions, `--skip-utility`).
  - `Rohit_Tasks/R6/results.json` (eval, the file A5 and R7 read), `results_dev.json` (dev), `results_runs.json` (run IDs, Drive run folders, prior, judge), the evaluation and aggregation logs, and the notebook that ran (`R6_Evaluate.ipynb`, with outputs).
  - Eval regret: Base 0.141, Base-recal 0.140, RL 0.100, RL+Target 0.102, RL+Bonus 0.065, RL 2-epoch 0.087. Dev agrees.
  - H2 not supported, H3 not supported. H1 not testable until J4's `probes/eval_scores.npy` are in the run folders (then rerun Part 5); H4 not testable (no Conf runs).
  - The per-run `eval/` and `eval_dev/` folders (forced counts that J4 needs) stay on Drive in the run folders listed in `results_runs.json`.
- TASKS: R5 (tag `v-prereg` exists) and R6 ticked.

## 2026-12-03 (Kushagra, K7 run)

- **K7 RL+Bonus seed 0 finished** (my share of the core runs, group Colab account, L4): 250/250 steps, no collapse, 8.3 GPU hours, run ID `rl_bonus-s0-3a9edc9cf702`, code main `c87bc1a` (`v-prereg`). The run resumed once from the step 80 checkpoint after a disconnect.
  - Results in `Kushagra_Tasks/K7/results/`: README, report, summary, curves, settings, environment, compute log row, and the run's config, metrics, samples and training log. The checkpoint (360 MB) stays on Drive in `share/K7_rl_bonus-s0.zip` for R6.
  - Training batches: the answer rate separates by threshold (t = 0.2: 0.37 → 0.55; t = 0.8: 0.29 → 0.23), mean reward 18 → 26, KL to the base model up to about 2.2.
  - My Drive folder was `My Drive/Kushagra Tasks/K7_Core_Runs/`, so the share zip has to be unzipped into that path (`K7/results/README.md`).
- `docs/compute_log.md`: first row (this run).
- `Kushagra_Tasks/K7/README.md`: status section and notes from the first GPU run. The notebooks, the code zip, `base_prior.json` and the configs are unchanged, so Rohit's and Jatin's runs keep their run IDs.
- `Kushagra_Tasks/Issues_in_Repo.md`: issue 26 updated; new 28 (`metrics.jsonl` keeps redone steps after a resume) and 29 (run ID depends on the Drive folder path).
- `Kushagra_Tasks/README.md`, TASKS (K7 status).

## 2026-11-30 (Kushagra, K7)

- **K7 notebooks for the core runs:** `Kushagra_Tasks/K7/K7_Core_Runs_{Kushagra,Rohit,Jatin}.ipynb`, one per person, and `Kushagra_Tasks/K7/README.md` with the division of tasks and warnings. Kushagra (group account): RL+Bonus s0 (~8.4 h, stops at 9.75 runtime hours); Rohit: RL s0, RL+Target s0, RL+Bonus s1 (~25.5 h); Jatin: RL s1, RL+Target s1, 2-epoch RL s0 (~34.5 h). About 116 Colab units in total.
  - Every account uses the Drive folder `K7_Core_Runs`, micro-batch 4 and the same prior path, so a run gets the same ID everywhere and R6 can evaluate all runs with one command (`eval_command.txt` in each run's share zip).
  - The training code keeps every checkpoint (~360 MB each, ~9 GB per 250-step run), so the notebooks delete all but the newest two while training and keep the final one.
  - At the end the notebooks flush Drive before disconnecting the runtime (in K6, files were lost when Drive was full and the runtime was deleted).
  - `Kushagra_Tasks/K7/base_prior.json`: copy of R2's prior for Qwen2.5-3B (α 0.1696, β 0.2816) for the notebooks.
  - `Kushagra_Tasks/K7/nlp_project_cse_595.zip`: the code snapshot the notebooks install (`git archive` of main `c87bc1a`, 1.7 MB), so all three files for the Drive folder come from one place.
  - Tested on CPU with a stand-in trainer (queue, resume, pruning, the hour limit, share zips, report).
- Docs: `Kushagra_Tasks/README.md` (K7 division of tasks and warnings: 24-hour Colab sessions, Drive space), RUNBOOK, TASKS (K7 status), README.
- **K7 notebook fixes after a review** (not yet run on a GPU): Part 0 stops when the Drive folder or a file is missing; a warning when Drive has under 3 GB free and a check that the final checkpoint exists; training does not start while the GPU is in use (an interrupted cell leaves the trainer running); the share zip is copied to Drive under a temporary name; the instructions start cell 3.1 with "Run cell and below" so the report, Drive flush and disconnect follow unattended.

## 2026-11-30 (Kushagra)

- **K5 done: δ calibration rerun with the KL term.** `configs/sweeps/calibrate_delta.yaml` on Colab Pro (L4), Qwen2.5-3B, 30 steps, code `c144af6`. No collapse (answer rate 0.26 → 0.28), so δ comes from all 30 steps: **δ = 48.52229** for λ = 0.3 (16.17 for λ 0.1, 161.74 for λ 1.0). Gradient cosine +0.49 / +0.32 / +0.39 at steps 1 / 11 / 21. Results in `Kushagra_Tasks/K5/results/Qwen2.5-3B-Instruct_kl/`; the first (collapsed) run stays in `Qwen2.5-3B-Instruct/`. The K5 notebook writes to a separate `_kl` folder, checks that the config has the KL term, and counts a collapse at 5% answers (was 2%).
- **K6 done: sweeps.** New notebook `Kushagra_Tasks/K6/K6_Sweeps.ipynb` (two stages, resume from Drive, dev evaluation and paired bootstrap per run). 7 configs × 50 steps on an L4, 121.5 s per step. Selected lr 2e-5 (dev regret 0.0979), λ 0.3 (0.1089); RL+Bonus with δ 48.52229 has dev regret 0.0989. No run collapsed. Table and notes in `docs/sweeps.md`; results (config, metrics and dev-eval metadata per run, report, curves) in `Kushagra_Tasks/K6/results/Qwen2.5-3B-Instruct/`.
- **Selected configs** (new files, per CONTRIBUTING): `configs/rl_selected.yaml`, `configs/rl_target_selected.yaml`, `configs/rl_bonus_selected.yaml` (δ 48.52229). The winners equal the defaults in `rl.yaml` and `rl_target.yaml`, so `rl_2epoch.yaml` already uses the selected lr. Tests: the selected configs have the KL term and the selected values (`tests/test_config_prompts.py`).
- **Deviation 2026-11-30:** K6 dev regret graded by alias match only (no judge) for all 7 configs; core-run evaluation keeps the full grading.
- **Issues:** 19 (RL collapse) and 24 (δ size) handled; new 25 (RL+Bonus varies between runs of the same config: dev regret 0.0859 vs 0.0989), 26 (non-finite gradient steps skipped), 27 (checkpoint files lost when Drive was full).
- **K7:** configs ready; waiting on the `v-prereg` tag and compute (2,000 steps ≈ 115 Colab units; 17 left). RUNBOOK core-run commands now use the selected configs and 2 seeds.
- Docs: TASKS (K3, K5, K6 done; K7 status), RUNBOOK, TIMELINE, README, `Kushagra_Tasks/README.md`, issues list.

## 2026-11-29 (Arihan)

- **KL term in every RL condition (Deviation, issue 19).** `configs/rl.yaml` now has `kl_coef: 0.00125` and `kl_exclude_decision_token: false`, inherited by RL, RL+Target, RL+Bonus, the 2-epoch run, the K5 calibration and all K6 sweep configs. `configs/taps_accuracy.yaml` and `configs/conf.yaml` set both back to the preregistered values (no KL): neither has an abstain decision, and the J3 TAPS run used none. Team decision after the 30-step KL check (2026-11-27 entry). Deviation row in PREREGISTRATION.md.
- New tests (`tests/test_config_prompts.py`): every RL-based config has the KL term with the decision token included; TAPS, Conf and base have none.
- **δ (issue 24):** keep the preregistered matching rule; K5 is rerun with the KL term before δ is recorded.
- **Timeline:** Gate G2 missed; proposed new target Dec 1. Compute for M4 flagged: about 77 GPU h (~130 Colab units) of training still to run with the KL term, more than one month of units.
- **TASKS:** K3, K5 and K6 status lines. R3, R4 (done) and R5 statuses moved into `scripts/github/tasks_data.py`; they had been edited only in `docs/TASKS.md`, so re-rendering would have dropped them.
- Docs: DESIGN (KL anchor), RUNBOOK (step time with KL), TIMELINE, TASKS, issues 19 and 24.

## 2026-11-27 (Arihan)

- **KL check for the plain-RL collapse (issue 19).** New `configs/checks/rl_kl_check.yaml`: plain RL as in K3 run 3 (Qwen2.5-3B, lr 1e-5, 30 steps) plus a KL term, to see whether a KL anchor stops the abstention collapse. Rohit runs it on Colab with the K3 notebook (`CONFIG = "configs/checks/rl_kl_check.yaml"`). Exploratory only: not a K6 sweep config and not a core condition; if the team adopts it, it needs a Deviation.
  - `kl_coef = 0.00125`, not 0.04. Our policy-gradient loss is divided by max_new_tokens × sequences, but `k3_kl` only by sequences, so 0.04 here would be 32 times stronger than a KL weight of 0.04 in TRL's Dr. GRPO loss (Terven et al., arXiv 2610.13821). 0.04 / 32 = 0.00125.
  - `kl_exclude_decision_token = false`. The default excludes the answer/abstain token, and the collapse is a shift on exactly that token.
  - Checked: the config loads and differs from `configs/sweeps/rl_lr1e-5.yaml` only in the KL settings (and run name; the notebook sets 30 steps for both). A 2-step CPU dry run with the KL term on logs `train/kl` 0 at step 1 and 0.41 at step 2.
- **Review of R3-R5 and K3/K5.** Notes for the team decision on issues 19 and 24: the K5 calibration collapse uses δ₀ = 0.1 (close to plain RL), so it does not show that RL+Bonus at the calibrated δ fails; δ ≈ 56 from steps 1-5 is the suggested value, to be logged as a Deviation if chosen. `k5_report.md` still recommends 127.
- **KL check result (issue 19).** Ran `configs/checks/rl_kl_check.yaml` on Colab Pro (L4) with the K3 notebook: Qwen2.5-3B, lr 1e-5, 30 steps, micro-batch 4 (K4), R2 prior, code `a199e49`. Results in `Kushagra_Tasks/K3/results/run4_Qwen2.5-3B_rl_kl_check/` (the report's "Code: None" is because cell 1.1 was re-run after the restart; the commit is in `config.json`). Same seed and data as K3 run 3, so steps 1-5 are identical and the runs differ only through the KL term.

  | Mean answer rate (over t) | Steps 1-5 | 6-10 | 11-20 | 21-30 | Lowest step |
  |---|---|---|---|---|---|
  | K3 run 3 (no KL) | 0.311 | 0.172 | 0.079 | 0.138 | 0.013 |
  | KL check | 0.310 | 0.274 | 0.328 | 0.272 | 0.146 |

  - The KL term stops the slide in 30 steps: zero-advantage groups 0.71-0.75 against 0.83-0.89, reward over steps 11-20 +0.018 against 0.000.
  - The answer rate still falls with t, more steeply than at step 1 (last 5 steps: 0.317 / 0.285 / 0.217 / 0.180 at t = 0.2 / 0.4 / 0.6 / 0.8; step 1: 0.375 / 0.371 / 0.340 / 0.281). Accuracy when answering rose from about 0.40 to 0.56-0.65, so the model is not just held at Base.
  - Caveats: one seed and 30 steps; the answer rate dips at steps 28 and 30 (0.146, 0.172) and the KL grows late (up to 0.68 at step 27), so a later collapse is not ruled out. Che et al. (2026) report that a KL anchor weakens as the decision saturates. Step time 115.7 s against 91.4 s (+27%, the reference pass).
  - Not adopted yet: using it is a Deviation (β > 0, and the KL includes the decision token, which PREREGISTRATION §8 excludes) and needs the team's decision.
- Docs: RUNBOOK section 3, README (configs folder), issue 19 status, KL check results.

## 2026-11-27 (Rohit)

- **R4: evaluation pipeline completed.**
  - Utility answers are saved (`utility_responses.json`) and regraded by `scripts/judge.py` with the same code rules and judge as forced answers (`tf.eval.utility.regrade_utility`). Before, they were graded by alias only. `utility_alias.json` keeps the alias grades.
  - `results.json` now has per condition: `utility` (per t, mean over seeds), `readout_heldout_nll` (5-fold question-level cross-fitting) and `readout_secondary` (z = logit of the Platt-calibrated probe score, with bootstrap CIs; needed for J5 steering). All three are required by PREREGISTRATION §13 and §15, and the definitions are recorded in §20.
  - `scripts/aggregate_results.py --split dev` reads `eval_dev/`, which gives dev regret for K6 config selection. The script now prints regret per condition.
  - Checked on real Base Qwen2.5-3B dev data: the readout matches the pilot report (b 0.255, v 0.127, w 0.173). Also checked with a CPU dry run of evaluate → judge → aggregate.
  - New notebook `Rohit_Tasks/R4/R4_Base_Eval.ipynb`: Base 3B on the eval split, then the judge, then `results.json` on eval and dev.
  - Base Qwen2.5-3B eval run (Colab), results in `Rohit_Tasks/R4/results_base_eval.json` and `results_base_dev.json`. Eval: regret 0.141 [0.135, 0.147] (miscalibration 0.123, inconsistency 0.017); SIMEX v 0.132 [0.124, 0.140], w 0.182, v/w 0.72; held-out NLL 0.638 (in-sample 0.637); answer rate 0.51 → 0.35 from t = 0.05 to 0.95; Base-recal regret 0.140. Judge on eval forced answers: accuracy 0.362 → 0.389. Dev: regret 0.143, v/w 0.74 (dev Base-recal 0.136 is in-sample, since it is fitted on dev). The secondary readout is absent until J4 writes Base probe scores.
- Tests: utility regrade, secondary readout / held-out NLL / utility in `results.json`, `RunEval.load` for eval and dev.

## 2026-11-26 (Kushagra)

- **K3 run 3:** 30-step plain RL on Qwen2.5-3B at lr 1e-5 (`configs/sweeps/rl_lr1e-5.yaml`): no full collapse, but the answer rate slides from 0.34 to ~0.08 and only partly recovers; results in `Kushagra_Tasks/K3/results/run3_Qwen2.5-3B_rl_lr1e-5/`.
- **K5 calibration run:** `configs/sweeps/calibrate_delta.yaml` on Qwen2.5-3B (30 steps, plan settings). RL+Bonus collapses (0 answers from step 16), and the calibrated δ is ~56 from the steps before the collapse (241 over all steps), far larger than the task reward; results in `Kushagra_Tasks/K5/results/Qwen2.5-3B-Instruct/`. δ config not added, pending the team's decision.
- K5 notebook `Kushagra_Tasks/K5/K5_Delta_Calibration.ipynb`; K3 notebook settings for the 3B run (model, config, steps, R2 prior, no resume test) and a fix in its report cell; K3/K4 notebooks clone `main`.
- Docs: issue list (issue 19 updated, new issue 24), `Kushagra_Tasks/README.md` (current status, decisions needed), TASKS status lines for K3 and K5.

## 2026-11-24 (Rohit)

- **R3 done, Gate G1 closed.** No candidate passes all three criteria. Chose Qwen2.5-3B-Instruct as the closest model: it fails the fewest criteria and is the only one passing criterion 3. The decision and its reasons are in `docs/pilot_report.md`, along with the consequences: 2 seeds per core condition (PREREGISTRATION §11), 93.6 s per step, and the 3B prior (α 0.170, β 0.282, alias-graded) to copy to `outputs/prior/base_prior.json`.
- `configs/base.yaml`: `model.name` is now `Qwen/Qwen2.5-3B-Instruct`.
- Docs: TASKS (R3 done), TIMELINE (G1 status).
- **R5 review.** The bootstrap (`tf.stats.bootstrap`) and the H1–H4 rules (`tf.stats.hypotheses`) were checked line by line against PREREGISTRATION §18–§19 and match. Changes in `tf.eval.aggregate`:
  - All four hypotheses are always reported. When inputs are missing, the outcome is "not testable" and names the missing runs or files (they were dropped before).
  - Difference estimates come from the full data, like each condition's estimate (they were replicate means before).
  - One function, `_differences`, serves both the full-data estimates and the bootstrap replicates.
  - AUROC is computed only when every seed has probe scores. With partial probe scores, the AUROC replicates no longer lined up with the others, which skewed the AUROC CIs.
  - New secondary difference `auroc_target_minus_base` (reported only).
- PREREGISTRATION §20 notes: H1 ΔAUROC = RL+Target − RL (agreed with Jatin), with RL+Target − Base as secondary; the 2-seed bootstrap limitation; and the reporting rules above.
- Tests: four new tests in `tests/test_aggregate.py` and `tests/test_hypotheses.py`.

## 2026-11-24 (Arihan)

- **Issue 23 fixed.** `scripts/fit_probes.py --layers` now reports `best_layer` as the original layer number and runs the transfer check on that layer (it used the position within the subset, so J3's TAPS transfer AUROCs, 0.501 at every t, were computed on layer 0). The summary also lists `layers_fitted`. Regression test `tests/test_fit_probes_script.py`. Dev/eval AUROCs and the TAPS selector output were not affected.
- Docs: TIMELINE status (G1 inputs complete, J2 and J3 done), RUNBOOK section 6 note, issue list (issue 23).

## 2026-11-23 (Jatin)

- **J1 done:** pilot probe AUROCs for the three candidates (dev 0.833 / 0.833 / 0.843), GPU L-BFGS solver validated against sklearn; `fit_probes.py --dev-only` and `--layers`; pilot report updated with criterion 1 (Qwen2.5-3B is the closest model).
- **J2 done:** 20-step RL and RL+Target sanity runs on Qwen2.5-3B; plain RL collapses to always-abstain, RL+Target does not.
- **J3 done:** one TAPS run (seed 0, 250 steps), evaluated on train/dev/eval, judge regrade, probes on layers 28/31/34, selector evaluated; `taps_select.py` creates the eval folder.
- Task allocation: K8 and R8 moved to Arihan; A5, A6, A7 shared by the team; `docs/task_flow.md` added.

## 2026-11-22 (Arihan)

- **A4 done.** Hand-labelled all 200 audit answers (`docs/grading_audit/a4_labels.csv`) and generated `docs/grading_audit.md`: final grade agrees on 195/200 (0.975, 90% CI [0.950, 0.988], kappa 0.948); grading overstates accuracy by 1.5 points (0.415 vs 0.400). Errors: 2 multi-answer responses accepted by alias "contains" matching, 2 related-but-wrong answers accepted by the judge, 1 borderline rejection. Findings in `docs/grading_audit/README.md`; follow-up logged as open issue 22.
- `tf.grading.audit.parse_label` accepts "correct"/"incorrect"; the report also prints alias-only and final-grade accuracy next to the hand-label accuracy.
- Docs: TASKS (A4 done), TIMELINE status, RUNBOOK section 7, issue list (issue 22).

## 2026-11-21 (Arihan)

- **Gate G1 inputs (R3 support).** Added `tf.pilot.readout_ci` (Base readout with SIMEX and a question-level bootstrap CI). `tf.pilot.gate` now treats a missing input as *pending* and reports the provisional choice. `scripts/pilot.py` computes criteria 2 and 3 from R2 outputs and reads GPU s/step from the K4 summary. Draft `docs/pilot_report.md`: criterion 2 fails for all candidates; criterion 3 passes only for Qwen2.5-3B (v 90% CI [0.118, 0.139]; Qwen2.5-1.5B [-0.099, -0.088]; Qwen3-4B [-0.088, -0.069]); criterion 1 pending J1; provisional choice Qwen2.5-3B.
- **A4 grading audit.** Added `tf.grading.audit` and `scripts/grading_audit.py`. Drew 200 forced answers on dev at random (seed 595; 67/67/66 across candidates) from R2 outputs into `docs/grading_audit/` (blind labelling sheet, separate system grades, metadata, labelling guide). Rebuilt grades reproduce R2's `forced_k_alias.npy` and `forced_k.npy` exactly; no overlap with the 100 judge-selection labels. Hand labels pending.
- **Issue #17 fixed.** TriviaQA stores the gold answer "Beyonc" (letter deleted) for three split questions; `ALIAS_REPAIRS` adds "Beyoncé". Deviation recorded.
- **Issue #10 fixed.** `test_fixture_matches_generator` compares with a float tolerance.
- **Docs.** TASKS (A2, R1, R2 done; status lines for A4, R3, K3), DESIGN (sections 10 and 11, alias repair), RUNBOOK section 7, README, TIMELINE status, CONTRIBUTING documentation rule, issue list (#9, #10, #17 moved to Fixed), this changelog.
- **Merges.** `Kushagra_Task` and `rohit/llm-judge` merged into main (one squashed commit, author Rohit; Kushagra's K1-K4 work is included in it). Two notebook lines pointing output elsewhere changed to "the team chat".

## 2026-11-19 (Rohit)

- R1: local LLM judge (Qwen2.5-7B-Instruct, prompt v4) with code rules for cut-off answers, prompt echoes and refusals; judge chosen on 100 hand-labelled answers (`src/tf/data/judge_real_labels.json`). Deviations recorded.
- R2: Base forced answers (K = 32) on dev and beta-binomial priors for all three candidates (`Rohit_Tasks/R2/summary.json`).
- Fixed duplicate questions in `load_questions` and summed spelled-out years. Deviation recorded.

## 2026-11-19 (Kushagra)

- K1, K2, K4 done on Colab Pro (L4): vLLM with LoRA hot-loading verified on all candidates; step times 41.9 s (1.5B), 93.6 s (3B), 111.5 s (4B).
- K3: training-loop fixes (configurable micro-batch, memory-efficient log-probs, atomic checkpoints, adapter pruning, per-prompt seeds, new metrics); two 20-step runs with kill-and-resume. Plain RL collapses to always-UNKNOWN on Qwen2.5-1.5B; RL+Target does not.
- A2 review: forced prompt asks for a best guess; new `abstain_option` prompt for m_q; case-insensitive abstention grading. Deviations recorded.
- Added `Kushagra_Tasks/` (notebooks, results, issue list) and `Work_Distribution_and_Dependency.md`.

## 2026-11-12 (Arihan)

- Repository set up: documentation, preregistration, `tf` package with core math and tests, training/evaluation skeleton with CPU dry run, CI, Slurm templates, GitHub task plan.
- A1: TriviaQA split IDs (8,000 / 1,000 / 2,000, seed 595), reproducible and disjoint.
- A2: prompt templates; `UNKNOWN` verified as a single token in all candidate tokenizers.
- A3: grader fixes (gold answer "A", short and function-word aliases match only exactly) with tests on real aliases.
