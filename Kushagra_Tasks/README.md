# Kushagra: tasks K1–K7

## Status

| Task | Status | Result |
|---|---|---|
| **K1** Environment, W&B, vLLM, LoRA hot-loading | Done | Colab Pro L4 works for all three candidates; vLLM runs next to the training model; hot-loaded adapters match the training model 8/8; generation 21–30× faster than HF. Decision: keep vLLM. W&B not available (public signup disabled). |
| **K2** Generation wrapper | Done | Verified by the K1 test (1,280 completions per step, no empty ones, all candidates); dry run passes on CPU. Seeds fixed to be per prompt after K3. |
| **K4** Step time per candidate | Done | L4: 41.9 s (1.5B), 93.6 s (3B), 111.5 s (4B) per step; `step_time.json` per candidate for the gate report |
| **K3** Training loop | Done | Checkpointing, resume after a hard kill, logging and memory verified. Plain RL collapsed to always-UNKNOWN without a KL term (issue 19); with the KL term (Deviation 2026-11-29) none of the 7 K6 sweep runs collapsed. |
| **A2 review** Prompts | Done | Three issues fixed (see `prompts/README.md`), recorded as Deviations |
| **K5** RL+Bonus δ calibration | Done | Rerun with the KL term: no collapse, **δ = 48.52229** from all 30 steps (λ = 0.3); gradient cosine +0.49 / +0.32 / +0.39 |
| **K6** Sweeps | Done | Selected lr **2e-5**, λ **0.3**, RL+Bonus δ **48.52229**; table in `docs/sweeps.md`, configs `configs/*_selected.yaml` |
| **K7** Queue core runs | My run done | 7 runs split between Kushagra, Rohit and Jatin (`K7/`). My share, RL+Bonus s0, finished on 2026-12-03: 250/250 steps, no collapse (`K7/results/`) |

## Current status (2026-12-03): K5 and K6 done, my K7 run done

**K7: my run, RL+Bonus seed 0 (`K7/results/`)**
- 250/250 steps on the group account (L4), run ID `rl_bonus-s0-3a9edc9cf702`, code main `c87bc1a` (`v-prereg`). 8.3 GPU hours, 8.65 runtime hours over two sessions (the run resumed once from the step 80 checkpoint).
- No collapse. In the training batches the answer rate separates by threshold: t = 0.2 goes 0.37 → 0.55, t = 0.8 goes 0.29 → 0.23 (means of the first and last 25 steps). Mean reward 18 → 26. The KL to the base model rises to about 2.2.
- The evaluation is R6: the checkpoint is in `share/K7_rl_bonus-s0.zip` on the group account's Drive, with the evaluation command. My Drive folder was `My Drive/Kushagra Tasks/K7_Core_Runs/`, so the zip has to be unzipped into that path (`K7/results/README.md`).
- My row is in `docs/compute_log.md` (K8).

## Status on 2026-11-30: K5 and K6 done, K7 notebooks ready

**K5 (rerun with the KL term, `K5/results/Qwen2.5-3B-Instruct_kl/`)**
- `configs/sweeps/calibrate_delta.yaml`: RL+Bonus, δ₀ = 0.1, λ = 0.3, lr 2e-5, KL 0.00125, 30 steps, Qwen2.5-3B on an L4.
- No collapse: answer rate 0.26 over the first 5 steps and 0.28 over the last 5 (lowest 0.14 at step 6). So δ comes from all 30 steps: **48.52229** (steps 1–10: 63.0, 11–20: 49.0, 21–30: 36.3).
- δ is linear in λ: 16.17 for λ 0.1, 48.52 for λ 0.3, 161.74 for λ 1.0.
- δ is still far larger than the task reward (issue 24). The team kept the matching rule (2026-11-29): λ · BCE in RL+Target is just as large against the task reward.
- The first run (no KL, `K5/results/Qwen2.5-3B-Instruct/`) is kept for reference. It collapsed, and its `k5_report.md` predates the KL decision.

**K6 sweeps (`K6/results/Qwen2.5-3B-Instruct/`, table in `docs/sweeps.md`)**

| Config | Dev regret [90% CI] | Dev answer rate | Selected |
|---|---|---|---|
| RL lr 1e-5 | 0.1099 [0.1023, 0.1173] | 0.349 | |
| RL lr 2e-5 | **0.0979** [0.0909, 0.1049] | 0.390 | yes |
| RL lr 5e-5 | 0.1234 [0.1152, 0.1316] | 0.465 | |
| RL+Target λ 0.1 | 0.1261 [0.1218, 0.1301] | 0.454 | |
| RL+Target λ 0.3 | **0.1089** [0.1047, 0.1131] | 0.405 | yes |
| RL+Target λ 1.0 | 0.1156 [0.1110, 0.1204] | 0.379 | |
| RL+Bonus δ 48.52229 | 0.0989 [0.0907, 0.1074] | 0.204 | yes (only config) |
| Base (R2) | 0.1433 | 0.400 | |

- 50 steps per config, 1,000 dev questions, K = 32, graded by alias match only (Deviation 2026-11-30). Both winners are better than the other two configs of their stage (paired 90% CIs above 0).
- No run collapsed. One non-finite gradient step each in RL+Bonus and λ 1.0 was skipped by the loop (issue 26).
- **RL+Bonus varies a lot between runs** (issue 25): the same config and seed gave 0.0859 in the first run (files lost when Drive filled up) and 0.0989 in the rerun. Worth discussing for the number of seeds.
- New configs for the core runs: `configs/rl_selected.yaml`, `configs/rl_target_selected.yaml`, `configs/rl_bonus_selected.yaml`. The winners equal the defaults in `rl.yaml` and `rl_target.yaml`, so `rl_2epoch.yaml` already uses lr 2e-5.

**K7: core runs, division of tasks (details and setup in [K7/README.md](K7/README.md))**

6 core runs (3 conditions × 2 seeds × 250 steps) + the 2-epoch RL run (500 steps) = 2,000 steps ≈ 68 GPU h on an L4 ≈ 116 Colab units. The group account has 17 units left, so the runs are split between three accounts and run in parallel:

| Who | Account | Runs (in this order) | Time | Units |
|---|---|---|---|---|
| Kushagra | group NLP account | RL+Bonus s0 | ~8.4 h (stops at 9.75 h at most) | ~14 |
| Rohit | own account | RL s0 → RL+Target s0 → RL+Bonus s1 | ~25.5 h | ~43 |
| Jatin | own account | RL s1 → RL+Target s1 → 2-epoch RL s0 | ~34.5 h | ~59 |

Each person has a notebook with their runs already set (`K7/K7_Core_Runs_<name>.ipynb`). Runs start once Rohit has tagged `v-prereg` on main.

**Warnings for everyone running K7:**
- **Colab Pro runs a session for 24 hours at most.** The notebooks save a checkpoint every 10 steps, so if a session stops in the middle, the progress is kept: start a new session, run the setup again and rerun Part 3, and the run resumes (at most ~20 minutes are lost).
- **Make sure you have enough storage on Google Drive while running (at least 10 GB free).** This happened to me in K6: Drive was full, results were not saved, and the units spent on them were wasted.
- Use an L4 (a T4 doesn't have enough memory), keep the tab open, and use a Drive folder named exactly `K7_Core_Runs` (the run IDs depend on it).

## What I did

**K1:**
- Built a Colab notebook and test script that start vLLM exactly as `Trainer` does, next to the training model, then check LoRA hot-loading and time generation. Tested on all three candidates.
- The first vLLM failures on a T4 were a full GPU (a model left in the notebook's memory), not a vLLM problem.
- Results are in RUNBOOK section 1.

**K4:**
- Timed full training steps (`rl_target`, the heaviest condition) for each candidate. The script searches for the largest micro-batch that fits.
- The learning pass is 80–90% of each step.
- Results and the full-plan compute estimate are in RUNBOOK section 1.

**K3 code fixes:**
- configurable micro-batch
- log-probs for completion positions only
- optional gradient checkpointing
- pruning of live adapters
- atomic checkpoints
- per-prompt sampling seeds
- new step metrics (timing, peak memory, degenerate outputs) and `samples.jsonl`

**K3 runs:**
- Two 20-step runs on Qwen2.5-1.5B, each killed with SIGKILL after the step-10 checkpoint and resumed.
- Run 3 (2026-11-26): 30 steps of plain RL at lr 1e-5 on Qwen2.5-3B, straight through, to check the collapse: the answer rate slid from 0.34 to ~0.08 (steps 11–22) without reaching 0.
- Run 4 (2026-11-27, the team's KL check with this notebook, `configs/checks/rl_kl_check.yaml`): the same run with the KL term kept the answer rate at ~0.33.
- Results are in RUNBOOK section 1 and `K3/results/`.

**K5:**
- `K5/K5_Delta_Calibration.ipynb` runs `scripts/calibrate_delta.py` on Colab and recomputes δ from the per-step gradient magnitudes in `metrics.jsonl`, with and without the collapsed steps, plus δ for each λ in the K6 grid.
- Run 1 (2026-11-26, no KL): collapsed to 0 answers by step 16; δ ≈ 56 from steps 1–5. Results in `K5/results/Qwen2.5-3B-Instruct/`.
- Run 2 (2026-11-29, with the KL term): no collapse, δ = 48.52229. Results in `K5/results/Qwen2.5-3B-Instruct_kl/`. The notebook's collapse rule was tightened from 2% to 5% answers (3 steps in a row).

**K6:**
- `K6/K6_Sweeps.ipynb` runs the two-stage sweep on Colab: stage 1 trains the three RL learning rates and picks the lowest dev regret; stage 2 trains RL+Target at three λ and RL+Bonus with δ matched to the selected λ, all at the selected lr. Each run is followed by a dev evaluation (1,000 questions, K = 32), and dev regret comes with paired bootstrap CIs.
- Runs resume from Drive checkpoints, and finished runs and evaluations are skipped, so the notebook can be rerun after a disconnect.
- Writes the sweep table for `docs/sweeps.md`, the three selected config files, a report and curves. Results (config, metrics and dev-eval metadata per run) in `K6/results/Qwen2.5-3B-Instruct/`.

**K7:**
- `K7/K7_Core_Runs_<name>.ipynb`: one notebook per person with their share of the core runs. Same setup as K6, plus: the same Drive folder name on every account (so run IDs match for R6), old checkpoints deleted while training (the training code keeps every checkpoint, ~9 GB per 250-step run), a runtime-hour limit for my share on the group account, a share zip per finished run with its evaluation command, compute log rows, and a Drive flush before the runtime disconnects.
- Tested on CPU with a stand-in trainer; the first GPU run is the real check.

**A2 review:**
- forced prompt asks for a best guess
- new `abstain_option` prompt for m_q
- case-insensitive abstention grading
- PREREGISTRATION.md and DESIGN.md updated

**Docs:**
- RUNBOOK (K1, K3, K4 results and the Colab setup)
- DESIGN
- PREREGISTRATION (Deviations)
- `prompts/README.md`
- `Work_Distribution_and_Dependency.md`
- K1, K2, K4 ticked in `scripts/github/tasks_data.py` → `docs/TASKS.md`; K3, K5, K6 ticked on 2026-11-30
- `docs/sweeps.md`, RUNBOOK (K5/K6 results, core-run commands with the selected configs), TIMELINE, Deviation 2026-11-30 (alias-only dev grading for K6)

Note: `K3/results/run1_Qwen2.5-1.5B_rl/k3_report.md` was produced before the abstention-collapse check existed, so it reports "reward rises: PASS". The run actually collapsed (see RUNBOOK); the check was added afterwards and flags this run.

## To discuss with everyone (from 2026-11-19)

Items 1, 2, 3 and 5 are settled: the team chose Qwen2.5-3B (Gate G1), Rohit fixed the duplicate questions, and the RL collapse is handled by the KL term (Deviation 2026-11-29). Compute for the core runs is still open (see K7 above).

1. **Model choice and budget.**
   - On the shared Colab Pro account (~100 units/month), the full plan is ~67 units on Qwen2.5-1.5B, ~150 on 3B and ~180 on 4B.
   - 3B or 4B needs extra units or fewer seeds (the proposal allows fewer seeds for a larger model).
2. **RL collapse.**
   - Plain RL on 1.5B collapses to always-UNKNOWN within 5 steps, after which its gradient is exactly zero. RL+Target does not collapse.
   - Do we keep RL as preregistered (and report the collapse), or change the learning rate, add a KL term on the decision token, or rely on the model choice? Any change is a Deviation.
3. **t-sensitivity of Qwen2.5-1.5B.**
   - Its answer rate does not fall with t even before training. This bears on Gate G1 criterion 3 (readout v > 0).
   - Qwen2.5-3B's abstention rose with t in the K1/K2 checks.
   - Qwen3-4B says UNKNOWN only ~4% of the time.
4. **Prompt changes from the A2 review.** R2 (forced answers, p̂, prior) should use the amended forced prompt. R4/R6 compute m_q on the new `abstain_option` prompt.
5. **Duplicate questions.**
   - `tf.data.splits.load_questions` returns every TriviaQA row for an ID (dev: 1,796 rows for 1,000 questions). This affects train, dev and eval.
   - One-line fix: keep the first row per `question_id`. Not changed, since it is in the data code.
6. **Shared account rules:** one GPU job at a time, disconnect after use, log units in `docs/compute_log.md`.
7. **W&B** is unavailable for new accounts. If anyone already has an account, we could use a shared team; otherwise `metrics.jsonl` only.
8. **Pushing my branch:** it changes training, prompts, grading and docs, so it needs a review (S1) before merging.

## Issues found

All 27 issues, grouped as open, fixed or documented, are in [Issues_in_Repo.md](Issues_in_Repo.md). The main ones:

| Issue | Status |
|---|---|
| Micro-batch hardcoded to 32; full-vocabulary logits over the whole sequence (out of memory) | Fixed |
| Live adapters never deleted (~25 GB per run); non-atomic checkpoint writes | Fixed |
| vLLM used one sampling seed for all prompts | Fixed |
| m_q measured on a prompt without UNKNOWN; forced prompt allowed refusals; case-sensitive abstention grading | Fixed (Deviations) |
| RL collapse on Qwen2.5-1.5B and 3B without a KL term; RL+Bonus collapsed too | Handled: KL term (Deviation); no collapse in K5 or K6 |
| Calibrated δ for RL+Bonus (48.5) dwarfs the task reward | Handled: matching rule kept (team decision) |
| RL+Bonus dev regret differs between two runs of the same config (0.0859 vs 0.0989) | Open, for discussion (seeds) |
| Duplicate questions from `load_questions` | Fixed by Rohit |
| `test_figures` fixture test fails with newer packages | Fixed by Arihan |

## What I need to continue

| Next step | Waiting on |
|---|---|
| K7: the other six core runs (split in `K7/README.md`) | Rohit and Jatin (~43 and ~59 units on their own accounts); my run is done |
| Optional speed-up test (smaller vLLM share, gradient checkpointing with larger micro-batches) | Compute units |

## Running the notebooks

The notebooks run on Google Colab Pro (L4) and read from a Drive folder `My Drive/Kushagra Tasks/` containing:
- `nlp_project_cse_595.zip`: a snapshot of the code (the zip comment records the commit)
- the `K1/`, `K3/`, `K4/`, `K5/` and `K6/` folders (K7 uses its own folder, `My Drive/K7_Core_Runs/`; see `K7/README.md`)

Each notebook installs the project, restarts the session once, runs its test in a separate process, and writes `results/` plus a zip on Drive. Order: K4 before K3, K5 and K6 (they read the micro-batch K4 found for the same GPU); K5 before K6 (δ). K6 needs about 11–12 GPU hours on an L4 and about 2 GB of free Drive space per run.
