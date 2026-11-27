# Kushagra: tasks K1–K7

## Status

| Task | Status | Result |
|---|---|---|
| **K1** Environment, W&B, vLLM, LoRA hot-loading | Done | Colab Pro L4 works for all three candidates; vLLM runs next to the training model; hot-loaded adapters match the training model 8/8; generation 21–30× faster than HF. Decision: keep vLLM. W&B not available (public signup disabled). |
| **K2** Generation wrapper | Done | Verified by the K1 test (1,280 completions per step, no empty ones, all candidates); dry run passes on CPU. Seeds fixed to be per prompt after K3. |
| **K4** Step time per candidate | Done | L4: 41.9 s (1.5B), 93.6 s (3B), 111.5 s (4B) per step; `step_time.json` per candidate for the gate report |
| **K3** Training loop | Engineering done; **waiting on the team's decision** | Checkpointing, resume after a hard kill, logging and memory verified. Plain RL collapses to always-UNKNOWN on Qwen2.5-1.5B (my run 1) and Qwen2.5-3B (J2). New 3B run at lr 1e-5: slower, but still slides to ~8% answers (see below). |
| **A2 review** Prompts | Done | Three issues fixed (see `prompts/README.md`), recorded as Deviations |
| **K5** RL+Bonus δ calibration | Run done; **waiting on the team's decision** | 30-step calibration on 3B: RL+Bonus also collapses, and the calibrated δ is ~55, far larger than the task reward (see below) |
| **K6** Sweeps | Not started | **Waiting on the team's decision** (K3, K5) and **Rohit's R4** (dev regret) |
| **K7** Queue core runs | Not started | Needs K6 and a compute plan |

## Current status (2026-11-26): waiting on the team

**I'm waiting on the team's decision on the two issues below before going further, and on Rohit's R4 (dev regret) before I can start the K6 sweeps.**

Both runs hit the same problem: the model learns to say UNKNOWN to everything, after which every rollout gets the same reward, the gradient is zero and it stops learning. Because of this, both the RL baseline and RL+Bonus are failing on Qwen2.5-3B.

**1. Plain RL at a lower learning rate (K3 run 3, `K3/results/run3_Qwen2.5-3B_rl_lr1e-5/`)**
- Qwen2.5-3B, `configs/sweeps/rl_lr1e-5.yaml`, 30 steps, L4, R2 prior, micro-batch 4.
- At lr 2e-5 (Jatin's J2) the answer rate went from 0.30 to 0.00 within 20 steps. At lr 1e-5 it never reaches zero, but it still slides: 0.34 at step 1, ~0.08 over steps 11–22 (0.013 at step 16), back to ~0.15–0.19 at steps 24–30.
- 78–96% of groups have zero advantage throughout. Accuracy when answering rises (0.40 → 0.6–0.9).
- So a lower learning rate slows the collapse but doesn't clearly fix it.

**2. RL+Bonus δ calibration (K5, `K5/results/Qwen2.5-3B-Instruct/`)**
- `configs/sweeps/calibrate_delta.yaml` as planned: RL+Bonus, δ₀ = 0.1, λ = 0.3, lr 2e-5, 30 steps.
- **RL+Bonus collapses too, faster than plain RL:** answer rate 0.34 at step 1, under 0.10 from step 5, ~0 from step 9, exactly 0 from step 16.
- **δ is far too large:**

  | Steps used | δ |
  |---|---|
  | Step 1 only | 53 |
  | Steps 1–5 (model still answering) | **56** |
  | Steps 1–10 | 97 |
  | Steps 1–15 (the notebook's "clean steps") | 127 |
  | All 30 (the script's value) | 241 |

- δ is already ~53 at step 1, before any collapse, so the size comes from the matching rule itself. The RL loss is divided by tokens × rollouts (32 × 1,024), while the BCE is averaged over 128 pairs.
- With δ ≈ 55 and a task reward of at most 0.8, the bonus would dominate the reward. RL+Bonus would mostly learn to copy the answer/abstain labels and ignore whether the answer is right.
- Gradient cosine: +0.49 at step 1, +0.23 at step 11, undefined at step 21 (the bonus gradient was 0 after the collapse).
- Note: the report's recommended δ (127) uses the notebook's collapse rule (3 steps in a row under 2% answers), which is too lenient for a slide this fast. The best estimate is ~55 from steps 1–5.
- The δ config file is **not** added yet; it waits for the decision below.

**Decisions needed from the team**
1. **Plain RL:** keep it as preregistered and report the collapse, then add lr 1e-5 to the K6 sweep to check a longer run? Or change something first (a Deviation)?
2. **RL+Bonus:** (a) use δ ≈ 55 as the rule gives it and explain it in the report, (b) change how δ is matched (a Deviation), or (c) make RL+Bonus a secondary condition to save compute?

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
- Run 3 (2026-11-26): 30 steps of plain RL at lr 1e-5 on Qwen2.5-3B, straight through, to check the collapse (see Current status).
- Results are in RUNBOOK section 1 and `K3/results/`.

**K5:**
- `K5/K5_Delta_Calibration.ipynb` runs `scripts/calibrate_delta.py` on Colab and recomputes δ from the per-step gradient magnitudes in `metrics.jsonl`, with and without the collapsed steps, plus δ for each λ in the K6 grid.
- One 30-step calibration run on Qwen2.5-3B (2026-11-26); results in `K5/results/Qwen2.5-3B-Instruct/`.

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
- K1, K2, K4 ticked in `scripts/github/tasks_data.py` → `docs/TASKS.md`

Note: `K3/results/run1_Qwen2.5-1.5B_rl/k3_report.md` was produced before the abstention-collapse check existed, so it reports "reward rises: PASS". The run actually collapsed (see RUNBOOK); the check was added afterwards and flags this run.

## To discuss with everyone (from 2026-11-19)

Items 1, 3, 5 and part of 2 are settled: the team chose Qwen2.5-3B (Gate G1), and Rohit fixed the duplicate questions. The open RL questions are under Current status above.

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

All 24 issues, grouped as open, fixed or documented, are in [Issues_in_Repo.md](Issues_in_Repo.md). The main ones:

| Issue | Status |
|---|---|
| Micro-batch hardcoded to 32; full-vocabulary logits over the whole sequence (out of memory) | Fixed |
| Live adapters never deleted (~25 GB per run); non-atomic checkpoint writes | Fixed |
| vLLM used one sampling seed for all prompts | Fixed |
| m_q measured on a prompt without UNKNOWN; forced prompt allowed refusals; case-sensitive abstention grading | Fixed (Deviations) |
| RL collapse on Qwen2.5-1.5B and 3B (lr 2e-5 and, more slowly, 1e-5); RL+Bonus collapses too | Open: team decision |
| Calibrated δ for RL+Bonus (~55) dwarfs the task reward | Open: team decision |
| Duplicate questions from `load_questions` | Fixed by Rohit |
| `test_figures` fixture test fails with newer packages | Fixed by Arihan |

## What I need to continue

| Next step | Waiting on |
|---|---|
| Close K3 | **Team decision** on the RL collapse |
| Close K5 (add the δ config file) | **Team decision** on δ for RL+Bonus |
| K6 sweeps (7 configs × 50 steps) | **Team decision** (above) and **Rohit's R4** (dev regret) |
| K7 core runs | K6, team agreement on the compute budget |
| Optional speed-up test (smaller vLLM share, gradient checkpointing with larger micro-batches) | Compute units |

**What has to be rerun once the model is chosen:**
- **K1 and K2:** nothing. They were verified on all three candidates.
- **K4:** nothing, unless the settings or the GPU change (vLLM share, gradient checkpointing, A100). Then retime the chosen model only (~0.5 unit).
- **K3:** a short final check on the chosen model with the real prior, and with whatever the team decides about the RL collapse (~1–2.5 units).

## Running the notebooks

The notebooks run on Google Colab Pro (L4) and read from a Drive folder `My Drive/Kushagra Tasks/` containing:
- `nlp_project_cse_595.zip`: a snapshot of the code (the zip comment records the commit)
- the `K1/`, `K3/`, `K4/` and `K5/` folders

Each notebook installs the project, restarts the session once, runs its test in a separate process, and writes `results/` plus a zip on Drive. Order: K4 before K3 and K5 (both read the micro-batch K4 found for the same GPU).
