# Kushagra: tasks K1–K8

## Status

| Task | Status | Result |
|---|---|---|
| **K1** Environment, W&B, vLLM, LoRA hot-loading | Done | Colab Pro L4 works for all three candidates; vLLM runs next to the training model; hot-loaded adapters match the training model 8/8; generation 21–30× faster than HF. Decision: keep vLLM. W&B not available (public signup disabled). |
| **K2** Generation wrapper | Done | Verified by the K1 test (1,280 completions per step, no empty ones, all candidates); dry run passes on CPU. Seeds fixed to be per prompt after K3. |
| **K4** Step time per candidate | Done | L4: 41.9 s (1.5B), 93.6 s (3B), 111.5 s (4B) per step; `step_time.json` per candidate for the gate report |
| **K3** Training loop | Engineering done; behaviour pending | Checkpointing, resume after a hard kill, logging and memory verified. On Qwen2.5-1.5B, RL collapses to always-UNKNOWN by step 6 and RL+Target does not. Neither shows a falling answer rate with t in 20 steps. To recheck on the chosen model. |
| **A2 review** Prompts | Done | Three issues fixed (see `prompts/README.md`), recorded as Deviations |
| **K5** RL+Bonus δ calibration | Not started | Needs K3 and J2 |
| **K6** Sweeps | Not started | Needs K3, K5, J2, R4 |
| **K7** Queue core runs | Not started | Needs K6 and a compute plan |
| **K8** Monitor runs, compute log | Not started | Needs K7 |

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
- Two 20-step runs, each killed with SIGKILL after the step-10 checkpoint and resumed.
- Results are in RUNBOOK section 1 and `K3/results/`.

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

## To discuss with everyone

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

All 21 issues, grouped as open, fixed or documented, are in [Issues_in_Repo.md](Issues_in_Repo.md). The main ones:

| Issue | Status |
|---|---|
| Micro-batch hardcoded to 32; full-vocabulary logits over the whole sequence (out of memory) | Fixed |
| Live adapters never deleted (~25 GB per run); non-atomic checkpoint writes | Fixed |
| vLLM used one sampling seed for all prompts | Fixed |
| m_q measured on a prompt without UNKNOWN; forced prompt allowed refusals; case-sensitive abstention grading | Fixed (Deviations) |
| RL collapse on Qwen2.5-1.5B | Open: team decision |
| Duplicate questions from `load_questions` | Open: data code |
| `test_figures` fixture test fails with newer packages | Open: figures code |

## What I need to continue

| Next step | Waiting on |
|---|---|
| K3 final check on the chosen model (`rl` and `rl_target`, 20 steps, real prior) | **R3** (model choice) and **R2** (prior) |
| Optional speed-up test (smaller vLLM share, gradient checkpointing with larger micro-batches) | R3 (run on the chosen model) |
| K5 δ calibration (30 steps) | K3 final check, **J2** |
| K6 sweeps (7 configs × 50 steps) | K5, J2, **R4** (dev regret) |
| K7 core runs | K6, team agreement on the compute budget |
| K8 monitoring | K7 |

**What has to be rerun once the model is chosen:**
- **K1 and K2:** nothing. They were verified on all three candidates.
- **K4:** nothing, unless the settings or the GPU change (vLLM share, gradient checkpointing, A100). Then retime the chosen model only (~0.5 unit).
- **K3:** a short final check on the chosen model with the real prior, and with whatever the team decides about the RL collapse (~1–2.5 units).

## Running the notebooks

The notebooks run on Google Colab Pro (L4) and read from a Drive folder `My Drive/Kushagra Tasks/` containing:
- `nlp_project_cse_595.zip`: a snapshot of this branch, since it isn't pushed
- the `K1/`, `K3/` and `K4/` folders

Each notebook installs the project, restarts the session once, runs its test in a separate process, and writes `results/` plus a zip on Drive. Order: K4 before K3 (K3 reads the micro-batch K4 found for the same GPU).
