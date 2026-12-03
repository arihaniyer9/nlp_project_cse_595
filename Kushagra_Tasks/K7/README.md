# K7: Core runs

The 7 core training runs, split between three Colab accounts so they run in parallel. Each person has their own notebook with their runs already set.

## Division of tasks

| Who | Account | Notebook | Runs (in this order) | Time | Units |
|---|---|---|---|---|---|
| Kushagra | group NLP account | `K7_Core_Runs_Kushagra.ipynb` | RL+Bonus s0 | ~8.4 h | ~14 |
| Rohit | own account | `K7_Core_Runs_Rohit.ipynb` | RL s0 → RL+Target s0 → RL+Bonus s1 | ~25.5 h | ~43 |
| Jatin | own account | `K7_Core_Runs_Jatin.ipynb` | RL s1 → RL+Target s1 → 2-epoch RL s0 | ~34.5 h | ~59 |
| **Total** | | | 7 runs, 2,000 steps | ~68 h | ~116 |

- Configs: `configs/rl_selected.yaml` (lr 2e-5), `configs/rl_target_selected.yaml` (lr 2e-5, λ 0.3), `configs/rl_bonus_selected.yaml` (lr 2e-5, δ 48.52229) and `configs/rl_2epoch.yaml` (500 steps). These are the K6 winners (`docs/sweeps.md`); all have the KL term. 2 seeds per core condition for Qwen2.5-3B (PREREGISTRATION §11). TAPS is already done (J3).
- Times use the K6 step times on an L4 (RL+Bonus 116 s, RL 120 s, RL+Target 126 s per step) plus setup. Units assume ~1.7 per hour on an L4; Colab's Resources panel shows the exact rate.
- Seed 0 of every condition is trained first, so the evaluation (R6) can start early.
- My share must stay under 10 hours on the group account: my notebook stops training at 9 h 45 min of runtime (summed over sessions), saves and disconnects. The run itself should take ~8.4 h.

## Status (2026-12-03)

| Run | Who | Status |
|---|---|---|
| RL+Bonus s0 | Kushagra | **Finished**: 250/250 steps, no collapse, 8.3 GPU hours, run ID `rl_bonus-s0-3a9edc9cf702`. Results in [results/](results/README.md) |
| RL s0, RL+Target s0, RL+Bonus s1 | Rohit | Not reported here yet |
| RL s1, RL+Target s1, 2-epoch RL s0 | Jatin | Not reported here yet |

`v-prereg` is tagged on main `c87bc1a`, the commit the code zip is built from. My session disconnected once (at step 83) and the run resumed from the step 80 checkpoint without problems, so the resume works on a real GPU. The notebooks, the code zip, `base_prior.json` and the configs have not changed since 2026-11-30, so runs that are in progress keep their run IDs.

## Warnings: please read before starting

1. **Colab Pro runs a session for 24 hours at most.** Rohit's and Jatin's shares are longer than that. The notebooks save a checkpoint every 10 steps, so if a session stops in the middle, the progress is kept: start a new session, run the setup again and rerun Part 3. Finished runs are skipped and the current run resumes from its last checkpoint (at most 10 steps, ~20 minutes, are lost).
2. **Make sure you have enough storage on Google Drive while running (at least 10 GB free).** This happened to me in K6: Drive filled up, checkpoints and results were not saved even though the notebook said they were, and the units spent on those runs were wasted. The notebook shows the free space in Part 2.1. It deletes old checkpoints while training (keeps the newest two), but a run still needs about 1 GB while it trains and about 0.7 GB per finished run.
3. **Use an L4 GPU** (Runtime → Change runtime type). A T4 doesn't have enough memory for the training model and vLLM together (it failed in K6); the notebook stops if the GPU is too small.
4. **Keep the browser tab open** while it runs. Colab can stop a session that is left alone.
5. **Don't start before the `v-prereg` tag is on main** (R5). The preregistration requires it before any core result exists.

## Setup

1. In **My Drive**, make a folder named exactly **`K7_Core_Runs`**. The run ID includes the paths, so the same folder name on every account gives every run the same ID, and Rohit can evaluate all runs with one command.
2. Put three files in it:
   - your notebook from this folder
   - `base_prior.json` from this folder (a copy of R2's prior for Qwen2.5-3B)
   - `nlp_project_cse_595.zip` from this folder: the code snapshot the notebooks install (built from main `c87bc1a` with `git archive --format=zip`; later commits only add docs and these notebooks)
3. Open the notebook from that folder in Colab and select an L4.
4. Running order: Part 0 → 1.1 → 1.2 → 1.3 (restarts the session) → Part 0 → 1.4 → Part 2. Then click on cell 3.1 and choose **Runtime → Run cell and below**, so Parts 3 and 4 run by themselves.
5. After a disconnect: Part 0 → 1.1 → 1.2 → 1.3 → Part 0 → 1.4 → Part 2, then again **Run cell and below** from 3.1.
   - What I did instead, and it worked: after the restart in 1.3, comment out the lines of cell 1.3 and use **Runtime → Run all**. On a new runtime, uncomment 1.3 and repeat the two steps.
6. Don't interrupt cell 3.1 while it trains: the training process keeps running in the background. To stop, use Runtime → Disconnect and delete runtime; the run resumes from its last checkpoint next time.

At the end, the notebook waits until Drive has finished uploading and then disconnects the runtime, so no units are wasted and no files are lost.

## After your runs

- `share/K7_<run>.zip` (one per finished run, ~360 MB): the run folder with the final checkpoint and `eval_command.txt`. **Share these with Rohit** for the evaluation (R6). Unzipped into `My Drive/K7_Core_Runs/results/Qwen2.5-3B-Instruct/`, the command in `eval_command.txt` finds the run.
- `compute_log_rows_<name>.md`: **send to Arihan** for `docs/compute_log.md` (K8).
- `k7_<name>_report.md`: post the table in the group (answer rate, collapse check, GPU hours).

The notebooks were tested on CPU with a stand-in trainer (queue, resume, checkpoint pruning, the 10-hour stop, share zips, report). The first GPU run (mine, 2026-12-03) went through: training, a resume after a disconnect, checkpoint pruning, the share zip, the report and the Drive flush before the disconnect.

Two things to know when reading the outputs:
- `metrics.jsonl` keeps both copies of steps that were redone after a resume (issue 28); use the later row of each step. The notebook's summary already does this.
- If your Drive folder is not directly in My Drive (mine was in `My Drive/Kushagra Tasks/`), the run ID is different and the share zip has to be unzipped into the same path; `eval_command.txt` has the paths.
