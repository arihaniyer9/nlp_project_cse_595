# Runbook

How to set up the environment (Slurm cluster or Google Colab Pro), submit each job type, resume, and find outputs. All reported runs used Colab Pro; see "Colab Pro (current setup)" below.

## 1. Environment

```bash
git clone https://github.com/arihaniyer9/nlp_project_cse_595.git
cd nlp_project_cse_595
conda env create -f environment.yml
conda activate tf
pip install -e ".[dev]"
pip install -e ".[gpu]"          # vLLM; see the V100 note below
wandb login                      # once per user; the key is stored in ~/.netrc, never in the repo
export HF_HOME=$PWD/cache/hf     # model cache (gitignored)
pytest                           # sanity check
```

**vLLM on V100 (verify on day 1, task K1).** V100s are compute capability 7.0 and have no bf16. vLLM must run with `dtype="half"`; recent releases may need `enforce_eager=True` on Volta, and some releases have dropped Volta support. Check:

```bash
python -c "from vllm import LLM, SamplingParams; llm = LLM('Qwen/Qwen2.5-1.5B-Instruct', dtype='half', enable_lora=True, max_lora_rank=16, enforce_eager=True, gpu_memory_utilization=0.45); print(llm.generate(['Hello'], SamplingParams(max_tokens=8))[0].outputs[0].text)"
```

Then check LoRA hot-loading by saving an adapter from a dry run and passing a `LoRARequest` (see `tf.train.generate.VLLMGenerator`).

**If vLLM fails:** set `generation.backend: hf` and `train.rollouts_per_group: 4` in a new config (HF fallback, 4 rollouts per threshold) and record the deviation in PREREGISTRATION.md.

### Colab Pro (current setup)

Verified on an NVIDIA L4 (K1–K4). Notebooks that do all of this step by step: [`02_Data_and_Grading/environment_check/`](../02_Data_and_Grading/environment_check/) (environment and vLLM), [`04_Training_Checks/training_loop_and_kl/`](../04_Training_Checks/training_loop_and_kl/) (training run with resume) and [`04_Training_Checks/step_time/`](../04_Training_Checks/step_time/) (step timing).

```bash
pip install -e ".[dev,gpu]"
pip uninstall -y torchao          # Colab's preinstalled torchao breaks `import peft`
# then restart the Colab session (new packages, empty GPU)
WANDB_MODE=disabled python -m pytest
```

Running training on Colab:

```bash
WANDB_MODE=disabled python scripts/train.py --config configs/rl.yaml --set     model.name=Qwen/Qwen2.5-1.5B-Instruct train.micro_batch=8 train.prior_path=<path to base_prior.json>     output_root=/content/drive/MyDrive/<folder>/runs generation.adapter_sync_dir=/content/live_adapters
```

- `output_root` on Google Drive: Colab's local disk is wiped when a session ends, and checkpoints must survive to resume. Rerunning the same command resumes from the latest checkpoint.
- `generation.adapter_sync_dir` on local disk: the per-step adapters for vLLM are only needed for one step (the newest two are kept).
- `train.micro_batch` per model on an L4 (K4): 8 for Qwen2.5-1.5B, 4 for Qwen2.5-3B and Qwen3-4B. Larger GPUs fit larger values; the gradient is the same for any value.
- Run notebook code as a separate process (as the notebooks do): vLLM refuses to start if a model left in the notebook's own memory holds the GPU.
- W&B: not available (public signup disabled), so set `WANDB_MODE=disabled`; all metrics are in `outputs/<run_id>/metrics.jsonl`.
- The team shares one Colab Pro account (about 100 compute units per month; an L4 costs about 1.7 units per hour). Run one GPU job at a time, disconnect the runtime after use, and note usage in `06_Core_Runs/compute_log.md`.

| Item | Status (filled in by K1) |
|---|---|
| vLLM version | 0.33.0 (torch 2.14.0+cu130, transformers 5.20.2, peft 0.21.2, Python 3.13) |
| vLLM on V100 works | Not tested (no V100 access). Works on Colab Pro NVIDIA L4 for all three candidates, see below |
| LoRA hot-loading works | Yes, all three candidates (see below) |
| Partition / GRES string | Not applicable: Colab Pro runtime, no Slurm |
| Seconds per step (chosen model) | Full step on Colab Pro L4 (K4): 41.9 s (Qwen2.5-1.5B), 93.6 s (Qwen2.5-3B), 111.5 s (Qwen3-4B); see below |

### K1 results: Colab Pro, NVIDIA L4 (2026-11-18)

Environment: NVIDIA L4 (23 GB, compute capability 8.9, bf16 supported), driver 580.82.07, CUDA 13.0, 53 GB RAM, code at commit `1067d8b`. Install as above with `pip install -e ".[dev,gpu]"`, then `pip uninstall -y torchao`: Colab's preinstalled torchao is incompatible with peft and breaks `import peft`.

The test reproduces the trainer's setup (`tf.train.loop.Trainer`):
- The training model is loaded with `load_policy` (fp16 base + LoRA r=16).
- `VLLMGenerator` is started next to it on the same GPU, with `gpu_memory_utilization: 0.45`, `dtype="half"` and `enforce_eager=True`.
- The adapter is saved and hot-loaded under a new LoRA id, as `_sync_vllm` does each step.

Hot-loading is checked with greedy decoding on 8 dev questions:
- An untrained adapter (LoRA B = 0) must leave the answers unchanged.
- A perturbed adapter must change them, and vLLM's answers must match the training model's own `generate` with the same weights.

| Model | vLLM starts next to training model | Untrained adapter: answers unchanged | Updated adapter: answers changed / match training model | vLLM KV cache |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | yes | 8/8 | 2/8 changed, 8/8 match | 6.1 GiB |
| Qwen2.5-3B-Instruct | yes | 8/8 | 1/8 changed, 8/8 match | 3.2 GiB |
| Qwen3-4B | yes | 8/8 | 4/8 changed, 8/8 match | 1.5 GiB |

Generation time for one training step (32 questions × (forced + 4 thresholds) × 8 samples = 1,280 answers, `max_new_tokens: 32`):

| Model | vLLM (s/step) | HF fallback (s/step) | Speed-up | GPU memory free with both loaded |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 7.8 | 212.7 | 27× | 9.1 GB |
| Qwen2.5-3B-Instruct | 7.2 | 215.4 | 30× | 6.1 GB |
| Qwen3-4B | 11.0 | 231.0 | 21× | 4.5 GB |

**Decision: keep `generation.backend: vllm`** (as in `configs/base.yaml`); no deviation from the preregistration. Over a 250-step run, generation takes about 30–45 min with vLLM, against about 15 h with the HF fallback.

Notes:
- The "GPU memory free" column is what is left for training activations and optimizer state. It is tight for Qwen3-4B (4.5 GB), and the hardcoded loss micro-batch of 32 (`loop.py`, full-vocabulary fp32 log-softmax) will likely not fit there. A configurable micro-batch is needed in K3, and the full step memory/time is measured in K4.
- vLLM logs `Casting torch.bfloat16 to torch.float16` (expected with `dtype="half"`). The L4 supports bf16, so bf16 is an option if we stay on Colab; fp16 was kept to match the frozen config.
- The first vLLM start on a fresh runtime took ~3 min (one-time setup); later starts took 45–60 s.
- `tf.data.splits.load_questions` returns duplicate rows (dev: 1,796 rows for 1,000 question IDs), because TriviaQA repeats questions. The K1 test de-duplicates by `question_id`.
- W&B: not set up. W&B is now CoreWeave Forge, and public signup was disabled when tried (2026-11-18), so no new account could be created. Runs still log every metric to `outputs/<run_id>/metrics.jsonl` (`RunLogger` skips W&B when it is unavailable). If a team member has an existing W&B account, a shared team under it can be added later; `WANDB_MODE=offline` keeps W&B-format logs locally for a later sync.
- K2 (generation wrapper) verified by the same test: `VLLMGenerator` and `HFGenerator` both generate the forced and threshold batches on the GPU (1,280 completions per step, no empty completions, all three candidates), and `scripts/dry_run.py` passes on CPU.

### K4 results: seconds per training step, Colab Pro NVIDIA L4 (2026-11-19)

Measured with the repo's `Trainer` (vLLM + LoRA training on one GPU, `gpu_memory_utilization: 0.45`, fp16), condition `rl_target` (the most work per step of the core conditions, so an upper bound), mean of 3 steps after one warm-up step. The micro-batch is the largest of 32/16/8/4/2/1 that fits (without gradient checkpointing). Placeholder prior Beta(1, 1): the R2 prior changes labels only, not the computation. Code: `1067d8b` + branch `Kushagra_Task`; tests 158 passed, 1 known failure.

| Model | Micro-batch | s/step | Generation | Learning | vLLM sync | Peak training-process memory | h per 250 steps | h for full plan (3,380 steps) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 8 (16 OOM) | **41.9** | 7.7 | 33.7 | 0.4 | 6.9 GB | 2.9 | 39 |
| Qwen2.5-3B-Instruct | 4 (8 OOM) | **93.6** | 8.6 | 84.5 | 0.5 | 9.5 GB | 6.5 | 88 |
| Qwen3-4B | 4 (8 OOM) | **111.5** | 9.8 | 101.1 | 0.5 | 11.6 GB | 7.7 | 105 |

Full plan = sweeps 7 × 50 + δ calibration 30 + core 3 conditions × 3 seeds × 250 + TAPS 250 + RL 2-epoch 500 steps; it excludes evaluation, probes, R2's forced answers and vLLM start-up (~1–3 min per run). `step_time.json` per candidate (for `scripts/pilot.py`) is in the K4 results.

Notes:
- The learning pass is 80–90% of each step; generation with vLLM is under 10 s. The micro-batch is memory-bound: the GPU was ~22 of 22.5 GB full in every case.
- vLLM's 45% share is more than the smaller models need (1.5B: 6.1 GiB of KV cache; 3B: 3.2 GiB). A smaller share, or gradient checkpointing with a larger micro-batch, may shorten the learning pass; not measured yet.
- A 250-step 3B run (6.5 h) or the 500-step 2-epoch run is longer than a comfortable Colab session, so runs rely on checkpoint/resume (K3).
- With the KL term (Deviation 2026-11-29, in every RL-based config) a 3B step takes about 115.7 s on an L4 instead of 91.4 s (KL check, `04_Training_Checks/training_loop_and_kl/results/run4_Qwen2.5-3B_rl_kl_check/`): about 8.0 h per 250 steps.

### K3 results: 20-step runs with an interrupted resume, Colab Pro NVIDIA L4 (2026-11-19)

Qwen2.5-1.5B-Instruct, `scripts/train.py`, 20 steps, checkpoint every 5, micro-batch 8, placeholder prior Beta(1, 1) (R2 not done yet). Checkpoints went to Google Drive (`output_root`) and per-step adapters to local disk (`generation.adapter_sync_dir`). Each run was killed with SIGKILL (process group: trainer + vLLM engine) right after the step-10 checkpoint, then the identical command was rerun.

| | `configs/rl.yaml` | `configs/rl_target.yaml` (λ = 0.3) |
|---|---|---|
| Resume after kill | yes: `resumed … step_00010 at step 10`; steps 1–20 logged once each; loss scale carried over | yes (same) |
| Empty / repetitive completions | 0% / 0% | 0% / ≤ 0.1% |
| Answer rate, step 1 (t = 0.2 / 0.4 / 0.6 / 0.8) | 16 / 16 / 18 / 23% | 13 / 13 / 21 / 16% |
| Answer rate, mean of last 5 steps | **0% (collapsed from step 6)** | 27% |
| Groups with zero advantage, last 5 steps | 100% (gradient exactly 0) | 36% |
| Mean P(UNKNOWN) as first token, step 1 → 20 | 0.83 → 1.00 | 0.83 → 0.78 |
| Decision BCE, step 1 → last 5 steps | n/a | 0.35 → ~0.19 (label agreement 0.60 → ~0.69) |
| Mean reward, steps 1–5 → 16–20 | −0.027 → 0.000 (rise caused by the collapse) | −0.059 → −0.065 (flat) |
| Answer rate decreasing in t | no | no |
| Seconds per step | 37.0 | 43.3 |

Findings:
- The loop, checkpointing, resume after a hard kill, Drive outputs, adapter pruning and step logging all work.
- **RL collapses into always answering UNKNOWN within 5 steps** on this model. Once every rollout abstains, every reward is 0, so every advantage and the gradient are exactly 0, and the policy cannot recover (Che et al., 2026). RL+Target does not collapse: the BCE on the decision token keeps a gradient on every (q, t) pair.
- In neither run does the answer rate fall with t, and Base already shows no such trend at step 1. Twenty steps is short, but for the pilot (Gate G1 criterion 3, readout v > 0) this is a warning sign for Qwen2.5-1.5B. In the K1/K2 checks, Qwen2.5-3B's abstention rose with t.
- How to handle the RL collapse is a design decision for the team (learning rate, a KL term, model choice); any change needs a Deviations entry.

### K5 and K6 results with the KL term, Colab Pro NVIDIA L4 (2026-11-29 to 2026-11-30)

Qwen2.5-3B-Instruct, KL term kl_coef = 0.00125 (Deviation 2026-11-29), micro-batch 4, R2 prior, code `c144af6`.

- **K5 δ calibration** (`configs/sweeps/calibrate_delta.yaml`, 30 steps, λ = 0.3): no collapse (answer rate 0.26 in the first 5 steps, 0.28 in the last 5), so δ comes from all 30 steps: **δ = 48.52229**. Gradient cosine +0.49 / +0.32 / +0.39 at steps 1 / 11 / 21. Results: `04_Training_Checks/delta_calibration/results/Qwen2.5-3B-Instruct_kl/`.
- **K6 sweeps** (7 configs × 50 steps): selected lr 2e-5, λ 0.3, and δ 48.52229 for RL+Bonus. No run collapsed. Table and notes in `05_Sweeps/sweeps.md`; results in `05_Sweeps/results/Qwen2.5-3B-Instruct/`. 121.5 s per step on average.
- Colab note: Drive uploads from the runtime are asynchronous. When Drive is full, checkpoint files are lost even though the notebook reports them saved, and a resume starts from an older checkpoint. Keep at least 10 GB free on Drive (about 2 GB per run while training) and wait a few minutes after a run ends before deleting the runtime.

## 2. One-time data and prior

Done 2026-11-12 (A1, A2): `data/splits/*.json` committed (8,000 / 1,000 / 2,000; identical on rerun; no ID or normalized-text overlap between splits; the `rc.nocontext` source has 76,523 train and 9,960 validation questions). `check_tokens.py` passes for all four tokenizers (`UNKNOWN` = id 51378, also in context after the chat template, Qwen3 in non-thinking mode).

```bash
python scripts/make_splits.py                              # data/splits/*.json (commit these)
python prompts/check_tokens.py                             # abstain word is one token everywhere
python scripts/fit_prior.py --config configs/base.yaml    # outputs/prior/base_prior.json + base_train_k.npy (GPU)
```

## 3. Slurm jobs

All templates live in `slurm/` (on Colab, use the commands under "Colab Pro (current setup)" in section 1 instead): partition `gpu`, one GPU, 8 hours, 32 GB, logs in `logs/%x-%j.{out,err}`. If the cluster requires an account, uncomment the `#SBATCH --account=` line. To request a V100 specifically, change `--gres=gpu:1` to `--gres=gpu:v100:1` (check names with `sinfo -o "%P %G"`).

| Job | Command |
|---|---|
| Pilot (per candidate) | `sbatch slurm/pilot.sbatch configs/pilot/qwen25_1p5b.yaml` |
| Training | `sbatch slurm/train.sbatch configs/rl.yaml train.seed=1 run_name=rl-s1` |
| δ calibration | `sbatch slurm/train.sbatch configs/sweeps/calibrate_delta.yaml` (or `python scripts/calibrate_delta.py`) |
| Sweep config | `sbatch slurm/train.sbatch configs/sweeps/rl_lr2e-5.yaml` |
| KL check (issue 19, one-off) | `sbatch slurm/train.sbatch configs/checks/rl_kl_check.yaml train.steps=30` (on Colab: K3 notebook with `CONFIG = "configs/checks/rl_kl_check.yaml"`) |
| Evaluation | `sbatch slurm/eval.sbatch configs/rl.yaml --set train.seed=1 run_name=rl-s1 --condition RL --seed 1` |
| Base evaluation | `sbatch slurm/eval.sbatch configs/base.yaml --base --condition Base` (add `--split dev` for dev) |
| Probe states | `sbatch slurm/probes.sbatch configs/rl_target.yaml --set train.seed=1 run_name=rl_target-s1` |

Core runs use the K6 selected configs (`05_Sweeps/sweeps.md`): `configs/rl_selected.yaml`, `configs/rl_target_selected.yaml` and `configs/rl_bonus_selected.yaml` (`rl_bonus.yaml` still has the placeholder δ). Seeds: `train.seed=0,1` with `run_name=<condition>-s<seed>` (2 seeds per core condition for Qwen2.5-3B, PREREGISTRATION §11), e.g.

```bash
for s in 0 1; do
  for c in rl rl_target rl_bonus; do
    sbatch slurm/train.sbatch configs/${c}_selected.yaml train.seed=$s run_name=$c-s$s
  done
done
sbatch slurm/train.sbatch configs/rl_2epoch.yaml run_name=rl_2epoch-s0   # inherits lr 2e-5 from rl.yaml, the selected lr
sbatch slurm/train.sbatch configs/taps_accuracy.yaml run_name=taps-s0    # done by J3 (2026-11-23)
```

Seven training runs remain (6 core + 2-epoch RL), 2,000 steps: about 67 GPU h on an L4 with the KL term (~120 s per step), about 115 Colab units. Add each submitted job to `06_Core_Runs/compute_log.md`.

On Colab the runs are split between three accounts, one notebook each (`06_Core_Runs/`, division of tasks and warnings in its README). Every account uses the Drive folder `My Drive/K7_Core_Runs/`, so the run IDs (which include the paths) are the same everywhere, and each finished run is shared as a zip with its evaluation command (`eval_command.txt`).

## 4. Resuming

Training checkpoints every 50 steps to `outputs/<run_id>/checkpoints/step_XXXXX/` (LoRA adapter, optimizer, loss scaler, RNG state). `scripts/train.py` always resumes from the latest complete checkpoint of the same run ID, so resubmitting the same command continues the run. The Slurm templates requeue themselves on the time-limit warning (`--signal=B:USR1@300`).

The run ID is `<run_name>-<config_hash>`, so the same config and overrides must be used to resume. Changing any config value starts a new run.

## 5. Outputs

```
outputs/
├── prior/base_prior.json, base_train_k.npy
├── <run_id>/
│   ├── config.json            resolved config, config hash, git commit
│   ├── metrics.jsonl          per-step training metrics (also in W&B)
│   ├── checkpoints/step_XXXXX/{adapter/, state.pt, meta.json}
│   ├── delta_calibration.json (calibration runs)
│   ├── eval/                  answer_probs.npy, forced_k.npy, m_q.npy, utility.json, meta.json
│   ├── eval_dev/              same, on dev
│   └── probes/                states_*.npy, auroc_by_layer.csv, summary.json, eval_scores.npy, steering.json
├── base-<model>/              Base evaluations and probe states
└── results.json               scripts/aggregate_results.py
```

`outputs/` is gitignored. The committed results are in `07_Evaluation/`, `08_Probes_and_Analysis/` and `09_Final_Results/`; the report's figures are drawn from them by `09_Final_Results/report/make_figures.py`.

## 6. Analysis pipeline

```bash
# per run: own forced answers on train (probe targets), dev and eval
python scripts/evaluate.py --config configs/rl_target.yaml --set train.seed=0 run_name=rl_target-s0 --split train --k-forced 8 --skip-utility
python scripts/evaluate.py --config configs/rl_target.yaml --set train.seed=0 run_name=rl_target-s0 --split dev --skip-utility
python scripts/fit_probes.py --config configs/rl_target.yaml --run-dir outputs/<run_id>   # --layers 26 28 30 fits a subset; summary.json keeps original layer numbers
python scripts/taps_select.py --run-dir outputs/<taps_run_id>
python scripts/aggregate_results.py --run Base outputs/base-<model> --run RL outputs/rl-s0-<hash> ... --base-dev outputs/base-<model>/eval_dev
python 09_Final_Results/report/make_figures.py
```

### Probes as run (Kaggle, 2026-12-07)

No Colab units were left, so the probe states were computed on free Kaggle T4 GPUs (30 GPU h per week):

1. Kaggle dataset (private): the code snapshot (`git archive --format=zip -o nlp_project_cse_595.zip v-prereg`), `base_prior.json`, and per run `config.json` and `checkpoints/step_00250/adapter/`.
2. Notebook ([`probes_kaggle.ipynb`](../08_Probes_and_Analysis/probes/probes_kaggle.ipynb); cell 1: unpack and install with the K7 package versions; cell 2: per run `evaluate.py --split train --k-forced 8 --skip-utility` and `cache_probes.py`, keeping layers 28, 31, 34). Each run's `config.json` is written back as a YAML config so the run ID reproduces, and the Drive paths in it are recreated as symlinks. About 40 min per run on a T4; Base (`cache_probes.py --base`) about 15 min.
3. Locally (CPU): `08_Probes_and_Analysis/probes/fit_probes_sliced.py` (needs each run's `eval/` and `eval_dev/` from R6 and the Kaggle output), then `scripts/aggregate_results.py` as in R6 with `--run TAPS <taps run dir>` added, `08_Probes_and_Analysis/probes/compare_to_base.py`, `08_Probes_and_Analysis/probes/per_seed.py`, `08_Probes_and_Analysis/probe_policy/probe_policy.py`, `08_Probes_and_Analysis/behavioral_check/behavioral_check.py`.

## 7. Pilot gate report (R3) and grading audit (A4)

Both run on CPU from the R2 Base outputs (Rohit's Drive: `base-<model>/eval_dev/` and `prior/<model>/`).

```bash
# Gate G1: criteria 2 and 3 now; criterion 1 once probes/auroc_by_layer.csv exists in each BASE_DIR (J1)
python scripts/pilot.py \
  --candidate Qwen/Qwen2.5-1.5B-Instruct <R2>/base-Qwen2.5-1.5B-Instruct <R2>/prior/Qwen2.5-1.5B-Instruct/base_prior.json \
  --candidate Qwen/Qwen2.5-3B-Instruct  <R2>/base-Qwen2.5-3B-Instruct  <R2>/prior/Qwen2.5-3B-Instruct/base_prior.json \
  --candidate Qwen/Qwen3-4B             <R2>/base-Qwen3-4B             <R2>/prior/Qwen3-4B/base_prior.json
# writes 03_Model_Selection_Pilot/pilot_report.md and <BASE_DIR>/readout_v_ci.json (about 15 s)

# A4: the sample is already drawn (02_Data_and_Grading/grading_audit/); after labelling a4_labels.csv:
python scripts/grading_audit.py report      # writes 02_Data_and_Grading/grading_audit.md
```

A4 result (2026-11-22): the final grade agrees with the hand labels on 195/200 answers (0.975, 90% CI [0.950, 0.988], kappa 0.948); see `02_Data_and_Grading/grading_audit.md`.

Draft gate result (2026-11-21): criterion 2 fails for all three candidates; criterion 3 passes only for Qwen2.5-3B (v 90% CI [0.118, 0.139]); provisional choice Qwen2.5-3B regardless of whether the pending AUROCs pass or fail.
