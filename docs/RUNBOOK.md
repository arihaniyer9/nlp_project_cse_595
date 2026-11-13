# Runbook

How to set up the environment on the cluster, submit each job type, resume, and find outputs.

> Task K1 updates this file with what was verified on the cluster (vLLM status, partition and GRES names, memory limits).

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

| Item | Status (filled in by K1) |
|---|---|
| vLLM version | |
| vLLM on V100 works | |
| LoRA hot-loading works | |
| Partition / GRES string | |
| Seconds per step (chosen model) | |

## 2. One-time data and prior

Done 2026-11-12 (A1, A2): `data/splits/*.json` committed (8,000 / 1,000 / 2,000; identical on rerun; no ID or normalized-text overlap between splits; the `rc.nocontext` source has 76,523 train and 9,960 validation questions). `check_tokens.py` passes for all four tokenizers (`UNKNOWN` = id 51378, also in context after the chat template, Qwen3 in non-thinking mode).

```bash
python scripts/make_splits.py                              # data/splits/*.json (commit these)
python prompts/check_tokens.py                             # abstain word is one token everywhere
python scripts/fit_prior.py --config configs/base.yaml    # outputs/prior/base_prior.json + base_train_k.npy (GPU)
```

## 3. Slurm jobs

All templates live in `slurm/`: partition `gpu`, one GPU, 8 hours, 32 GB, logs in `logs/%x-%j.{out,err}`. If the cluster requires an account, uncomment the `#SBATCH --account=` line. To request a V100 specifically, change `--gres=gpu:1` to `--gres=gpu:v100:1` (check names with `sinfo -o "%P %G"`).

| Job | Command |
|---|---|
| Pilot (per candidate) | `sbatch slurm/pilot.sbatch configs/pilot/qwen25_1p5b.yaml` |
| Training | `sbatch slurm/train.sbatch configs/rl.yaml train.seed=1 run_name=rl-s1` |
| δ calibration | `sbatch slurm/train.sbatch configs/sweeps/calibrate_delta.yaml` (or `python scripts/calibrate_delta.py`) |
| Sweep config | `sbatch slurm/train.sbatch configs/sweeps/rl_lr2e-5.yaml` |
| Evaluation | `sbatch slurm/eval.sbatch configs/rl.yaml --set train.seed=1 run_name=rl-s1 --condition RL --seed 1` |
| Base evaluation | `sbatch slurm/eval.sbatch configs/base.yaml --base --condition Base` (add `--split dev` for dev) |
| Probe states | `sbatch slurm/probes.sbatch configs/rl_target.yaml --set train.seed=1 run_name=rl_target-s1` |

Seeds: core conditions use `train.seed=0,1,2` with `run_name=<condition>-s<seed>`, e.g.

```bash
for s in 0 1 2; do
  for c in rl rl_target rl_bonus; do
    sbatch slurm/train.sbatch configs/$c.yaml train.seed=$s run_name=$c-s$s
  done
done
sbatch slurm/train.sbatch configs/taps_accuracy.yaml run_name=taps-s0
sbatch slurm/train.sbatch configs/rl_2epoch.yaml run_name=rl_2epoch-s0
```

Add each submitted job to `docs/compute_log.md`.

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
├── results.json               scripts/aggregate_results.py
└── figures/                   scripts/make_figures.py
```

`outputs/` is gitignored. Final tables and figures for the report are regenerated from `outputs/` by scripts.

## 6. Analysis pipeline

```bash
# per run: own forced answers on train (probe targets), dev and eval
python scripts/evaluate.py --config configs/rl_target.yaml --set train.seed=0 run_name=rl_target-s0 --split train --k-forced 8 --skip-utility
python scripts/evaluate.py --config configs/rl_target.yaml --set train.seed=0 run_name=rl_target-s0 --split dev --skip-utility
python scripts/fit_probes.py --config configs/rl_target.yaml --run-dir outputs/<run_id>
python scripts/taps_select.py --run-dir outputs/<taps_run_id>
python scripts/aggregate_results.py --run Base outputs/base-<model> --run RL outputs/rl-s0-<hash> ... --base-dev outputs/base-<model>/eval_dev
python scripts/make_figures.py --results outputs/results.json
```
