#!/bin/bash
#SBATCH --job-name=tf-judge
#SBATCH --account=cse595f26_class        # course account: 1 GPU at a time, 4 h max per job
#SBATCH --partition=spgpu                # A40 48 GB (the 'gpu' partition is V100s: too old)
#SBATCH --gpus=1
#SBATCH --time=01:00:00                  # sanity check ~10 min; regrade of one eval dir well under 1 h
#SBATCH --mem=48G                        # CPU RAM: enough to load the 7B judge
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Usage:
#   sbatch slurm/judge.sbatch sanity  --judge-model Qwen/Qwen2.5-7B-Instruct --compare
#   sbatch slurm/judge.sbatch sanity  --judge-model Qwen/Qwen3-4B-Instruct-2507 --compare
#   sbatch slurm/judge.sbatch regrade --eval-dir outputs/base-Qwen2.5-1.5B-Instruct/eval_dev [--judge-model ...]
# Any extra arguments go to scripts/judge_sanity.py (sanity) or scripts/judge.py (regrade).
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
source slurm/env.sh                      # venv + HF_HOME in $HOME (course scratch is full)

nvidia-smi --query-gpu=name,memory.total --format=csv
echo "git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
MODE="${1:?first argument must be 'sanity' or 'regrade'}"; shift
case "$MODE" in
  sanity)  python scripts/judge_sanity.py "$@" ;;
  regrade) python scripts/judge.py "$@" ;;
  *) echo "unknown mode '$MODE' (use 'sanity' or 'regrade')" >&2; exit 2 ;;
esac
