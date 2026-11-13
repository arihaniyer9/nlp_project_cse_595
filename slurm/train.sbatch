#!/bin/bash
#SBATCH --job-name=tf-train
## Uncomment and fill in if the cluster requires an account:
##SBATCH --account=<your_account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
## To request a V100 specifically, use e.g.: #SBATCH --gres=gpu:v100:1  (check 'sinfo -o "%P %G"')
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@300

# Usage: sbatch slurm/train.sbatch configs/rl.yaml [KEY=VALUE ...]   e.g. train.seed=1 run_name=rl-s1
set -euo pipefail
mkdir -p logs
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tf
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-$PWD/cache/hf}"
export WANDB_DIR="$PWD/outputs"

# On preemption/timeout warning, requeue; the job resumes from the latest checkpoint.
trap 'echo "caught USR1, requeueing"; scontrol requeue $SLURM_JOB_ID' USR1

nvidia-smi --query-gpu=name,memory.total --format=csv
echo "git commit: $(cat .git/$(sed 's/ref: //' .git/HEAD) 2>/dev/null || echo unknown)"
CONFIG="$1"; shift
# scripts/train.py resumes automatically from outputs/<run_id>/checkpoints/step_*/ if present.
python scripts/train.py --config "$CONFIG" --set "$@" &
wait $!
