#!/bin/bash
#SBATCH --job-name=tf-pilot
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

# Usage: sbatch slurm/pilot.sbatch configs/pilot/qwen25_1p5b.yaml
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
CONFIG="$1"
# Base evaluation on dev (forced answers K=32, answer probabilities), probe states, and a timed 5-step training run.
python scripts/evaluate.py --config "$CONFIG" --base --split dev --skip-utility
python scripts/cache_probes.py --config "$CONFIG" --base --splits train dev
python scripts/train.py --config "$CONFIG" --set run_name=pilot-steptime train.steps=5 train.checkpoint_every=1000 &
wait $!
