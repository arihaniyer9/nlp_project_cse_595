#!/bin/bash
# short sanity runs on the chosen model (qwen2.5-3b-instruct): 20 steps each, real prior from r2
# order matters: rl_target first (j2), then rl (does the collapse also happen on 3b?), then taps (j3)
# outputs stay on the colab disk (no drive mount needed); summarize_sanity.py prints the numbers
cd /content/nlp_project_cse_595 || exit 1
D=/content/J2
M=Qwen/Qwen2.5-3B-Instruct
PRIOR=/content/r2in/prior/Qwen2.5-3B-Instruct/base_prior.json
mkdir -p $D
for c in rl_target rl taps_accuracy; do
  echo "=== $c $(date)" >> $D/progress.log
  WANDB_MODE=disabled python scripts/train.py --config configs/$c.yaml --set model.name=$M train.steps=20 train.checkpoint_every=10 \
    train.micro_batch=4 generation.gpu_memory_utilization=0.40 train.prior_path=$PRIOR output_root=$D/runs generation.adapter_sync_dir=/content/live_adapters_$c run_name=sanity-$c \
    > $D/sanity_$c.log 2>&1
  echo "=== $c exit $? $(date)" >> $D/progress.log
done
echo "ALL DONE $(date)" >> $D/progress.log
