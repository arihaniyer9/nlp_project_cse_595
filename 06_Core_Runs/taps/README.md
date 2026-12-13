# TAPS run and selector (Qwen2.5-3B-Instruct)

[Step 6 overview](../README.md)

One TAPS run (seed 0, 250 steps, Colab L4) with an accuracy-only reward, evaluated with the same pipeline as the
other conditions. Run ID `taps-s0-542b583ee00c`, results in
[`results/runs/taps-s0-542b583ee00c/`](results/runs/taps-s0-542b583ee00c/).

## What was run

1. `scripts/train.py --config configs/taps_accuracy.yaml` with `train.micro_batch=4` and
   `generation.gpu_memory_utilization=0.40`, to fit in the L4's 24 GB. Both settings are part of the run ID.
2. `scripts/evaluate.py` on train (K = 8), dev (K = 32) and eval (K = 32), with `--skip-utility`.
3. `scripts/judge.py` to regrade dev and eval with Qwen2.5-7B-Instruct.
4. `scripts/cache_probes.py`, then `scripts/fit_probes.py` on layers 28, 31 and 34.
5. `scripts/taps_select.py` to Platt-calibrate the best-layer probe on dev and abstain whenever the calibrated
   P(correct) is below t.

On Colab, `evaluate.py` needs `VLLM_WORKER_MULTIPROC_METHOD=spawn`; otherwise vLLM fails with
`cannot re-initialize cuda in forked subprocess`.

## Results

| Layer | Dev AUROC | Eval AUROC |
|---|---|---|
| 28 | 0.847 | 0.838 |
| 31 | 0.842 | 0.831 |
| 34 | 0.830 | 0.816 |

- Layer 28 is best. `summary.json` reports `best_layer: 0` because that is the index within the fitted subset.
  The regularization strength is C = 1e-4.
- Forced-answer accuracy of the TAPS model is 0.586 on dev and 0.591 on eval.
- The selector gives a step policy that never answers more at a higher threshold. Mean answer rates on eval at
  t = 0.05, 0.15, …, 0.95: 0.984, 0.906, 0.834, 0.749, 0.672, 0.592, 0.509, 0.392, 0.262, 0.090.
- Eval regret is 0.051, the lowest of all conditions (Step 9).

## Caveats

- Only three layers were fitted. Layer 28, the lowest of them, was best, so a lower layer might do slightly better.
- One seed, as preregistered for TAPS.
- The adapter weights (110 MB) are not in git.
- These probes were fitted with sklearn, not the GPU solver used for the pilot probes.
