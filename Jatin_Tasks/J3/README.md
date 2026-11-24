# j3: taps run and selector (qwen2.5-3b-instruct)

i ran TAPS once (seed 0, 250 steps) using an accuracy-only reward on a colab L4. The resulting model was then evaluated using the same pipeline as the other conditions.

Run ID: `taps-s0-542b583ee00c`\
Results: `results/runs/taps-s0-542b583ee00c/`

## what was run

1. `scripts/train.py --config configs/taps_accuracy.yaml` with `train.micro_batch=4` and `generation.gpu_memory_utilization=0.40` to fit within the 24 GB GPU memory limit. Both settings are included in the run ID.
2. `scripts/evaluate.py` on train (k=8), dev (k=32), and eval (k=32), using `--skip-utility`.
3. `scripts/judge.py` to regrade dev and eval using qwen2.5-7b-instruct as the judge.
4. `scripts/cache_probes.py`, followed by `scripts/fit_probes.py` on layers 28, 31, and 34 only. We did not fit probes on all layers.
5. `scripts/taps_select.py` to Platt-calibrate the best-layer probe on dev and abstain whenever calibrated p(correct) is below the threshold t.

On colab, `VLLM_WORKER_MULTIPROC_METHOD=spawn` is required for `evaluate.py`. Without it, vLLM will fail with `cannot re-initialize cuda in forked subprocess`. just a note to teammates, if you are reading or my teammates claudes check this one, so u dont run into issue and waste their time.

## results

| Layer | Dev AUROC | Eval AUROC |
| ----- | --------- | ---------- |
| 28    | 0.847     | 0.838      |
| 31    | 0.842     | 0.831      |
| 34    | 0.830     | 0.816      |

- Layer 28 performs best among the three fitted layers. `summary.json` reports `best_layer: 0` because this is the index within the fitted subset. The regularization parameter is `c = 1e-4`.
- Forced-answer accuracy for the TAPS model, using its own samples with alias + judge evaluation, is 0.586 on dev and 0.591 on eval.
- The selector produces a nonincreasing step policy. The mean answer rates on eval across the ten thresholds (`t = 0.05, 0.15, ..., 0.95`) are:

  `0.984, 0.906, 0.834, 0.749, 0.672, 0.592, 0.509, 0.392, 0.262, 0.090`

## caveats

- I only fitted three layers. Layer 28 performed best, and since it is the lowest layer i tested, a layer below 28 might perform slightly better but dont think so it will give extremely big upgrades but still good enough optimization i suppose.
- This was a single-seed run, as preregistered for TAPS.
- The trained adapter weights (110 MB) are not tracked in git. I have the local copy at my `results/taps_adapter_step250.zip`.
- The probes were fitted using sklearn rather than the GPU solver used for the pilot probes.
