# Step 3: model selection pilot

[Project overview](../README.md) | Before: [Step 2, data and grading](../02_Data_and_Grading/) | After: [Step 4, training checks](../04_Training_Checks/)

## Question

Which of Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct and Qwen3-4B is suitable for the study? The preregistered gate
asked for three things on dev questions:

1. a usable correctness probe (AUROC ≥ 0.70),
2. at least 25% of questions with intermediate accuracy (p̂ in [0.2, 0.8]),
3. decisions that respond to the threshold (readout v, 90% CI above 0).

## Code and results

| File or folder | What it holds |
|---|---|
| [`pilot_report.md`](pilot_report.md) | The gate report: all three criteria per model, the chosen model and the reasoning |
| [`pilot_probes/`](pilot_probes/) | Probes on every layer of each candidate. Colab notebook, the GPU L-BFGS solver (`fit_probes_gpu.py`, same objective as sklearn), and per-layer dev AUROC in `results/<model>/auroc_by_layer.csv` |
| [`base_evaluation/`](base_evaluation/) | Notebook and results for the untrained Qwen2.5-3B on dev and eval: regret, readout and utility (`results_base_dev.json`, `results_base_eval.json`) |

Gate code: [`../scripts/pilot.py`](../scripts/pilot.py) and [`../src/tf/pilot/`](../src/tf/pilot/).

## Result

| Model | Best probe AUROC | p̂ in [0.2, 0.8] | v (90% CI) | Passed |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 0.833 | 0.244 | [−0.099, −0.088] | 1 |
| **Qwen2.5-3B-Instruct** | 0.833 | 0.193 | [0.118, 0.139] | 1 and 3 |
| Qwen3-4B | 0.843 | 0.133 | [−0.088, −0.069] | 1 |

No model passed all three criteria. Qwen2.5-3B-Instruct came closest and was the only one whose decisions moved
with the threshold, so we chose it. Its best probe layer was 31, which is why later probes use layers 28, 31 and 34.
