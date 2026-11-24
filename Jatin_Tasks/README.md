This README lists where the results, data, code, and backups for each task are stored.

## J1: Pilot Probes (Gate G1, Criterion 1)

- **Report:** `docs/pilot_report.md` contains the Criterion 1 results table and details on how the probes were fitted.
- **Per-layer dev AUROC:** One CSV per model, located at `Jatin_Tasks/J1/results/<model>/auroc_by_layer.csv`.
- **Code:** All J1 code is under `Jatin_Tasks/J1/`, including `run_j1.py`, the notebook, `fit_probes_gpu.py`, and `finalize_j1.py`.
- **Cached hidden states (3.6 GB):** Stored at `Jatin_Tasks/J1/results/<model>/states_probe_{train,dev}.npy`. These files are float16 arrays with shape `(questions, layers, hidden)`, containing 8,000 training samples and 1,000 dev samples. They are used as input for fitting the probes. The `*.npy` files are gitignored.
- **Other results:** You will see each model folder have a `summary.json`. The `Qwen2.5-1.5B-Instruct/` folder includes `validation_layer15.json`, which was used to compare the GPU solver against sklearn.

## J2: RL + Target Loss and Sanity Runs

- **Results and summary:** `Jatin_Tasks/J2/README.md` contains the results table.
- **Run data:** Available under `Jatin_Tasks/J2/results/`. This includes `runs/*/metrics.jsonl`, `samples.jsonl`, `config.json`, logs, and `summary.txt`.
- **Loss test:** `tests/test_losses_torch.py::test_target_bce_on_fixed_logits`.

## J3: TAPS

- **Results:** `Jatin_Tasks/J3/README.md` contains the results.
- **Run data:** The main run is stored at `Jatin_Tasks/J3/results/runs/taps-s0-542b583ee00c/`.
  - **Tracked in Git:** `config.json`, `metrics.jsonl`, `probes/auroc_by_layer.csv`, `probes/summary.json`, evaluation `meta.json` files, and logs.
- **Tests:** `tests/test_taps.py`.
