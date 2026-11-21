# Contributing

## Branches and pull requests

- Branch naming: `<name>/<short-topic>`, e.g. `arihan/splits`, `kushagra/train-loop`, `jatin/rl-target-loss`, `rohit/judge`.
- One PR per task. Reference the issue in the PR description (`Closes #N`).
- Every PR needs at least one approving review from another member before merge.
- `pytest` and `ruff check .` must pass (enforced by CI on every push and PR).
- Optional: `pre-commit install` runs ruff on every commit.

## Documentation and change log

- Every change updates the docs it affects in the same commit: TASKS status (via `scripts/github/tasks_data.py`), DESIGN for method changes, RUNBOOK for new commands or outputs, README for new files, TIMELINE when dates move, and the issue list in `Kushagra_Tasks/Issues_in_Repo.md` when an issue is found or fixed.
- Every change gets a dated entry in `docs/CHANGELOG.md` (who, what, why, where).
- Any change to data, prompts, grading, training, or analysis decisions also gets a dated row in the Deviations table of PREREGISTRATION.md.

## Configs

- Configs live in `configs/`. Values come from PREREGISTRATION.md.
- A config is never edited after a run using it has started. To change a value, copy the file to a new name and edit the copy. Small one-off changes can be passed with `--set key=value`, which changes the config hash and therefore the run ID.
- Sweep winners and the calibrated δ are recorded by adding new config files, not by editing existing ones.

## Logging and results

- Every run logs its resolved config, config hash, and git commit to Weights & Biases (project `threshold-following`) and to `outputs/<run_id>/config.json`.
- Run IDs have the form `<run_name>-<config_hash>`.
- Results are never edited by hand. Every number in `outputs/results.json`, tables, and figures is produced by scripts in `scripts/`.
- Never commit secrets, tokens, data files, checkpoints, or cached activations. `.gitignore` covers `outputs/`, `checkpoints/`, `cache/`, `data/raw/`, `wandb/`, `logs/`, `*.pt`, `*.safetensors`, `*.npy`, `.env`. Only split ID files under `data/splits/` are committed.

## Code

- Python 3.11, type hints and docstrings on public functions.
- Unit tests run on CPU without model downloads. GPU-only code paths are marked `# TODO(gpu):` until verified on the cluster and must keep a `--dry-run` path.
- Changes to `src/tf/stats/` after the `v-prereg` tag require a Deviations entry in PREREGISTRATION.md.

## Meetings

Weekly sync on Sundays (30 minutes). Notes go in `docs/meetings/YYYY-MM-DD.md` using `docs/meetings/TEMPLATE.md`.
