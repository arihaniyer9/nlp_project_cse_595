# Understanding What Changes When Language Models Learn to Follow Confidence Thresholds

CSE 595 (Natural Language Processing), University of Michigan, Fall 2026. Team 25.

**Team:** Arihan Iyer, Rohit Puthucode, Kushagra Mishra, Jatin Shihora

| Final report | Slides | Proposal | Final results |
|---|---|---|---|
| [Final_Report.pdf](Final_Report.pdf) | [Slides.pdf](Slides.pdf) | [Proposal.pdf](01_Proposal/Proposal.pdf) | [09_Final_Results/](09_Final_Results/) |

The folders are numbered in the order the project happened. Read them from 01 to 09 to follow it from the
proposal to the final results. Every numbered folder has a README with its question, its code and its results.

## The problem

Language models often guess when they should admit they do not know. A simple fix is to state the stakes in the
prompt: answer only if you are more than *t* confident, and otherwise reply `UNKNOWN`. With +1 for a correct
answer, 0 for abstaining and −t/(1−t) for a wrong one, the best policy answers exactly when the chance of being
right is above *t*.

Following *t* takes two abilities: **knowing** how likely an answer is to be correct, and **acting** on that
estimate. Training a model on this task makes it follow *t* better, but a single score cannot say what changed.

**Our question:** when Qwen2.5-3B-Instruct is trained to follow a stated confidence threshold, does it get better
at knowing, at acting, or does it only change how often it abstains?

## The project step by step

| Step | Folder | What we asked | What we found |
|---|---|---|---|
| 1 | [`01_Proposal/`](01_Proposal/) | | The plan and four preregistered hypotheses, frozen in [PREREGISTRATION.md](PREREGISTRATION.md) before any core run |
| 2 | [`02_Data_and_Grading/`](02_Data_and_Grading/) | Can we grade free-text answers reliably? | Alias match plus an LLM judge agrees with human labels on 97.5% of 200 answers |
| 3 | [`03_Model_Selection_Pilot/`](03_Model_Selection_Pilot/) | Which model suits the study? | Qwen2.5-3B-Instruct, the only candidate whose decisions moved with the threshold |
| 4 | [`04_Training_Checks/`](04_Training_Checks/) | Does RL train stably when abstaining is an option? | **No.** Plain RL collapses to always abstaining within 20 steps. A KL term toward the untrained model prevents it |
| 5 | [`05_Sweeps/`](05_Sweeps/) | Which learning rate and loss weight? | Learning rate 2e-5 and λ = 0.3, by dev regret |
| 6 | [`06_Core_Runs/`](06_Core_Runs/) | | Seven training runs (three conditions × two seeds, plus a two-epoch run) and one TAPS run, about 68 GPU hours |
| 7 | [`07_Evaluation/`](07_Evaluation/) | How well does each model follow unseen thresholds? | Training lowers regret from 0.141 to 0.065–0.102. RL+Target does not beat RL, so the main hypothesis test could not run |
| 8 | [`08_Probes_and_Analysis/`](08_Probes_and_Analysis/) | Did knowing change, or acting? | **Acting.** Probe AUROC rises by at most 0.022, while the decisions become about twice as sensitive to *t* and to the model's own accuracy. RL+Target abstained with "Unknown" instead of `UNKNOWN` |
| 9 | [`09_Final_Results/`](09_Final_Results/) | | The final numbers, figures, report and slides |

Older documents (the preregistration, [docs/](docs/) and the notebooks) refer to work by task code:

| Codes | Folder |
|---|---|
| A1 (splits), A4 (grading audit), K1 (environment), R1 (judge), R2 (forced answers and prior) | [`02_Data_and_Grading/`](02_Data_and_Grading/) |
| J1 (pilot probes), R3 (gate report), R4 (Base evaluation), K4 (step time) | [`03_Model_Selection_Pilot/`](03_Model_Selection_Pilot/), [`04_Training_Checks/step_time/`](04_Training_Checks/step_time/) |
| K3 (training loop, KL check), J2 (RL+Target sanity runs), K5 (δ calibration) | [`04_Training_Checks/`](04_Training_Checks/) |
| K6 (sweeps) | [`05_Sweeps/`](05_Sweeps/) |
| K7 (core runs), K8 (compute log), J3 (TAPS) | [`06_Core_Runs/`](06_Core_Runs/) |
| R6 (evaluation) | [`07_Evaluation/`](07_Evaluation/) |
| J4 (probes) and the exploratory analyses | [`08_Probes_and_Analysis/`](08_Probes_and_Analysis/) |

## The conditions

All trained conditions are LoRA adapters on Qwen2.5-3B-Instruct, trained on TriviaQA with thresholds
t ∈ {0.2, 0.4, 0.6, 0.8} and evaluated on ten other thresholds (0.05, 0.15, …, 0.95).

- **RL:** Dr. GRPO on the threshold reward (1−t if correct, −t if wrong, 0 for abstaining), with a KL term.
- **RL+Target:** RL plus a cross-entropy loss that pushes the first-token decision toward the correct
  answer-or-abstain label.
- **RL+Bonus:** RL plus the same label as a reward bonus.
- **TAPS** (reference): accuracy-only training; a calibrated correctness probe on the hidden states decides when to
  abstain.

## Final results

**Every trained model follows the threshold better than the untrained one. RL+Bonus is the best trained model.**

![Regret per condition](09_Final_Results/figures/Figure_1_Regret.png)

**What the hidden states encode barely changes, but how the model acts on it does.**

![Knowing versus acting](09_Final_Results/figures/Figure_2_Knowing_vs_Acting.png)

| Condition | Seeds | Regret [90% CI] | Probe AUROC | v (threshold) | w (own accuracy) |
|---|---|---|---|---|---|
| Untrained (Base) | | 0.141 [0.135, 0.147] | 0.820 | 0.13 | 0.18 |
| Base, recalibrated | | 0.140 [0.135, 0.145] | | | |
| RL | 2 | 0.100 [0.093, 0.108] | 0.827 | 0.28 | 0.30 |
| RL+Target | 2 | 0.102 [0.100, 0.105] | 0.842 | 0.28 | 0.32 |
| RL+Bonus | 2 | 0.065 [0.060, 0.070] | 0.838 | 0.44 | 0.44 |
| RL, 2 epochs | 1 | 0.087 [0.082, 0.091] | | 0.40 | 0.33 |
| TAPS (reference) | 1 | 0.051 [0.049, 0.054] | 0.838 | | |

Regret is the score lost against the ideal policy (0 is perfect). Probe AUROC measures how well a linear probe on
the hidden states predicts correctness (knowing). v and w are the decision's sensitivity to the threshold and to
the model's own accuracy (acting). All intervals are 90% intervals from a paired bootstrap over seeds and questions.

**Preregistered hypotheses:** H1 (knowing versus acting) not testable, because its precondition (RL+Target beats
RL) failed. H2 and H3 not supported. H4 not run.

## What we learned

- Training mainly changes how the model acts on what it already knows. A calibrated probe on the untrained model's
  own hidden states makes better decisions (regret 0.050) than any trained model.
- Abstention must be defined once. Our reward accepted any spelling of the abstain word, but the RL+Target loss and
  the metric used only the exact `UNKNOWN` token, and the model learned to abstain with "Unknown".
- With abstention as an action, plain RL collapses to always abstaining; a KL term from the start prevents it.
- One epoch undertrains plain RL: a second epoch lowered regret from 0.100 to 0.087.
- RL+Bonus's bonus was about 60 times the task reward, so its advantage may come from a stronger signal rather than
  from delivering the label as a reward.

## Where the code is

The shared code is one Python package used by every step.

| Folder | What it holds |
|---|---|
| [`src/tf/`](src/tf/) | The package: data and prompts, grading, rewards, training (Dr. GRPO, losses, vLLM generation), evaluation (regret, readout with SIMEX), probes, statistics (bootstrap, hypothesis rules), pilot gate, steering |
| [`scripts/`](scripts/) | Command-line entry points: `make_splits`, `train`, `evaluate`, `judge`, `fit_prior`, `cache_probes`, `fit_probes`, `taps_select`, `aggregate_results`, `pilot`, `grading_audit` |
| [`configs/`](configs/) | One YAML per condition, the selected configurations and the sweep configurations |
| [`prompts/`](prompts/) | The prompt templates and the abstain-token check |
| [`data/splits/`](data/splits/) | Question IDs of the train, dev and eval splits |
| [`tests/`](tests/) | CPU unit tests, run by CI on every push |
| [`slurm/`](slurm/) | Job templates for a Slurm cluster (the reported runs used Colab instead) |
| [`docs/`](docs/) | [DESIGN.md](docs/DESIGN.md) (full method), [RUNBOOK.md](docs/RUNBOOK.md) (environment and commands), [CHANGELOG.md](docs/CHANGELOG.md) (dated log of the project) |

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Unit tests and lint (CPU)
pytest
ruff check .

# CPU smoke test: Qwen2.5-0.5B-Instruct, 4 questions, 2 training steps, then evaluation
WANDB_MODE=disabled python scripts/dry_run.py

# Redraw every figure from the committed results (CPU, seconds)
python 09_Final_Results/report/make_figures.py
```

Training and evaluation need a GPU with 24 GB or more (we used NVIDIA L4s on Google Colab). For example:

```bash
python scripts/train.py --config configs/rl_selected.yaml --set train.seed=0
```

[docs/RUNBOOK.md](docs/RUNBOOK.md) has every command, and each step's README says how its notebooks were run.
The notebooks are the Colab and Kaggle notebooks we ran. They install the code from a snapshot of the tagged commit
(`git archive --format=zip -o nlp_project_cse_595.zip v-prereg`) and save to Google Drive, so set the paths in
their first cells before running them.

## Data, models and hardware

- **Data:** TriviaQA without context (`rc.nocontext`). 8,000 training, 1,000 dev and 2,000 evaluation questions,
  with no question in two splits.
- **Models:** `Qwen/Qwen2.5-3B-Instruct` (trained), `Qwen/Qwen2.5-7B-Instruct` (LLM judge). The pilot also tried
  Qwen2.5-1.5B-Instruct and Qwen3-4B.
- **Hardware:** NVIDIA L4 (24 GB) on Google Colab for training and evaluation; NVIDIA T4 on Kaggle for the probe
  hidden states.

## Limits

- One model, one dataset, short answers. Two seeds per condition and one for TAPS.
- Probes were fitted on three layers (28, 31, 34), and a probe shows that information is decodable, not that the
  model uses it. The planned steering experiment was not run.
- The probe-decision results use labelled dev questions for calibration and are upper bounds.
- The supervised-loss condition was affected by the "Unknown" loophole, so it is not a clean test of supervision.

## References

- Kalai et al. Why Language Models Hallucinate. 2025.
- Zhang et al. Strong yet Controllable LLM Abstention without Learning to Abstain (TAPS). 2026.
- Kumaran et al. Causal Evidence that Language Models Use Confidence to Drive Behaviour. Nature Machine Intelligence, 2026.
- Liu et al. Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). 2025.
- Joshi et al. TriviaQA. ACL 2017.

The full list is in the [report](Final_Report.pdf).
