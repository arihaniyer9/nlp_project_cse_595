# Understanding What Changes When Language Models Learn to Follow Confidence Thresholds

CSE 595 course project, Fall 2026.

## Overview

Language models often guess instead of admitting uncertainty. A simple remedy is to state the stakes in the prompt: answer only if more than *t* confident, and otherwise abstain. Under the scoring rule +1 correct, 0 abstain, −t/(1−t) wrong, answering has normalized expected value p_q − t, where p_q is the probability of answering question q correctly. Following *t* therefore requires *knowing* (estimating p_q) and *acting* (comparing that estimate to *t*). Training rewards use the rescaled, bounded version of the rule: 1−t if correct, 0 if abstaining, −t if wrong.

We train one small model to follow *t* in several ways (all LoRA fine-tunes): **RL** (Dr. GRPO on the rescaled scoring rule), **RL+Target** (RL plus a cross-entropy loss on the first-token answer/abstain decision), **RL+Bonus** (the same label delivered as a reward bonus), and **TAPS** (accuracy-only training with a calibrated correctness probe deciding abstention), with the untrained **Base** model as reference and a **Conf** condition as a stretch goal. Each model is examined at three levels: linear probes on hidden states (knowing), a behavioral decision readout and activation steering (acting), and a regret decomposition (overall threshold following), always on thresholds unseen in training. The question is whether training improves knowing, acting, or only the overall tendency to abstain. Hypotheses H1–H4 and every analysis decision are fixed in [PREREGISTRATION.md](PREREGISTRATION.md).

## Quickstart

```bash
# Local (CPU) environment
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Unit tests and lint
pytest
ruff check .

# CPU smoke test: Qwen2.5-0.5B-Instruct, 4 bundled questions, 2 training steps, then evaluation
WANDB_MODE=disabled python scripts/dry_run.py

# Individual entry points also accept --dry-run
python scripts/train.py --dry-run
python scripts/evaluate.py --dry-run --skip-utility
python scripts/make_figures.py --mock --fmt png
```

Environment setup (Slurm cluster or Google Colab Pro) and job submission: [docs/RUNBOOK.md](docs/RUNBOOK.md). Who does what and which task waits on which: [Work_Distribution_and_Dependency.md](Work_Distribution_and_Dependency.md).

## Repository layout

```
├── PREREGISTRATION.md        frozen specification and hypotheses (2026-11-12; deviations listed at the end)
├── Work_Distribution_and_Dependency.md   work per member, task order and dependencies
├── Kushagra_Tasks/           Kushagra's task notebooks (K1, K3–K7), results summaries, notes and change log
├── analysis/                 final_results.json (all conditions incl. TAPS), probes/ (J4), probe_policy/ and behavioral_check/ (exploratory)
├── presentation/             25-slides.pdf (final presented deck), 25-slides.pptx (earlier generated draft)
├── configs/                  base.yaml, one YAML per condition, *_selected.yaml (K6 winners), sweeps/, pilot/, checks/
├── data/splits/              question IDs per split (IDs only)
├── docs/                     DESIGN, TASKS, TIMELINE, CONTRIBUTING, RUNBOOK, CHANGELOG, pilot_report, grading_audit/, meetings/
├── prompts/                  threshold / forced / probe / abstain_option templates, check_tokens.py (see prompts/README.md)
├── scripts/                  CLI entry points (make_splits, train, evaluate, probes, steer, aggregate, figures)
├── slurm/                    train / eval / pilot / probes job templates
├── src/tf/
│   ├── config.py             dataclass configs from YAML, config hash
│   ├── labels.py             beta-binomial prior, posterior mean, label y
│   ├── rewards.py            scoring rule, rescaled reward, bonus
│   ├── data/                 splits, prompt rendering
│   ├── grading/              normalization, alias match, LLM judge, grading audit
│   ├── train/                Dr. GRPO advantages and losses, generation, training loop, delta calibration
│   ├── eval/                 answer probabilities, forced answers, utility, regret, readout + SIMEX, aggregation
│   ├── probes/               hidden-state caching, probe fitting, transfer check
│   ├── steering/             residual-stream hooks and steering experiment
│   ├── stats/                two-level paired bootstrap, H1–H4 decision rules
│   ├── plots/                report figures
│   └── pilot/                Gate G1 criteria, Base readout CI, report
└── tests/                    CPU unit tests (no model downloads)
```

## Results (December 2026)

- All core runs evaluated: `Rohit_Tasks/R6/results.json`; with every condition (incl. TAPS) and probe scores: `analysis/final_results.json`.
- Eval regret: Base 0.141, recalibrated Base 0.140, RL 0.100, RL+Target 0.102, RL 2-epoch 0.087, RL+Bonus 0.065, TAPS 0.051.
- Hypotheses (preregistered rules): H1 not testable, H2 not supported, H3 not supported, H4 not run.
- Knowing vs acting (descriptive): probe AUROC changes little from Base (+0.007 to +0.022) while the readout's v and w roughly double; a probe-readout policy on Base's own hidden states reaches regret 0.050 (`analysis/probes/`, `analysis/probe_policy/`).
- RL+Target abstains with "Unknown", which the token-based metrics count as answering (issue 30, `analysis/behavioral_check/`).

## Team

| Name | GitHub | Areas |
|---|---|---|
| Arihan | [@arihaniyer9](https://github.com/arihaniyer9) | Data splits, prompts, grading audit, figures, presentation and report assembly |
| Kushagra | [@Kush-Mishra-403](https://github.com/Kush-Mishra-403) | Cluster infrastructure, generation, training loop, RL and RL+Bonus, sweeps, run management |
| Jatin | [@Jatin-Shihora](https://github.com/Jatin-Shihora) | RL+Target, TAPS, probes, steering, activation patching (stretch) |
| Rohit | [@ElNino9495](https://github.com/ElNino9495) | LLM judge, pilot analysis, evaluation pipeline, statistics and hypothesis tests, Conf (stretch) |

## Timeline

Presentations: 2026-12-07 and 2026-12-09 (slot to be announced; ready by 2026-12-07). Final report: 2026-12-16. All core training runs are queued by 2026-11-25 (before Thanksgiving).

| Week | Dates | Goal | Exit criterion |
|---|---|---|---|
| 1 | Nov 12–18 | Setup, data, grader, pilot | Gate G1: model chosen, vLLM status known |
| 2 | Nov 19–25 | Training loop, sweeps, launch | Gate G2: all core runs queued |
| 3 | Nov 26–Dec 2 | Runs finish; evaluation and probes | `results.json` and probe tables exist |
| 4 | Dec 3–9 | Hypothesis tests, steering, presentation (Dec 7 / Dec 9) | H1–H3 outcomes with CIs by Dec 5; slides final by Dec 6 |
| 5 | Dec 10–16 | Stretch goals, final report | Report submitted Dec 16 |

Details: [docs/TIMELINE.md](docs/TIMELINE.md). Per-member tasks: [docs/TASKS.md](docs/TASKS.md). Task flow and dependencies: [Work_Distribution_and_Dependency.md](Work_Distribution_and_Dependency.md).

## Documentation

- [PREREGISTRATION.md](PREREGISTRATION.md): frozen specification, hypotheses, decision rules, deviations log
- [docs/DESIGN.md](docs/DESIGN.md): full method specification for implementers
- [docs/TASKS.md](docs/TASKS.md): per-member task checklists with acceptance criteria
- [docs/TIMELINE.md](docs/TIMELINE.md): milestones, gates, fallbacks
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md): branches, reviews, configs, logging rules
- [docs/RUNBOOK.md](docs/RUNBOOK.md): environment, jobs, resuming, outputs, gate report and grading audit
- [docs/CHANGELOG.md](docs/CHANGELOG.md): dated log of every change
- [docs/pilot_report.md](docs/pilot_report.md): Gate G1 report
- [docs/compute_log.md](docs/compute_log.md): one row per training job
- [analysis/](analysis/): final aggregation, probes and exploratory analyses (each folder has a README)
- [docs/grading_audit/](docs/grading_audit/): A4 sample and labelling guide
