"""Single source of truth for milestones, labels, and tasks (docs/TASKS.md and GitHub issues are generated from this)."""

from __future__ import annotations

REPO = "arihaniyer9/nlp_project_cse_595"

MEMBERS = {
    "arihan": {"name": "Arihan", "gh": "arihaniyer9"},
    "kushagra": {"name": "Kushagra", "gh": "Kush-Mishra-403"},
    "jatin": {"name": "Jatin", "gh": "Jatin-Shihora"},
    "rohit": {"name": "Rohit", "gh": "ElNino9495"},
}

LABELS = {
    "owner:arihan": ("1d76db", "Owner: Arihan"),
    "owner:kushagra": ("0e8a16", "Owner: Kushagra"),
    "owner:jatin": ("d93f0b", "Owner: Jatin"),
    "owner:rohit": ("5319e7", "Owner: Rohit"),
    "area:data": ("c5def5", "Data, splits, prompts, grading"),
    "area:training": ("bfd4f2", "Training loop and runs"),
    "area:eval": ("d4c5f9", "Evaluation pipeline"),
    "area:probes": ("f9d0c4", "Probes and steering"),
    "area:analysis": ("fef2c0", "Statistics, hypotheses, figures"),
    "area:report": ("e6e6e6", "Presentation and report"),
    "stretch": ("ededed", "Stretch goal"),
    "gate": ("b60205", "Go/no-go gate"),
}

MILESTONES = [
    ("M0", "M0 Setup & data", "2026-11-15"),
    ("M1", "M1 Pilot & model choice (Gate G1)", "2026-11-18"),
    ("M2", "M2 Training loop ready", "2026-11-21"),
    ("M3", "M3 Sweeps done, core runs queued (Gate G2)", "2026-11-25"),
    ("M4", "M4 Runs evaluated, probes done", "2026-12-02"),
    ("M5", "M5 Hypothesis tests & presentation ready", "2026-12-06"),
    ("M6", "M6 Stretch goals & final report", "2026-12-16"),
]

# Each task: id, owner key (or "all"), title, dates (display), due (ISO), milestone, labels, description, acceptance (list), depends (task ids)
TASKS = [
    # ---------------------------------------------------------------- Arihan
    dict(id="A1", owner="arihan", title="Build data splits (8k/1k/2k, seed 595, dedup) and save IDs", dates="Nov 13–14", due="2026-11-14", ms="M0",
         labels=["area:data"], desc="Run `scripts/make_splits.py` on TriviaQA `rc.nocontext` and commit `data/splits/{train,dev,eval}.json` (IDs only).",
         acc=["`scripts/make_splits.py` reproduces identical IDs on a second run", "Split counts (8,000 / 1,000 / 2,000) and disjointness checked by a test", "Split JSON files committed; no raw data committed"], deps=[], done=True),
    dict(id="A2", owner="arihan", title="Write the three prompt templates and the abstain-token check", dates="Nov 13–15", due="2026-11-15", ms="M0",
         labels=["area:data"], desc="Finalize `prompts/threshold.txt`, `prompts/forced.txt`, `prompts/probe.txt` and run `prompts/check_tokens.py`.",
         acc=["`check_tokens.py` passes for all three candidate tokenizers", "Templates reviewed by Kushagra (PR approval)"], deps=[], done=True, status="Reviewed by Kushagra 2026-11-19 (three changes, recorded as Deviations); four templates incl. abstain_option"),
    dict(id="A3", owner="arihan", title="Alias-match grader with unit tests", dates="Nov 14–15", due="2026-11-15", ms="M0",
         labels=["area:data"], desc="Review and extend `tf.grading.normalize` / `tf.grading.alias` and `tests/test_grading.py`.",
         acc=["Tests cover articles, punctuation, numerals, and aliases", "`pytest` passes in CI"], deps=[], done=True),
    dict(id="A4", owner="arihan", title="200-item hand-label audit of the grader and judge", dates="Nov 17–20", due="2026-11-20", ms="M2",
         labels=["area:eval"], desc="Sample 200 forced answers from Base on dev, hand-label correctness, and compute agreement with the alias grader and the judge.",
         acc=["`docs/grading_audit.md` with agreement rates (alias, judge, alias+judge) and the sampling procedure", "Disagreement examples listed"], deps=["R1"], done=True, status="2026-11-22: 200 answers hand-labelled; agreement 0.975 [0.950, 0.988], kappa 0.948 (docs/grading_audit.md)"),
    dict(id="A5", owner="all", title="Figures module on mock and real results", dates="Nov 23–Dec 1", due="2026-12-01", ms="M4",
         labels=["area:analysis"], desc="Finalize `tf.plots.figures`: answer-rate vs t curves, regret bars with CIs, AUROC by layer, v/w forest plot, steering.",
         acc=["All figures render from the mock fixture", "All figures render from `outputs/results.json` once available"], deps=[], status="2026-12-07: presentation figures made with matplotlib from the results (regret with CIs, token vs sampled answer rate); report figures to come"),
    dict(id="A6", owner="all", title="Presentation slides from final figures and hypothesis outcomes", dates="Dec 2–6", due="2026-12-06", ms="M5",
         labels=["area:report"], desc="Build the presentation for 2026-12-07 / 2026-12-09.",
         acc=["Draft by Dec 4", "Team dry run Dec 5", "Final by Dec 6"], deps=["A5", "R7"],
         status="2026-12-09: final deck `presentation/25-slides.pdf` (team edit of the generated draft `presentation/25-slides.pptx`); numbers from `Rohit_Tasks/R6/results.json` and `analysis/`", done=True),
    dict(id="A7", owner="all", title="Final report: LaTeX setup, related work, figure integration, formatting", dates="Dec 9–16", due="2026-12-16", ms="M6",
         labels=["area:report"], desc="ACL template, bibliography, related work, figure and table integration, final formatting.",
         acc=["Report compiles", "All figures and tables generated from `outputs/`"], deps=["A6"]),
    # ---------------------------------------------------------------- Kushagra
    dict(id="K1", owner="kushagra", title="Cluster environment, W&B project, vLLM on V100, LoRA hot-loading test", dates="Nov 12–14", due="2026-11-14", ms="M0",
         labels=["area:training"], desc="Create the conda environment, the W&B project, and verify vLLM generation and LoRA hot-loading on a V100.",
         acc=["`docs/RUNBOOK.md` updated with what works", "vLLM vs HF fallback decided and recorded"], deps=[], done=True),
    dict(id="K2", owner="kushagra", title="Generation wrapper (vLLM + HF fallback)", dates="Nov 13–16", due="2026-11-16", ms="M1",
         labels=["area:training"], desc="Finalize `tf.train.generate` for threshold and forced batches.",
         acc=["Generates threshold and forced batches on GPU", "`--dry-run` passes on CPU"], deps=["K1"], done=True),
    dict(id="K3", owner="kushagra", title="Training loop: Dr. GRPO, LoRA, fp16 loss scaling, checkpoint/resume, logging", dates="Nov 15–21", due="2026-11-21", ms="M2",
         labels=["area:training"], desc="Finalize `tf.train.loop` on GPU; resolve all `TODO(gpu)` markers in the training path.",
         acc=["20-step sanity run: reward rises", "Answer rate varies with t", "No degenerate outputs", "Resume from checkpoint verified"], deps=["K2"], done=True,
         status="2026-11-30: engineering verified; plain RL collapse (issue 19) handled by a KL term in all RL conditions (Deviation); no collapse in any of the 7 K6 sweep runs (50 steps each)"),
    dict(id="K4", owner="kushagra", title="Measure GPU time per step for each candidate model (pilot)", dates="Nov 16–18", due="2026-11-18", ms="M1",
         labels=["area:training", "gate"], desc="Timed 5-step runs for Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, and Qwen3-4B.",
         acc=["Seconds per step for each candidate in the gate report"], deps=["K2"], done=True),
    dict(id="K5", owner="kushagra", title="RL+Bonus and δ calibration with gradient-cosine logging", dates="Nov 19–23", due="2026-11-23", ms="M3",
         labels=["area:training"], desc="Run `scripts/calibrate_delta.py` (30 steps) and create the RL+Bonus config with the calibrated δ.",
         acc=["δ recorded in a config file", "Gradient cosine logged every 10 steps"], deps=["K3", "J2"],
         done=True,
         status="2026-11-30: rerun with the KL term: δ = 48.52229 (λ 0.3, all 30 steps, no collapse); cosine +0.49 / +0.32 / +0.39; δ in `configs/rl_bonus_selected.yaml` (Kushagra_Tasks/K5)"),
    dict(id="K6", owner="kushagra", title="Run sweeps (all conditions) and select configs on dev regret", dates="Nov 22–24", due="2026-11-24", ms="M3",
         labels=["area:training"], desc="RL lr ∈ {1e-5, 2e-5, 5e-5}; RL+Target λ ∈ {0.1, 0.3, 1.0}; RL+Bonus calibrated; 50 steps each.",
         acc=["Sweep table with dev regret in `docs/sweeps.md`", "Selected configs committed as new files"], deps=["K3", "K5", "J2"],
         done=True,
         status="2026-11-30: selected lr 2e-5 (dev regret 0.0979), λ 0.3 (0.1089), RL+Bonus δ 48.52229 (0.0989); `docs/sweeps.md`, `configs/*_selected.yaml` (Kushagra_Tasks/K6)"),
    dict(id="K7", owner="kushagra", title="Queue all core runs (Gate G2)", dates="Nov 24–25", due="2026-11-25", ms="M3",
         labels=["area:training", "gate"], desc="RL, RL+Target, RL+Bonus × seeds; TAPS; 2-epoch RL.",
         acc=["All jobs queued", "`docs/compute_log.md` started"], deps=["K6"], done=True,
         status="2026-12-07: all 7 runs finished (250/250 steps; 2-epoch RL 500/500), code `c87bc1a` (`v-prereg`): RL+Bonus s0 (Kushagra), RL s1, RL+Target s1, 2-epoch RL s0 (Jatin), RL s0, RL+Target s0, RL+Bonus s1 (Rohit). Training files in Kushagra_Tasks/K7/results/Qwen2.5-3B-Instruct/runs/; both RL+Target seeds dropped below 5% answers for 3 steps (s0 at step 210, then recovered; s1 from step 45)"),
    dict(id="K8", owner="arihan", title="Monitor runs, resubmit failures, maintain the compute log", dates="Nov 25–Dec 2", due="2026-12-02", ms="M4",
         labels=["area:training"], desc="Track every planned run until a final checkpoint exists.",
         acc=["Every planned run has a finished checkpoint", "`docs/compute_log.md` up to date"], deps=["K7"], done=True,
         status="2026-12-07: every core run has its final checkpoint on Drive; `docs/compute_log.md` has all 7 rows (about 68 GPU h on L4s)"),
    # ---------------------------------------------------------------- Jatin
    dict(id="J1", owner="jatin", title="Pilot probes: cache states and fit correctness probes for the three candidates", dates="Nov 15–18", due="2026-11-18", ms="M1",
         labels=["area:probes", "gate"], desc="Untrained models, dev data; `scripts/cache_probes.py --base` and `scripts/fit_probes.py`.",
         acc=["AUROC per layer per candidate in the gate report"], deps=[], done=True,
         status="2026-11-23: dev AUROC 0.833 / 0.833 / 0.843 (1.5B / 3B / 4B); gate picks Qwen2.5-3B (Jatin_Tasks/J1/results)"),
    dict(id="J2", owner="jatin", title="RL+Target loss (λ · BCE on the decision token) in the training loop", dates="Nov 17–21", due="2026-11-21", ms="M2",
         labels=["area:training"], desc="Verify `tf.train.losses.target_bce` and its use in `Trainer.step`.",
         acc=["Unit test of the loss on fixed logits", "Sanity run passes"], deps=["K3"], done=True,
         status="2026-11-23: 20-step sanity on 3B; RL collapses to always-abstain, RL+Target does not (Jatin_Tasks/J2)"),
    dict(id="J3", owner="jatin", title="TAPS: accuracy-only training config and Platt-calibrated probe selector", dates="Nov 21–28", due="2026-11-28", ms="M4",
         labels=["area:training", "area:probes"], desc="`configs/taps_accuracy.yaml` and `scripts/taps_select.py`.",
         acc=["Selector evaluated on dev", "One TAPS run finished"], deps=["K3"], done=True,
         status="2026-11-23: TAPS run finished (250 steps, seed 0); dev AUROC 0.847 at layer 28 (Jatin_Tasks/J3)"),
    dict(id="J4", owner="jatin", title="Probes for every trained condition", dates="Nov 26–Dec 2", due="2026-12-02", ms="M4",
         labels=["area:probes"], desc="Cache states, fit probes, pick best dev layer, eval AUROC, transfer check.",
         acc=["Results table in `outputs/probes/`", "Per-layer CSVs in `outputs/probes/`"], deps=["K8"], done=True,
         status="2026-12-07 (Arihan): probes for Base and RL, RL+Target, RL+Bonus × 2 seeds on layers 28, 31, 34 (Kaggle T4; Deviation); paired AUROC difference to Base +0.007 / +0.022 / +0.018; probe-readout policies in `analysis/probe_policy/`. Steering not run (no compute)"),
    dict(id="J5", owner="jatin", title="Steering experiments and slope CIs", dates="Nov 30–Dec 4", due="2026-12-04", ms="M5",
         labels=["area:probes"], desc="`scripts/steer.py` at best layer ±1 for RL+Target and RL.",
         acc=["Steering results with slope CIs for RL+Target and RL"], deps=["J4"], status="2026-12-07: not run (no compute); Deviation 2026-12-07; listed as future work"),
    dict(id="J6", owner="jatin", title="(stretch) Threshold-token activation patching", dates="Dec 9–14", due="2026-12-14", ms="M6",
         labels=["area:probes", "stretch"], desc="Patch activations at the threshold tokens between prompts with different t.",
         acc=["Results, or a short note on what was tried"], deps=["J4"], status="2026-12-07: not run (no compute); Deviation 2026-12-07"),
    # ---------------------------------------------------------------- Rohit
    dict(id="R1", owner="rohit", title="Local LLM judge for alias mismatches", dates="Nov 13–17", due="2026-11-17", ms="M1",
         labels=["area:eval"], desc="Finalize `tf.grading.judge` on the cluster.",
         acc=["Runs on a batch", "Judge prompt and model recorded"], deps=[], done=True, status="Qwen2.5-7B judge, prompt v4, code rules; recorded in judge_meta.json and Deviations"),
    dict(id="R2", owner="rohit", title="Forced answers (K = 32) and p̂ on dev; beta-binomial prior fit", dates="Nov 14–18", due="2026-11-18", ms="M1",
         labels=["area:eval", "gate"], desc="`scripts/evaluate.py --base --split dev` per candidate; `scripts/fit_prior.py`.",
         acc=["p̂ distribution per candidate"], deps=[], done=True, status="p-hat on dev and priors for all three candidates (Rohit_Tasks/R2/summary.json)"),
    dict(id="R3", owner="rohit", title="Pilot gate report (Gate G1)", dates="Nov 18", due="2026-11-18", ms="M1",
         labels=["area:analysis", "gate"], desc="Combine R2, J1, K4 and the Base readout with `scripts/pilot.py`.",
         acc=["`docs/pilot_report.md` with all three candidates and the chosen model"], deps=["R2", "J1", "K4"], done=True, status="2026-11-24: done. No candidate passes all three criteria; chose Qwen2.5-3B-Instruct as closest (passes 1 and 3), reasons in docs/pilot_report.md; configs/base.yaml updated"),
    dict(id="R4", owner="rohit", title="Regret decomposition, readout + SIMEX, utility on real model outputs", dates="Nov 18–27", due="2026-11-27", ms="M4",
         labels=["area:eval"], desc="Run `tf.eval` end to end on Base outputs.",
         acc=["Runs end-to-end on a Base checkpoint"], deps=["R2"], done=True,
         status="2026-11-27: pipeline complete (utility judged, utility/held-out NLL/secondary readout in results.json, `--split dev` for K6); verified on real 3B dev data and a CPU dry run; Base 3B eval run done on Colab (`Rohit_Tasks/R4/R4_Base_Eval.ipynb`, results in `Rohit_Tasks/R4/results_base_{eval,dev}.json`): eval regret 0.141 [0.135, 0.147], v/w 0.72"),
    dict(id="R5", owner="rohit", title="Two-level bootstrap and H1–H4 decision rules, frozen before results", dates="Nov 20–25", due="2026-11-25", ms="M3",
         labels=["area:analysis"], desc="Review `tf.stats.bootstrap` and `tf.stats.hypotheses`; tag the freeze.",
         acc=["Tests pass", "Tagged `v-prereg` in git before any core result exists"], deps=[], done=True,
         status="2026-11-30: tag `v-prereg` on `c87bc1a`, before any core run. 2026-11-24: reviewed against PREREGISTRATION §18–§19 (rules match); reporting fixes, H1 ΔAUROC defined (RL+Target − RL, Base secondary) and 2-seed limitation recorded in §20; tag `v-prereg` set"),
    dict(id="R6", owner="rohit", title="Evaluate every checkpoint and produce outputs/results.json", dates="Nov 28–Dec 2", due="2026-12-02", ms="M4",
         labels=["area:eval"], desc="`scripts/evaluate.py` per run, then `scripts/aggregate_results.py`.",
         acc=["One results file consumed by A5"], deps=["R4", "K8"], done=True,
         status="2026-12-07: all 7 core runs evaluated (eval + dev, judged); `Rohit_Tasks/R6/results.json` and `results_dev.json`. H1 is not testable (its precondition fails: RL+Target does not beat RL), H4 needs Conf runs"),
    dict(id="R7", owner="rohit", title="Run H1–H3 and write the results section draft", dates="Dec 3–5", due="2026-12-05", ms="M5",
         labels=["area:analysis", "area:report"], desc="Hypothesis outcomes from `outputs/results.json`.",
         acc=["Outcomes with CIs in `docs/results.md`"], deps=["R5", "R6", "J4"], status="2026-12-09 (Arihan): outcomes computed (`analysis/final_results.json`): H1 not testable, H2 and H3 not supported, H4 not run; exploratory knowing-vs-acting analyses in `analysis/`; results section to be written in the report"),
    dict(id="R8", owner="arihan", title="(stretch) Conf condition and H4", dates="Dec 9–14", due="2026-12-14", ms="M6",
         labels=["area:training", "area:analysis", "stretch"], desc="Brier reward on stated confidence; evaluate and test H4.",
         acc=["One run and the H4 outcome, or a note"], deps=["R7"], status="2026-12-07: not run (no compute); Deviation 2026-12-07"),
    # ---------------------------------------------------------------- Shared
    dict(id="S1", owner="all", title="Code review: every PR reviewed by one other member", dates="ongoing", due="2026-12-16", ms="M6",
         labels=["area:report"], desc="Every PR has at least one approving review from another member before merge.",
         acc=["No PR merged without a review"], deps=[]),
    dict(id="S2", owner="all", title="Weekly sync (30 min, Sundays), notes in docs/meetings/", dates="Sundays", due="2026-12-13", ms="M6",
         labels=["area:report"], desc="Sundays Nov 15, 22, 29, Dec 6, 13.",
         acc=["Notes committed to `docs/meetings/YYYY-MM-DD.md` after each sync"], deps=[]),
    dict(id="S3", owner="all", title="Final report sections", dates="Dec 9–16", due="2026-12-16", ms="M6",
         labels=["area:report"], desc="Method (Kushagra, Jatin), Results (Rohit), Intro / Related work / formatting (team).",
         acc=["Method section (Kushagra, Jatin)", "Results section (Rohit)", "Intro, related work, formatting (team)"], deps=["R7"]),
]


def owner_label(owner: str) -> list[str]:
    return [f"owner:{o}" for o in MEMBERS] if owner == "all" else [f"owner:{owner}"]


def assignees(owner: str) -> list[str]:
    return [m["gh"] for m in MEMBERS.values()] if owner == "all" else [MEMBERS[owner]["gh"]]


def owner_name(owner: str) -> str:
    return "everyone" if owner == "all" else MEMBERS[owner]["name"]
