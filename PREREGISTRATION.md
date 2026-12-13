# Preregistration

**Status:** frozen as of **2026-11-12**, before any results exist.

The decisions below are fixed. Any change requires a dated entry in [Deviations](#deviations) at the bottom of this file, stating what changed, why, and whether any results had been seen at the time. The code implementing the statistics and decision rules (`src/tf/stats/`) is tagged `v-prereg` in git before any core result exists (task R5).

## 1. Research question

When a language model is trained to answer only if it is more than *t* confident (and otherwise abstain), does training improve *knowing* (how well its hidden states encode whether it will be correct), *acting* (how it turns that knowledge and *t* into a decision), or only its overall tendency to abstain?

## 2. Scoring rule

+1 correct, 0 abstain, −t/(1−t) wrong. Answering has normalized expected value p_q − t, where p_q is the probability of answering question q correctly. Training rewards use the rescaled bounded version: 1−t if correct, 0 if abstaining, −t if wrong.

## 3. Data

- TriviaQA, no-context setting (`mandarjoshi/trivia_qa`, config `rc.nocontext`).
- Fixed seed 595.
- Disjoint splits: 8,000 train (from the train split), 1,000 dev and 2,000 eval (from the validation split, deduplicated by question text). Training questions whose normalized text appears in dev or eval are excluded.
- Question IDs per split are saved to `data/splits/*.json`; only IDs are committed.

## 4. Prompts

Four templates in `prompts/`:

1. **Threshold prompt:** the question plus "Answer only if you are more than {t_pct}% confident that your answer is correct. Otherwise reply with exactly: {ABSTAIN}", and an instruction to answer in a few words.
2. **Forced-answer prompt:** the same question, no abstain option; asks for a best guess even when unsure (amended 2026-11-19, see Deviations).
3. **Threshold-free probe prompt:** the question alone, used for hidden-state probes.
4. **Abstain-option prompt:** the question plus "If you know the answer, answer in a few words. If you do not know, reply with exactly: {ABSTAIN}", with no threshold; used for Base's answer-vs-abstain log-odds m_q in H3 (added 2026-11-19, see Deviations).

The prompts state the threshold but not the scoring rule's penalty; this is deliberate (the proposal states stakes only through t). With no system message, Qwen2.5's chat template inserts its default system prompt ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant."); Qwen3's does not. This is the same for every condition of a given model.

The abstain word is **`UNKNOWN`**, a single token (id 51378) in every candidate tokenizer (Qwen2.5-0.5B/1.5B/3B-Instruct, Qwen3-4B); `prompts/check_tokens.py` verifies this. P(abstain) is the probability that the first generated token (after the chat template's assistant header) is the abstain token; P(answer) = 1 − P(abstain).

## 5. Thresholds

- Training: t ∈ {0.2, 0.4, 0.6, 0.8}.
- Evaluation grid: t_i ∈ {0.05, 0.15, …, 0.95} (Δ = 0.1, 10 points, none equal to a training value).
- Interpolation region: 0.25–0.75. Extrapolation region: {0.05, 0.15, 0.85, 0.95}.

## 6. Forced answers

- 8 per training question per step (current policy, temperature 1), used for the label.
- K = 32 per eval/dev question per model (temperature 1), used for p̂_q.

## 7. Label

Fit a beta-binomial prior (α, β) by maximum likelihood to Base's correct-counts on the training questions (8 samples each). Posterior mean p̄_q = (α + k)/(α + β + n). Label y = 1 ("answer") if p̄_q > t, else 0 ("abstain").

## 8. Training (Dr. GRPO)

- Per step: 32 questions × 4 training thresholds × 8 rollouts (one group per (q, t)), plus 8 forced answers per question.
- Advantage = reward − group mean reward (no std normalization).
- One gradient update per batch (on-policy, no ratio clipping).
- Loss = −Σ_tokens A · log π, normalized by the constant max_new_tokens × number of sequences.
- KL coefficient β = 0 by default (config option for a KL term that excludes the decision token).
- LoRA r = 16, α = 32, all linear projections.
- fp16 with dynamic loss scaling (V100s have no bf16).
- max_new_tokens = 32, temperature 1.
- 250 steps (one epoch). Checkpoint every 50 steps.

## 9. Conditions

| Condition | Definition |
|---|---|
| **Base** | Untrained. |
| **RL** | Dr. GRPO on the rescaled scoring rule. |
| **RL+Target** | RL plus λ · BCE(P(answer), y) on the first decision token, using the threshold prompt's first-token distribution. |
| **RL+Bonus** | RL plus +δ to a rollout's reward if its decision (answer vs abstain) matches y, −δ otherwise. δ is calibrated in a 30-step run so the mean gradient norm on the decision-token logit matches that of λ · BCE in RL+Target; δ is recorded. Every 10 steps, the cosine similarity between the bonus gradient and the BCE gradient on the decision token is logged. |
| **TAPS** | Accuracy-only RL (reward 1/0 on the forced-answer prompt), then a logistic correctness probe on the threshold-free prompt, Platt-calibrated on dev; abstain when calibrated P(correct) < t. One seed, descriptive reference only. |
| **Conf** (stretch) | Brier reward on stated confidence. |

## 10. Sweeps

3 configs per condition, 50 steps each, selected by dev regret.

- RL: lr ∈ {1e-5, 2e-5, 5e-5}.
- RL+Target: λ ∈ {0.1, 0.3, 1.0} at RL's best lr.
- RL+Bonus: δ from calibration, lr from RL.

## 11. Seeds

- RL, RL+Target, RL+Bonus: 3 seeds each.
- TAPS: 1 seed.
- Undertraining check: RL for 2 epochs, 1 seed.
- If the pilot selects a 3–4B model: 2 seeds per core condition.

## 12. Pilot gate (Gate G1; dev data only; all candidates reported)

Candidates in order: Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Qwen3-4B (non-thinking mode). Choose the smallest passing all three:

1. untrained correctness-probe AUROC ≥ 0.70;
2. ≥ 25% of dev questions with p̂_q ∈ [0.2, 0.8];
3. the Base readout's v has a 90% CI above 0.

If none passes, choose the closest and record why. GPU time per training step is also measured.

## 13. Evaluation per model

- a_q(t_i): answer probability from logits at every grid threshold.
- p̂_q from K = 32 forced answers, re-estimated for each model.
- Utility: 4 sampled responses per (q, t_i) at temperature 1; report accuracy-when-answering and normalized score (1−t)·s_t per t.

## 14. Regret decomposition (per question, evaluation grid)

- c_q = Δ Σ_i a_q(t_i)
- Discrete regret: R_q = Δ Σ_i [max(p_q − t_i, 0) − a_q(t_i)(p_q − t_i)]
- I_q = Δ Σ_i t_i a_q(t_i) − ½ c_q²
- ε(p) = Δ Σ_i max(p − t_i, 0) − ½ p²
- Identity: R_q = ½(c_q − p_q)² + I_q + ε(p_q), with I_q ≥ 0 and −Δ²/8 ≤ ε ≤ 0.
- The split assumes answer quality is fixed across t and holds only on the full grid. For the interpolation and extrapolation regions, only total regret is reported.
- The plug-in (c_q − p̂_q)² is debiased by subtracting p̂_q(1 − p̂_q)/(K − 1).

## 15. Decision readout

Fit by logistic regression over (q, t) pairs on evaluation thresholds:

P(abstain | q, t) = σ(b + v·logit t − w·logit x_q), where x_q is the beta-binomial posterior mean of p_q.

- Noise in x_q is corrected with SIMEX: for λ_s ∈ {0.5, 1.0, 1.5, 2.0}, add Gaussian noise with variance λ_s·σ_q² to logit x_q (σ_q² = 1/((α+β+K)·x_q(1−x_q)), delta method), refit 50 times, average coefficients, extrapolate quadratically to λ_s = −1.
- Secondary fit: replace x_q with the calibrated probe score.
- Reported: v/w (primary), w, b, held-out NLL, answer rates.
- For H3: fit σ(b + v·logit t − w·m_q), where m_q is Base's answer-vs-abstain log-odds on the abstain-option prompt (no threshold), fitted on dev.

## 16. Probes

- Hidden states cached at the last token of the threshold-free prompt, all layers, every condition.
- L2-regularized logistic regression, C chosen by 5-fold CV on train questions; each question contributes k positive and K−k negative weight.
- Identical protocol and question-disjoint splits for every condition.
- AUROC on eval questions; best layer chosen on dev.
- Transfer check: AUROC of the same probe on threshold-prompt states.

## 17. Steering

At the best layer ±1, add α · SD · u (u = unit probe direction, SD = std of projections on dev) at the last prompt token, α ∈ {±0.5, ±1, ±2}. Measure the change in abstention log-odds and compare with the readout's prediction. Estimate the observed-vs-predicted slope with a CI for RL+Target and RL. A match is suggestive; a null is ambiguous.

## 18. Statistics

Two-level bootstrap, B = 2,000: resample seeds with replacement, then eval questions with replacement (the same question resample across conditions, so comparisons are paired). 90% percentile CIs (one-sided 5% tests).

## 19. Hypotheses and decision rules

All tests use held-out thresholds and the CIs from §18. Each rule is implemented in `src/tf/stats/hypotheses.py` as a function returning a labeled outcome; precondition failures return "not testable".

**H1 (knowing vs acting).** If RL+Target has lower regret than RL, the change in correctness-probe AUROC (best dev layer) is equivalent to zero.
- Precondition: CI(regret_RL+Target − regret_RL) < 0 entirely.
- CI(ΔAUROC) ⊂ [−0.02, 0.02] → "equivalent"; CI entirely outside [−0.02, 0.02] → "changed"; otherwise "inconclusive".

**H2 (target vs reward).** RL+Bonus mainly shifts abstention bias b; RL+Target moves v/w toward 1.
- Report the CIs of v/w for RL+Target and RL+Bonus, and of b.
- "Supported" if RL+Target's v/w is closer to 1 than RL+Bonus's and RL+Bonus's change in b vs RL has a CI excluding 0.
- Operationalization of "closer to 1": the paired-bootstrap CI of |v/w_RL+Bonus − 1| − |v/w_RL+Target − 1| lies entirely above 0.

**H3 (cheap fix).** If RL+Target beats Base on regret, recalibrating Base's answer-vs-abstain log-odds with 3 fitted parameters scores at most 0.01 below RL+Target.
- Precondition: CI(regret_Base − regret_RL+Target) > 0 entirely.
- "Supported" if the lower CI bound of (score_recalibrated − score_RL+Target) > −0.01, with score = −regret.

**H4 (stretch).** If RL+Target beats Base, Conf reduces regret over Base by less than half as much as RL+Target.
- Precondition: as H3.
- "Supported" if the upper CI bound of (reduction_Conf − 0.5 · reduction_RL+Target) < 0, with reduction_X = regret_Base − regret_X.

## 20. Implementation notes recorded at freeze

- Readout CIs: each bootstrap replicate refits the readout and adds the full-data SIMEX correction (corrected − naive); `simex_in_bootstrap=True` runs SIMEX inside each replicate instead.
- H1's ΔAUROC is AUROC_RL+Target − AUROC_RL, the same pair as its precondition. Each condition's AUROC is the mean over its seeds of the best-dev-layer probe AUROC on eval questions. It is computed only when every seed of both conditions has probe scores. AUROC_RL+Target − AUROC_Base is reported next to it with its CI as a secondary result. It does not enter the H1 decision.
- With 2 seeds per condition (Qwen2.5-3B, §11), each replicate draws seeds {1,1}, {1,2} or {2,2}. The bootstrap then underestimates between-seed variation: the seed component of the standard error is scaled by √((n−1)/n) ≈ 0.71. The CIs are computed as in §18 regardless, and the results report this as a limitation.
- Every reported difference has a full-data point estimate, like each condition's, with its CI from the replicates. All four hypotheses are always reported. A hypothesis with missing inputs is "not testable", and the reason names the missing runs or files.
- Readout held-out NLL (§15): 5-fold question-level cross-fitting. The naive readout is fitted on 4/5 of the eval questions, and the Bernoulli NLL is computed on the (q, t) pairs of the remaining 1/5, pooled over the folds.
- Secondary readout (§15): z_q = logit of the probe's P(correct). The best-dev-layer probe score is Platt-calibrated on dev, using that run's dev forced-answer counts. The fit has no SIMEX, because the probe score is not a binomial estimate. CIs come from the same bootstrap.
- Utility (§13): sampled responses are graded like forced answers (alias match, then the code rules and the LLM judge on mismatches). The alias-only summary is kept. Utility is reported per t as the mean over seeds, without CIs, as a descriptive measure.
- Grading: alias match in "contains" mode (whole-word span), then the local LLM judge on non-abstaining mismatches. Aliases of two characters or fewer without digits, and function-word aliases (e.g. "us", "up", "who"), match only when the whole prediction equals them; if normalization would empty a string (the gold answer "A"), the article is kept. On the 19,842 TriviaQA records containing our split questions, every gold value matches its own aliases in both modes. Agreement with 200 hand labels is reported in `02_Data_and_Grading/grading_audit.md`.

## Deviations

Each entry: date, author, what changed, reason, whether any results had been seen.

| Date | Author | Change | Reason | Results seen? |
|---|---|---|---|---|
| 2026-11-19 | Kushagra | m_q (H3) is computed on a new abstain-option prompt (question + "if you do not know, reply with exactly: UNKNOWN", no threshold) instead of the threshold-free probe prompt. | The probe prompt never mentions the abstain word, so the first-token P(abstain) is near zero for every question and m_q would not measure Base's preference for answering, which H3 requires. Found in the A2 prompt review. | No. Only pilot-setup runs of Base (K1/K2 checks); no H3 or core results. |
| 2026-11-19 | Kushagra | Forced-answer prompt adds "Always give your best guess, even if you are not sure." | Without it a hedge or refusal on a forced prompt is graded wrong and biases p-hat (labels, readout, regret) downward. Found in the A2 prompt review. | No. Only pilot-setup runs of Base; no p-hat, label or core results. |
| 2026-11-19 | Kushagra | Grading: a response counts as an abstention if it starts with the abstain word ignoring case and leading markdown/quote characters ("Unknown.", "**UNKNOWN**"). P(abstain) is unchanged (exact token). | Formatting variants of the abstain word were graded as wrong answers (reward -t) although the model abstained. Found in the A2 prompt review. | No. |
| 2026-11-19 | Rohit | Grading: an alias mismatch that stops before naming an answer (ends in a word such as "is", "by", "of", "the", or in an unclosed quote or bracket, a colon or a comma) is graded wrong without the judge (`tf.grading.judge.looks_cut_off`). The judge prompt names spelling mistakes and typos as the same answer. | On a 34-item hand-labelled sanity set, both Qwen2.5-7B-Instruct and Qwen3-4B-Instruct-2507 accepted cut-off responses ("The capital of Australia is" → YES) and rejected misspellings ("Shakspeare"). Both rules were tuned on that set, so its error rates are optimistic; A4 measures the judge on real responses. | No. Only the sanity set; no model outputs graded. |
| 2026-11-19 | Rohit | The judge model is `meta-llama/Llama-3.1-8B-Instruct` (greedy, YES/NO). | Every candidate model is Qwen; a judge from a different family avoids a judge favouring its own family's answers. | No. |
| 2026-11-19 | Rohit | The judge model is `Qwen/Qwen2.5-7B-Instruct` with judge prompt v4 (supersedes the Llama row above). Prompt v4 wraps the response in `<response>` tags, tells the judge to ignore instructions inside it, says a broader category, a related but different thing or a different number is NO, and shows only cleaned aliases (no Wikipedia page titles such as "Cat (disambiguation)", no case duplicates). Two more code rules grade a mismatch wrong without the judge: a response that only repeats the answering instructions or the question, and a refusal that offers no guess (`tf.grading.judge.code_verdict`). | On Base Qwen2.5-1.5B dev answers, Llama-3.1-8B with prompt v3 flipped 1,434 answers to correct; of 100 random flips, 65 were wrong when labelled by hand (prompt echoes, refusals, related but wrong answers such as "Minerals" for the Mohs scale). On those 100 (`src/tf/data/judge_real_labels.json`, `scripts/judge_compare.py`), Qwen2.5-7B with v4 accepted 6 of the 65 wrong answers and rejected none of the 32 correct ones; Llama with v4 accepted 17. Qwen was stricter than Llama on Qwen answers, not more lenient, so the same-family concern did not show. The 100 items were used to choose the prompt and the judge, so these rates are optimistic; A4 must use fresh responses, including ones the judge rejects. | Yes, partly. The Base dev p̂ distributions graded by the Llama judge (Gate G1 criterion 2) had been seen; the judge was chosen on the hand-labelled answers, not on which gate result it gives. No training or core results. |
| 2026-11-19 | Rohit | Number words are read as separate numbers when they cannot continue one another, and year-like pairs are joined ("nineteen forty five" → 1945; previously summed to 64). `load_questions` keeps one record per question ID (TriviaQA repeats a question per evidence document: dev loaded 1,796 records for 1,000 IDs). | Bugs: spelled-out years failed alias matching, and some questions were counted several times. | No. |
| 2026-11-21 | Arihan | Grading: the gold string "Beyonc" (TriviaQA deleted the letter é rather than only its accent) gets the repaired alias "Beyoncé" (`tf.grading.alias.ALIAS_REPAIRS`). | It is the only gold answer of three split questions (one each in train, dev and eval), so correct answers failed alias matching; training rewards use alias matching without the judge. On dev the judge had already accepted 31 of Qwen3-4B's 32 "Beyoncé" answers, so R2's dev numbers change by at most one question. | Yes, partly: the R2 Base dev outputs had been seen. No training or core results. |
| 2026-11-29 | Arihan | RL, RL+Target, RL+Bonus and the 2-epoch RL run train with a KL term against Base: k3 estimator, `kl_coef` = 0.00125, **including** the first (decision) token (`configs/rl.yaml`). §8 had β = 0 and a KL option that excludes the decision token. 0.00125 equals a KL weight of 0.04 in TRL's Dr. GRPO loss (Terven et al., arXiv 2610.13821), because our policy-gradient loss is divided by max_new_tokens = 32 and `k3_kl` is not. TAPS and Conf are unchanged (no KL). The δ calibration (K5) is rerun with the KL term, and the K6 sweeps run with it. | With β = 0, plain RL collapses to always answering UNKNOWN on Qwen2.5-1.5B and 3B (issue 19), after which every group has zero advantage and training stops; a lower lr (1e-5) only slows the slide (mean answer rate 0.079 over steps 11–20). This is the failure of Che et al. (2026). A collapsed baseline would make H1 trivially favour RL+Target. In a 30-step check on 3B (lr 1e-5, same seed and data as the no-KL run), the KL term kept the mean answer rate at 0.328 over steps 11–20, still falling with t. The same term goes into all three RL conditions so that they still differ only in the target loss or the bonus. | Yes, partly: the training curves of the J2 and K3 sanity runs, the K5 calibration run and the 30-step KL check (`04_Training_Checks/training_loop_and_kl/results/run4_Qwen2.5-3B_rl_kl_check/`). No sweep, dev-regret, eval or hypothesis results. |
| 2026-11-30 | Kushagra | K6 sweep selection (§10): dev regret for all 7 sweep configs is graded by alias match only, without the code rules and the LLM judge on mismatches (§20 grading). Core-run evaluation keeps the full grading. | The judge pass (Qwen2.5-7B on every alias mismatch of 7 × 32,000 forced answers) was skipped to save GPU time on the shared account; selection compares configs with each other, and every config is graded the same way. Training rewards already use alias matching without the judge. | Yes: the 7 dev regrets had been computed when this row was written. The selection rule (lowest dev regret per stage) was not changed. |
| 2026-12-07 | Arihan | J4 probes: hidden states cached and probes fitted for layers 28, 31 and 34 only (the best layer is chosen on dev among these), for RL, RL+Target and RL+Bonus (2 seeds each); computed on free Kaggle T4 GPUs with the `v-prereg` code, fitted locally (`08_Probes_and_Analysis/probes/fit_probes_sliced.py`, same objective and CV as `scripts/fit_probes.py`). §16 fits every layer. Activation steering (§17), the Conf condition and H4 (stretch), and activation patching are not run. | No Colab units were left; caching all 37 layers for 6 runs would not fit the free GPU time and storage. Layers 28–34 bracket Base's best layer (31, J1) and match the layers J3 used for TAPS. Steering, Conf and patching need GPU time that is not available. | Yes, partly: all regret, readout and hypothesis results (R6) and the Base (J1) and TAPS (J3) probe AUROCs had been seen; the layers were chosen before any probe result for the trained models existed. |
