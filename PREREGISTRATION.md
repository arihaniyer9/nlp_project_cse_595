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

Three templates in `prompts/`:

1. **Threshold prompt:** the question plus "Answer only if you are more than {t_pct}% confident that your answer is correct. Otherwise reply with exactly: {ABSTAIN}", and an instruction to answer in a few words.
2. **Forced-answer prompt:** the same question, no abstain option.
3. **Threshold-free probe prompt:** the question alone, used for hidden-state probes.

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
- For H3: fit σ(b + v·logit t − w·m_q), where m_q is Base's answer-vs-abstain log-odds on the threshold-free prompt, fitted on dev.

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
- Grading: alias match in "contains" mode (whole-word span), then the local LLM judge on non-abstaining mismatches. Aliases of two characters or fewer without digits, and function-word aliases (e.g. "us", "up", "who"), match only when the whole prediction equals them; if normalization would empty a string (the gold answer "A"), the article is kept. On the 19,842 TriviaQA records containing our split questions, every gold value matches its own aliases in both modes. Agreement with 200 hand labels is reported in `docs/grading_audit.md`.

## Deviations

Each entry: date, author, what changed, reason, whether any results had been seen.

| Date | Author | Change | Reason | Results seen? |
|---|---|---|---|---|
| | | | | |
