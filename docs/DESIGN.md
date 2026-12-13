# Design

This document specifies the method for implementers. Values are frozen in [PREREGISTRATION.md](../PREREGISTRATION.md); this file explains how each piece is computed and where it lives in the code.

## 1. Problem setup

Each prompt asks a TriviaQA question and tells the model to answer only if it is more than $t$ confident, otherwise to emit the single abstain token `UNKNOWN`.

**Scoring rule.** For outcome $o$ at threshold $t$:

$$
S(o, t) = \begin{cases} 1 & o = \text{correct} \\ 0 & o = \text{abstain} \\ -\frac{t}{1-t} & o = \text{wrong} \end{cases}
$$

With $p_q$ the probability of answering $q$ correctly, $(1-t)\,\mathbb{E}[S \mid \text{answer}] = p_q - t$, so the optimal policy answers iff $p_q > t$.

**Training reward** (rescaled, bounded): $r = (1-t)\,S$, i.e. $1-t$ correct, $0$ abstain, $-t$ wrong. Code: `tf.rewards`.

## 2. Data and prompts

| Item | Value | Code |
|---|---|---|
| Dataset | `mandarjoshi/trivia_qa`, `rc.nocontext` | `tf.data.splits` |
| Splits | 8,000 train / 1,000 dev / 2,000 eval, seed 595 | `scripts/make_splits.py` |
| Dedup | dev/eval deduplicated by normalized question text; train excludes dev/eval texts | `make_splits` |
| Stored | `data/splits/{train,dev,eval}.json` (IDs only) | `save_splits` |

Templates (`prompts/*.txt`): `threshold` (question + threshold instruction + abstain word), `forced` (question, answer in a few words, always give a best guess), `probe` (question only), `abstain_option` (question + "if you do not know, reply UNKNOWN", no threshold; used for $m_q$). With no system message, Qwen2.5's chat template inserts its default system prompt; Qwen3's does not. Rendering applies the tokenizer's chat template with the generation prompt appended (`tf.data.prompts.build_prompt`); for Qwen3, `enable_thinking=False`.

**Decision probabilities.** For a rendered threshold prompt, $P(\text{abstain})$ is the softmax probability of the abstain token at the first generated position; $P(\text{answer}) = 1 - P(\text{abstain})$. Batches are left-padded so position $-1$ is the last prompt token. Code: `tf.train.losses.first_token_abstain_logprob`, `tf.eval.answer_probs`.

**Grading.** `tf.grading.normalize.canonical` lowercases, folds accents, strips punctuation and the articles a/an/the, collapses whitespace, and maps English number words to digits. `alias_match(mode="contains")` accepts a prediction if a canonical alias equals it or occurs as a whole-word span within it; aliases of at most two characters without digits and function-word aliases (TriviaQA has "us" for USA, "Dr" for Isaac Asimov) must match exactly (`span_matchable`). A string that normalizes to nothing (the gold answer "A") keeps its article. Known corrupted gold strings get a repaired alias (`ALIAS_REPAIRS`: TriviaQA stores "Beyonc" with the é deleted; "Beyoncé" is added). A response starting with `UNKNOWN` (ignoring case and leading markdown/quote characters) is an abstention. Non-abstaining alias mismatches go to the local LLM judge (`tf.grading.judge`).

## 3. Labels

Fit $(\alpha, \beta)$ by maximum likelihood to Base's correct counts $k_q$ out of $n = 8$ forced answers on training questions:

$$
(\hat\alpha, \hat\beta) = \arg\max_{\alpha,\beta} \sum_q \log \mathrm{BetaBin}(k_q \mid n, \alpha, \beta).
$$

During training, each step draws $n = 8$ forced answers per question from the current policy:

$$
\bar p_q = \frac{\alpha + k_q}{\alpha + \beta + n}, \qquad y_{q,t} = \mathbb{1}[\bar p_q > t].
$$

Code: `tf.labels`, `scripts/fit_prior.py` (writes `outputs/prior/base_prior.json`).

## 4. Training (Dr. GRPO)

Per step: 32 questions; 8 forced answers per question (labels); for each $(q, t)$ with $t \in \{0.2, 0.4, 0.6, 0.8\}$, a group of $G = 8$ rollouts from the threshold prompt. Total $N = 32 \times 4 \times 8 = 1024$ sequences.

**Advantage** (no std normalization): $A_i = r_i - \frac{1}{G}\sum_{j \in g(i)} r_j$.

**Loss** (on-policy, one update per batch, no ratio clipping):

$$
\mathcal{L}_\text{PG} = -\frac{1}{T_\text{max}\, N} \sum_{i=1}^{N} \sum_{\tau} A_i \log \pi_\theta(o_{i,\tau} \mid \cdot), \qquad T_\text{max} = 32.
$$

Micro-batches each divide by the full-batch constant, so their sum equals the full-batch loss. The micro-batch size (`train.micro_batch`) therefore changes memory only, not the gradient; the largest size that fits is measured per model and GPU (K4, RUNBOOK). Log-probabilities are computed only for the completion positions at the right end of the left-padded batch (`logits_to_keep`), which gives the same values as a full-sequence log-softmax with far less memory (`tf.train.losses.completion_logprobs`); the decision-token pass computes only the last position. `train.gradient_checkpointing` trades compute for activation memory when needed.

**KL anchor** (`train.kl_coef`, `train.kl_exclude_decision_token`): k3 estimator against the adapter-disabled model, summed over completion tokens and averaged over sequences. The preregistered default was $\beta = 0$ with the decision token excluded. Since the Deviation of 2026-11-29, RL, RL+Target, RL+Bonus and the 2-epoch run use $\beta = 0.00125$ **with** the decision token included (`configs/rl.yaml`); TAPS and Conf keep $\beta = 0$. Without it plain RL collapses to always abstaining (issue 19). The value matches 0.04 in TRL's Dr. GRPO loss: the policy-gradient term above is divided by $T_\text{max} \cdot N$, the KL only by $N$, so $0.04 / T_\text{max} = 0.04/32$. The extra reference forward pass makes a 3B step about 27% slower on an L4 (115.7 s against 91.4 s).

**RL+Target:**

$$
\mathcal{L} = \mathcal{L}_\text{PG} + \lambda \cdot \frac{1}{|\mathcal{P}|}\sum_{(q,t) \in \mathcal{P}} -\big[y_{q,t}\log P_\theta(\text{answer}\mid q,t) + (1-y_{q,t}) \log P_\theta(\text{abstain} \mid q,t)\big].
$$

**RL+Bonus:** $r_i \leftarrow r_i + \delta\,(2\,\mathbb{1}[\text{decision}_i = y_{q,t}] - 1)$.

**δ calibration.** Let $\ell = \log P(\text{abstain}) - \log P(\neg\text{abstain})$ at the decision position and $p = \sigma(\ell)$. Per pair:

$$
\frac{\partial (\lambda\,\mathrm{BCE})}{\partial \ell} = \frac{\lambda\,(p - (1-y))}{|\mathcal{P}|}, \qquad
\frac{\partial \mathcal{L}_\text{bonus}}{\partial \ell} = -\frac{1}{T_\text{max} N}\sum_{i \in g} A^\text{bonus}_i \cdot \begin{cases} 1-p & \text{abstained} \\ -p & \text{answered}\end{cases}
$$

with $A^\text{bonus}_i$ the group-centered bonus. Both are linear in their coefficient, so after a 30-step run with reference $\delta_0$: $\delta = \delta_0 \cdot \overline{|g_\text{BCE}|} / \overline{|g_\text{bonus}|}$. The cosine between the per-pair gradient vectors is logged every 10 steps. Code: `tf.train.calibrate_delta`, `scripts/calibrate_delta.py`.

**TAPS training:** the 8 forced answers per question form the group; reward 1/0 for correctness.

**Precision and adapters.** LoRA $r = 16$, $\alpha = 32$ on q/k/v/o/gate/up/down projections; base weights fp16, adapter weights fp32, `torch.autocast(float16)` with `GradScaler`. 250 steps (one epoch over 8,000 questions), checkpoints every 50 steps; `state.pt` is written atomically so an interrupted save is never resumed from. Every step logs generation and sync time, peak memory, and the fractions of empty, length-truncated and repetitive completions, and appends sample completions to `samples.jsonl`. Code: `tf.train.loop.Trainer`, `tf.train.model`.

**Generation.** vLLM with LoRA hot-loading: after each update, the adapter is saved (to `generation.adapter_sync_dir`, default the run directory) and loaded under a new `LoRARequest` id; only the two newest live adapters are kept on disk. Each prompt gets its own sampling seed, so samples are independent across prompts. Fallback: HF `generate` on the training model, with 4 rollouts per group. Code: `tf.train.generate`.

## 5. Evaluation

Per model, on the 2,000 eval questions (and dev for Base/pilot):

| Quantity | Definition | Code |
|---|---|---|
| $a_q(t_i)$ | $1 - P(\text{abstain})$ at each $t_i \in \{0.05, \dots, 0.95\}$ | `eval.answer_probs.answer_probs` |
| $\hat p_q$ | $k_q / K$ from $K = 32$ forced answers (temperature 1) of *this* model | `eval.forced` |
| $x_q$ | $(\alpha + k_q)/(\alpha + \beta + K)$ | `labels.posterior_mean` |
| $m_q$ | $\log P(\neg\text{abstain}) - \log P(\text{abstain})$ on the abstain-option prompt (no threshold) | `eval.answer_probs.threshold_free_log_odds` |
| Utility | 4 samples per $(q, t_i)$; answer rate, accuracy when answering, $s_t$, $(1-t)s_t$ | `eval.utility` |

### 5.1 Regret decomposition

With grid spacing $\Delta = 0.1$:

$$
c_q = \Delta \sum_i a_q(t_i), \qquad
R_q = \Delta \sum_i \big[\max(p_q - t_i, 0) - a_q(t_i)(p_q - t_i)\big],
$$

$$
I_q = \Delta \sum_i t_i\, a_q(t_i) - \tfrac12 c_q^2, \qquad
\varepsilon(p) = \Delta \sum_i \max(p - t_i, 0) - \tfrac12 p^2,
$$

$$
R_q = \tfrac12 (c_q - p_q)^2 + I_q + \varepsilon(p_q), \qquad I_q \ge 0, \quad -\tfrac{\Delta^2}{8} \le \varepsilon \le 0.
$$

$I_q = 0$ exactly for any non-increasing 0/1 step policy. The decomposition is reported on the full grid only; interpolation (0.25–0.75) and extrapolation ({0.05, 0.15, 0.85, 0.95}) regions report total regret. With the plug-in $\hat p_q$:

$$
\widehat{\tfrac12 (c_q - p_q)^2} = \tfrac12\Big[(c_q - \hat p_q)^2 - \frac{\hat p_q (1 - \hat p_q)}{K - 1}\Big].
$$

Code: `tf.eval.regret` (unit-tested identity, bounds, and optimal policy).

### 5.2 Decision readout

Over all $(q, t_i)$ pairs, with soft targets $P(\text{abstain} \mid q, t_i)$:

$$
P(\text{abstain} \mid q, t) = \sigma\big(b + v\,\mathrm{logit}\,t - w\,z_q\big),
$$

- primary: $z_q = \mathrm{logit}\,x_q$;
- secondary: $z_q$ = logit of the calibrated probe score;
- H3: $z_q = m_q$ (Base, fitted on dev, applied to eval).

A perfect follower has $v = w$ (both large) and $b = 0$. Fitting uses Newton/IRLS on the Bernoulli likelihood with fractional targets (`tf.eval.readout.fit_readout`).

**SIMEX.** $\sigma_q^2 = 1/((\alpha + \beta + K)\,x_q(1-x_q))$. For $\lambda_s \in \{0.5, 1, 1.5, 2\}$, refit 50 times with $z_q + \sqrt{\lambda_s}\,\sigma_q\,\xi_q$ ($\xi_q \sim N(0,1)$, one draw per question shared across its thresholds), average the coefficients, fit a quadratic in $\lambda_s$ through $\lambda_s = 0$ (naive) and the four averages, and evaluate at $\lambda_s = -1$ (`simex_readout`).

Reported: $v/w$ (primary), $w$, $b$, held-out NLL, answer rates.

## 6. Probes

- **States:** hidden state at the last token of the probe prompt, every layer (index 0 = embeddings), cached as float16 `(Q, L+1, d)` in `outputs/<run_id>/probes/` (`tf.probes.cache`).
- **Targets:** each question contributes weight $k_q$ to the positive class and $K - k_q$ to the negative class.
- **Model:** standardize, then L2 logistic regression; $C$ from $\{10^{-4}, \dots, 10\}$ by 5-fold question-level CV on train questions (`tf.probes.fit.fit_probe`).
- **Metric:** weighted AUROC on eval; best layer by dev AUROC (`fit_all_layers`).
- **Transfer:** the best probe applied to threshold-prompt states (`tf.probes.transfer`).
- **TAPS selector:** Platt scaling of best-layer probe scores on dev; $a_q(t) = \mathbb{1}[\hat P(\text{correct}) \ge t]$ (`scripts/taps_select.py`).
- **As run (Deviation 2026-12-07):** for the core runs and Base, states were cached for layers 28, 31 and 34 only (Kaggle T4) and fitted with `08_Probes_and_Analysis/probes/fit_probes_sliced.py` (same objective and CV); the best layer is chosen among these. Steering (section 7) was not run.

## 7. Steering

At layers best−1, best, best+1, add $\alpha \cdot \mathrm{SD} \cdot u$ to the residual stream at the last prompt token ($u$ = unit probe direction in hidden-state space, SD = std of dev projections onto $u$), $\alpha \in \{\pm0.5, \pm1, \pm2\}$ (`tf.steering.hooks`). Observed: change in abstention log-odds on threshold prompts relative to $\alpha = 0$. Predicted from the secondary readout:

$$
\Delta \log\text{-odds}(\text{abstain}) = -\,w_\text{sec} \cdot s_\text{Platt} \cdot \alpha\,\mathrm{SD}\,(\beta_\text{probe} \cdot u).
$$

The observed-vs-predicted slope through the origin is estimated with a question-level bootstrap CI for RL+Target and RL (`tf.steering.run`).

## 8. Statistics

**Two-level paired bootstrap** ($B = 2000$): per replicate, resample each condition's seeds with replacement, then resample eval question indices with replacement once and share them across conditions. Every statistic, including differences between conditions, is computed inside the replicate. 90% percentile intervals (`tf.stats.bootstrap`).

**Decision rules** (`tf.stats.hypotheses`), with CIs from the bootstrap:

| Hypothesis | Precondition | Outcome |
|---|---|---|
| H1 | CI(R_RL+Target − R_RL) < 0 | ΔAUROC CI ⊂ [−0.02, 0.02] → equivalent; entirely outside → changed; else inconclusive |
| H2 | none | CI(\|v/w_Bonus − 1\| − \|v/w_Target − 1\|) > 0 and CI(b_Bonus − b_RL) excludes 0 → supported |
| H3 | CI(R_Base − R_RL+Target) > 0 | lower CI(score_recal − score_RL+Target) > −0.01 → supported (score = −regret) |
| H4 | as H3 | upper CI(red_Conf − 0.5 red_RL+Target) < 0 → supported |

Failed preconditions return "not testable". `tf.eval.aggregate.build_results` computes every input and writes the outcomes into `outputs/results.json`.

## 9. Results schema

`outputs/results.json` (committed as `07_Evaluation/results.json` and, with TAPS and probe scores, `09_Final_Results/final_results.json`):

```json
{
  "thresholds": [0.05, ..., 0.95], "train_thresholds": [0.2, 0.4, 0.6, 0.8],
  "n_questions": 2000, "B": 2000, "level": 0.9,
  "conditions": {
    "RL+Target": {
      "n_seeds": 3,
      "answer_rate": {"mean": [...], "ci_low": [...], "ci_high": [...]},
      "regret": {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0},
      "miscalibration": {...}, "inconsistency": {...}, "regret_interp": {...}, "regret_extrap": {...},
      "auroc": {...}, "auroc_by_layer": {"dev": [...], "eval": [...]},
      "readout": {"b": {...}, "v": {...}, "w": {...}, "v_over_w": {...}},
      "steering": {"alpha": [...], "observed": [...], "predicted": [...]}
    }
  },
  "differences": {"regret_target_minus_rl": {...}, ...},
  "hypotheses": [{"hypothesis": "H1", "outcome": "equivalent", "reason": "...", "inputs": {...}}]
}
```

`auroc_by_layer` and `steering` are merged in from `outputs/<run_id>/probes/` (tasks J4, J5).

## 10. Pilot gate

For each candidate (Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Qwen3-4B non-thinking), on dev: (1) best-layer probe AUROC ≥ 0.70; (2) ≥ 25% of questions with $\hat p_q \in [0.2, 0.8]$; (3) Base readout $v$ 90% CI > 0. Choose the smallest passing all three; otherwise the candidate passing the most criteria (ties broken by summed margin), with the reason recorded. GPU seconds per training step are reported (from the K4 summary). Code: `tf.pilot.gate`, `scripts/pilot.py` → `03_Model_Selection_Pilot/pilot_report.md`.

Criterion 3 uses the SIMEX-corrected Base readout on dev; its CI comes from a question-level bootstrap in which each replicate refits the naive readout and adds the full-data SIMEX correction (`tf.pilot.readout_ci`, the same convention as `tf.eval.aggregate`). A criterion whose input is missing (criterion 1 before J1) is *pending*: no model is chosen while the smallest candidate still has a pending criterion, and the report states the provisional choice if every pending AUROC passed or every one failed.

## 11. Grading audit (A4)

200 forced answers on dev are drawn uniformly at random (seed 595, equal shares across the three candidates, shuffled) from the R2 Base outputs; none of them is among the 100 answers used to choose the judge. Each answer's system grade is rebuilt as in the pipeline: alias match, then the code rules (cut off, prompt echo, refusal), then the stored judge verdict; the rebuilt counts equal R2's `forced_k_alias.npy` and `forced_k.npy` exactly. Labels are assigned blind. The report gives agreement with 90% Wilson CIs, Cohen's kappa, a breakdown by grading stage and every disagreement. Code: `tf.grading.audit`, `scripts/grading_audit.py`; files in `02_Data_and_Grading/grading_audit/`.
