# Exploratory: regret from sampled behavior (RL+Target abstains with "Unknown")

[Step 8 overview](../README.md)

Not preregistered. The preregistered results stay those in `07_Evaluation/results.json`.

## Why

The preregistered metrics (regret, its decomposition, the decision readout) use P(abstain) = the probability that the first generated token is the exact `UNKNOWN` token (PREREGISTRATION §4). The reward and the utility grading count any response that starts with the abstain word, ignoring case and leading markdown, as an abstention (`tf.grading.alias.is_abstention`, Deviation 2026-11-19). So "Unknown" earns the abstain reward but counts as *answering* in the token-based metrics.

The RL+Target loss (λ · BCE on P(`UNKNOWN`)) only constrains the exact token. RL+Target learned to abstain with "Unknown": it can follow the target loss by lowering P(`UNKNOWN`) and still abstain, and collect the reward, through the variant.

## Abstention forms in the sampled eval responses

4 responses per (question, t), 2,000 eval questions × 10 thresholds = 80,000 per run (`abstention_forms.json`):

| Run | Exact `UNKNOWN` | Other variant ("Unknown", …) | Answer |
|---|---|---|---|
| Base | 0.594 | 0.033 | 0.373 |
| RL s0 / s1 | 0.703 / 0.659 | 0.046 / 0.056 | 0.251 / 0.285 |
| RL+Target s0 / s1 | 0.438 / 0.468 | **0.223 / 0.411** | 0.339 / 0.121 |
| RL+Bonus s0 / s1 | 0.513 / 0.618 | 0.052 / 0.021 | 0.436 / 0.361 |
| RL 2-epoch s0 | 0.619 | 0.049 | 0.331 |

Answer rate at t = 0.05, token-based vs sampled: RL+Target 0.67 vs 0.45 (s0) and 0.64 vs 0.17 (s1); every other run differs by at most 0.08.

## Regret on behavior

`eval/answer_probs.npy` replaced by the fraction of the 4 sampled responses that answer; everything else as in R6 (same runs, prior, B = 2,000; per seed B = 1,000). Only `answer_probs` changes, so p̂ and the bootstrap are unchanged.

| Condition | Regret, preregistered (token) | Regret, behavior | Behavior, seed 0 / seed 1 |
|---|---|---|---|
| Base | 0.141 [0.135, 0.147] | 0.136 [0.130, 0.143] | – |
| RL | 0.100 [0.093, 0.108] | 0.099 [0.093, 0.106] | 0.096 / 0.103 |
| RL+Target | 0.102 [0.100, 0.105] | **0.124 [0.104, 0.145]** | 0.106 / **0.143** |
| RL+Bonus | 0.065 [0.060, 0.070] | 0.063 [0.059, 0.067] | 0.062 / 0.063 |
| RL 2-epoch | 0.087 [0.082, 0.091] | 0.085 [0.080, 0.089] | – |

- On behavior RL+Target is **worse than RL**: regret difference +0.025 [0.003, 0.047] (token-based: +0.002 [−0.006, 0.009]). Its seed 1 is no better than Base.
- RL+Target's readout bias b is +1.30 on behavior (it abstains a lot) against −0.44 token-based.
- RL+Bonus is best under both measures and in both seeds; RL and RL 2-epoch barely change. RL+Bonus still shifts b against RL: −0.78 [−1.13, −0.40].

Token-based per-seed results (also exploratory; `results_token_seed*.json`): RL+Target 0.1025 / 0.1022, RL 0.0960 / 0.1046, RL+Bonus 0.0678 / 0.0625. The RL+Target seed-1 collapse does not show up in token-based regret, because the token metric does not see the "Unknown" abstentions.

## Caveats

- Behavior uses 4 samples per (question, t), so each a_q(t) is in {0, 0.25, 0.5, 0.75, 1}. Regret is linear in a_q(t), so this adds noise, not bias.
- The regret decomposition assumes answer quality is fixed across t (§14); that holds for the token-based a_q(t), not necessarily for samples.
- H1–H4 are decided on the preregistered metrics only. The hypothesis lines in `results_behavioral*.json` are printed by the same code and are not outcomes.

## Files

- `behavioral_check.py`: builds the behavior-based run folders and `abstention_forms.json` from copies of the R6 eval folders.
- `results_behavioral.json`, `results_behavioral_seed0.json`, `results_behavioral_seed1.json`: aggregation on behavior.
- `results_token_seed0.json`, `results_token_seed1.json`: preregistered (token) metrics per seed.
- `abstention_forms.json`: the table above, per run.
