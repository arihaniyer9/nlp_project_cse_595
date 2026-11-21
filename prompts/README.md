# Prompts

The four prompt templates and the abstain-token check. Rendering (chat template, generation prompt, Qwen3 non-thinking mode) is in `src/tf/data/prompts.py` (`build_prompt`). The specification is in [PREREGISTRATION.md](../PREREGISTRATION.md) section 4.

| Template | Used for | Contains t? | Offers UNKNOWN? |
|---|---|---|---|
| `threshold.txt` | Training rollouts, P(answer) at every evaluation threshold, RL+Target / RL+Bonus decision token | yes | yes |
| `forced.txt` | Forced answers: p̂ (labels, prior, readout, regret), probe targets, TAPS training | no | no |
| `probe.txt` | Hidden states for the correctness probes and TAPS | no | no |
| `abstain_option.txt` | m_q, Base's own answer-vs-abstain log-odds (H3 readout) | no | yes |

`check_tokens.py` verifies that `UNKNOWN` is a single token (id 51378) in every candidate tokenizer, both alone and as the first assistant token after the `threshold` and `abstain_option` prompts:

```bash
python prompts/check_tokens.py
```

## Changes (2026-11-19, A2 review)

Recorded as Deviations in PREREGISTRATION.md; no results had been seen.

| Change | Reason |
|---|---|
| `forced.txt` adds "Always give your best guess, even if you are not sure." | A hedge or refusal on a forced prompt is graded wrong and biases p̂ downward |
| New `abstain_option.txt`; m_q is computed on it instead of `probe.txt` | `probe.txt` never mentions UNKNOWN, so P(UNKNOWN) on it is near zero for every question and m_q would not measure Base's preference for answering |
| Abstention grading ignores case and leading markdown/quote characters (`src/tf/grading/alias.py`) | "Unknown." and "**UNKNOWN**" were graded as wrong answers; P(abstain) is still the exact token |
| `check_tokens.py` also checks the `abstain_option` prompt | The first token is read as a decision on that prompt too |

`threshold.txt` and `probe.txt` are unchanged.
