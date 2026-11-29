# Issues in the Repo

Issues found while working on K1–K5 and the A2 prompt review, starting from commit `1067d8b`. Fixes are on the branch `Kushagra_Task`; prompt and grading changes are also recorded as Deviations in [PREREGISTRATION.md](../PREREGISTRATION.md), and results are in [docs/RUNBOOK.md](../docs/RUNBOOK.md).

Last updated: 2026-11-29. 6 open, 14 fixed, 4 documented or handled.

## Open (need a decision or a fix)

| # | Issue | Where | Status |
|---|---|---|---|
| 15 | The probes use probe-prompt states but predict forced-prompt correctness; the forced prompt (also without t) could be used instead | design | **Open, for discussion**; not changed |
| 16 | vLLM on V100 (the original cluster plan) is untested; current vLLM builds use CUDA 13 | environment | **Open**; verified on L4 only |
| 19 | **Abstention collapse in the RL condition** (K3 run: Qwen2.5-1.5B, `configs/rl.yaml`, lr 2e-5, β = 0). Answer rate went from 16–23% at step 1 to 0% at every threshold by step 6. After that every rollout is "UNKNOWN" (reward 0), so all advantages and the gradient are exactly 0, and training cannot recover. This is the failure described by Che et al. (2026) in the proposal. Reward "rises" from −0.06 to 0 only because of the collapse. | training dynamics / design | **Open: needs team discussion** before the core runs. Checked 2026-11-19: `rl_target` on the same model does **not** collapse (answer rate ~27% in the last 5 steps). 2026-11-23 (J2): plain RL also collapses on Qwen2.5-3B (0.30 → 0.00 within 20 steps), RL+Target does not. 2026-11-26 (K3 run 3, Qwen2.5-3B, lr 1e-5, 30 steps): no full collapse, but the answer rate still slides from 0.34 to ~0.08 (steps 11–22) and only partly recovers (~0.15–0.19); 78–96% of groups have zero advantage. 2026-11-26 (K5): RL+Bonus with δ₀ = 0.1 collapses too (0 answers from step 16). 2026-11-27: 30-step KL check (`configs/checks/rl_kl_check.yaml`, KL scaled to match 0.04 in TRL, decision token included; results in `K3/results/run4_Qwen2.5-3B_rl_kl_check/`): no slide, mean answer rate 0.33 over steps 11–20 against 0.08 without KL, still falling with t; one seed and 30 steps, so a later collapse is not ruled out. **Decided 2026-11-29:** the same KL term in RL, RL+Target, RL+Bonus and the 2-epoch run (`configs/rl.yaml`, Deviation); stays open until the 50-step K6 sweeps confirm that it holds. |
| 21 | Qwen2.5-1.5B Base shows no decrease in answer rate with t at step 1 of either K3 run (13–23% across t), and 20 steps of RL+Target don't create one | pilot (Gate G1 criterion 3) | **Open, pilot finding**: R3's readout fit (v > 0) is the real test |
| 24 | **Calibrated RL+Bonus δ is far larger than the task reward** (K5, Qwen2.5-3B, λ = 0.3). δ = δ₀ · mean\|g_BCE\| / mean\|g_bonus\| gives 53 at step 1, ~56 over steps 1–5 (before the collapse) and 241 over all 30 steps (the collapse makes g_bonus 0). The size comes from the matching rule: the Dr. GRPO loss is divided by max_new_tokens × rollouts (32 × 1,024), while the BCE is averaged over 128 pairs. With δ ≈ 55 and a task reward of at most 0.8, the bonus dominates the reward, so RL+Bonus mostly learns to copy the labels y. | design (`docs/DESIGN.md` δ calibration, `tf.train.calibrate_delta`) | **Open: needs team decision** before K6: use δ ≈ 55 as specified, change the matching rule (Deviation), or make RL+Bonus secondary. δ config not added yet. 2026-11-29: δ ≈ 55 is expected from the matching rule (λ·BCE in RL+Target is just as large against the task reward on the decision token), so keep the rule. K5 is rerun with the KL term, which should avoid the collapse and give δ from all 30 steps. |
| 22 | A4 audit (2026-11-22): grading agrees with hand labels on 97.5% of 200 answers but overstates accuracy by ~1.5 points. Alias "contains" match accepts multi-answer responses that include the gold answer (2/200), and the judge accepted 2 related-but-wrong answers. | grading (`alias.py`, judge prompt) | **Open, for discussion** (Arihan): option to send alias matches that list several answers (" and ", "&", " or ", "/") to the judge instead; a change is a Deviation and must be checked on fresh answers |

## Fixed

| # | Issue | Where | Status |
|---|---|---|---|
| 23 | With `--layers`, `fit_probes.py` used the position of the best layer within the fitted subset as a layer number: `summary.json` reported `best_layer` 0 for the J3 TAPS run (really layer 28), and the transfer check read layer 0 (the embedding, identical for every question), giving 0.501 at every t. `scripts/steer.py` reads `best_layer`, so steering would also have used the wrong layer. Probe fits, dev/eval AUROCs and the TAPS selector were unaffected. | `scripts/fit_probes.py` | **Fixed** 2026-11-24 by Arihan (original layer numbers, `layers_fitted` in the summary, test `tests/test_fit_probes_script.py`); J3 transfer AUROCs need a rerun of `fit_probes.py` on the cached states |
| 9 | `load_questions` returned every matching TriviaQA row, so questions repeated (dev: 1,796 rows for 1,000 IDs) | `src/tf/data/splits.py` | **Fixed** 2026-11-19 by Rohit (`select_split_rows`: one row per ID); split ID files were unaffected |
| 10 | `tests/test_figures.py::test_fixture_matches_generator` failed with Colab's newer numpy/pandas | figures | **Fixed** 2026-11-21 by Arihan: the fixture is compared with a float tolerance |
| 17 | Gold alias "Beyonc": TriviaQA deleted the é (not just the accent); it is the only gold answer of 3 split questions (train, dev, eval), so "Beyoncé" failed alias matching. Other accented gold values (17) match with or without accents. | grading | **Fixed** 2026-11-21 by Arihan: repaired alias via `ALIAS_REPAIRS` (Deviation recorded) |
| 1 | Micro-batch hardcoded to 32; doesn't fit next to vLLM on a 24 GB GPU for the larger candidates | `loop.py` | **Fixed** (`train.micro_batch`; per-model value from K4) |
| 2 | Full-sequence, full-vocabulary fp32 logits in `completion_logprobs` (most of the training memory) | `losses.py` | **Fixed** (completion positions only) |
| 3 | Live adapters saved every step and never deleted (~20–30 GB per run) | `loop.py` | **Fixed** (keep newest two) |
| 4 | Non-atomic `state.pt`: a kill mid-save could make resume load a broken checkpoint | `model.py` | **Fixed** |
| 5 | `float(loss)` on a tensor that requires grad (warning every step) | `loop.py` | **Fixed** |
| 6 | m_q (H3) measured on a prompt that never offers UNKNOWN | `answer_probs.py` | **Fixed** (abstain-option prompt; Deviation recorded) |
| 7 | Forced prompt doesn't ask for a guess, so p-hat is biased by refusals | `prompts/forced.txt` | **Fixed** (Deviation recorded) |
| 8 | Abstention grading is case/format-sensitive | `alias.py` | **Fixed** (Deviation recorded) |
| 18 | vLLM sampling used one seed for all prompts in a call, so samples were correlated across thresholds/questions | `generate.py` | **Fixed** (per-prompt seeds) |
| 20 | The K3 notebook's checks first reported "reward rises: PASS" and "no degenerate outputs: PASS" for this collapsed run | K3 notebook | **Fixed**: a "no abstention collapse" check was added, and "reward rises" fails when the run collapsed |

## Documented or handled

| # | Issue | Where | Status |
|---|---|---|---|
| 11 | Colab's preinstalled `torchao` breaks `import peft` | environment | **Documented** in the RUNBOOK; the notebooks uninstall it |
| 12 | Results/checkpoints under `outputs/` are on Colab's local disk, which is wiped when a session ends | environment | **Handled by config**: `output_root` on Drive, `generation.adapter_sync_dir` on local disk (K3 notebook) |
| 13 | W&B is now CoreWeave Forge and public signup is disabled | logging | **Documented**; `RunLogger` already falls back to `metrics.jsonl` |
| 14 | Qwen3-4B almost never says UNKNOWN on the threshold prompt (4%, vs 61–71% for Qwen2.5), with chatty answers | model behaviour | **Pilot finding** for Gate G1; no code change |
