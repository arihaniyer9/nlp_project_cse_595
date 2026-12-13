# Step 1: the proposal

[Project overview](../README.md) | After: [Step 2, data and grading](../02_Data_and_Grading/)

## Files

| File | What it is |
|---|---|
| [`Proposal.pdf`](Proposal.pdf) | The proposal as submitted |
| [`../PREREGISTRATION.md`](../PREREGISTRATION.md) | The frozen plan: data, conditions, metrics, hypotheses and decision rules, tagged `v-prereg` in git before any core run. Every later change is listed with its reason in its Deviations table |

## What we proposed

A model told to answer only above a confidence threshold *t* has to do two things: **know** how likely its
answer is to be correct, and **act** on that estimate by comparing it with *t*. Training can improve threshold
following, but a single score cannot say which of the two changed, or whether the model simply abstains more.

We proposed to train Qwen2.5-3B-Instruct in several ways that share one reward and to measure each trained model
at three levels, always on thresholds unseen in training:

- **Knowing:** linear probes on hidden states that predict whether the model's answer is correct.
- **Acting:** a logistic readout of the answer-or-abstain decision as a function of *t* and the model's own accuracy.
- **Overall:** regret against the ideal policy, split into miscalibration and inconsistency.

The training conditions were RL alone, RL plus a supervised loss on the decision (RL+Target), RL plus the same
label as a reward bonus (RL+Bonus), and an accuracy-only model whose abstentions a calibrated probe decides (TAPS).

## What we expected

- H1: if RL+Target beats RL, its gain comes from acting, with probe AUROC unchanged.
- H2: a reward bonus mainly shifts the abstention bias, while a supervised loss improves the decision rule itself.
- H3: recalibrating the untrained model with three parameters gets close to RL+Target.
- H4: training stated confidence instead helps less than half as much.

## What happened

Training lowered regret, and the change was mostly in acting, as expected. But RL+Target did not beat RL, so H1
could not be tested by its own rule, and none of the four hypotheses held as stated
([Step 9](../09_Final_Results/)). H4 was not run for lack of compute.
