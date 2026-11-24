I have modified few task workflows to essentially a sequence of handoffs and a lot of stuff are not detached and we should be able to do simultaneously.

## **Next task execution flow**

1. **Pre-run preparation**
   - Kushagra: K5, calibrate RL+Bonus.
   - Rohit: R4, prepare regret evaluation.
   - Rohit: R5, finalize hypotheses and preregistration.

   These can happen in parallel.
2. **Parameter selection**
   - Kushagra: K6, run parameter sweeps.
   - Select the best configurations for all experiments.

   Needs K5, R4, J2 and K3.
3. **Main training runs**
   - Kushagra: K7, launch all core experiments.
   - Arihan: K8, monitor runs and ensure checkpoints are ready.

   R5 preregistration must be complete before core results are generated.
4. **Parallel evaluation**

   Once checkpoints are ready, rohit and jatin can work simultaneously:
   - Rohit: R6, evaluate models and generate `results.json`.
   - Jatin: J4, run probes, calculate AUROC and check transfer performance.
5. **Follow-up analysis**
   - Jatin: J5, steering experiments using J4 results.
   - Rohit: R7, final hypothesis testing using R6 and J4.

   J5 and R7 can overlap, provided their respective inputs are ready.

6. **Final deliverables**
   - team: A5, figures.
   - team: A6, presentation slides.
   - team: A7, final research report.

   Final report deadline: December 16.

## **Who is waiting on whom?**

| Person   | Needs to receive | Before doing        |
| -------- | ---------------- | ------------------- |
| Kushagra | R4 + J2 + K3     | K6                  |
| Kushagra | K6               | K7                  |
| Arihan   | K7               | K8                  |
| Jatin    | K8               | J4                  |
| Rohit    | K8 + R4          | R6                  |
| Jatin    | J4               | J5                  |
| Rohit    | R6 + J4 + R5     | R7                  |
| Everyone | R6               | Final figures in A5 |
| Everyone | A5 + R7          | A6                  |
| Everyone | A6 + R7          | A7                  |

**The most important thing to understand:**

Kushagra needs to finish training first. Arihan confirms that the checkpoints are ready. Then Rohit and me can work in parallel. Once both our evaluations are ready, Rohit completes the final hypothesis testing. After that, the team can finalize the slides and report.
