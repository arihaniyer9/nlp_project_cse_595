# Step 9: final results

[Project overview](../README.md) | Before: [Step 8, probes and analysis](../08_Probes_and_Analysis/)

## Documents

| File | What it is |
|---|---|
| [`Final_Report.pdf`](Final_Report.pdf) | The final report (ACL format) |
| [`Slides.pdf`](Slides.pdf) | The presentation |

The same two files are also at the top level of the repository.

## Code and results

| File or folder | What it holds |
|---|---|
| [`final_results.json`](final_results.json) | Every condition on eval, including TAPS and the probe scores: regret and its split, readout coefficients, answer rates per threshold, hypothesis outcomes. Every number in the report's Table 1 comes from here |
| [`report/`](report/) | LaTeX sources of the report and `make_figures.py` |
| [`figures/`](figures/) | The report's figures as PNG |

To redraw the figures from the committed result files (CPU, a few seconds):

```bash
python 09_Final_Results/report/make_figures.py
```

## Final results

| Condition | Seeds | Regret [90% CI] | Probe AUROC | v | w |
|---|---|---|---|---|---|
| Untrained (Base) | | 0.141 [0.135, 0.147] | 0.820 | 0.13 | 0.18 |
| Base, recalibrated | | 0.140 [0.135, 0.145] | | | |
| RL | 2 | 0.100 [0.093, 0.108] | 0.827 | 0.28 | 0.30 |
| RL+Target | 2 | 0.102 [0.100, 0.105] | 0.842 | 0.28 | 0.32 |
| RL+Bonus | 2 | 0.065 [0.060, 0.070] | 0.838 | 0.44 | 0.44 |
| RL, 2 epochs | 1 | 0.087 [0.082, 0.091] | | 0.40 | 0.33 |
| TAPS (reference) | 1 | 0.051 [0.049, 0.054] | 0.838 | | |

![Regret per condition](figures/Figure_1_Regret.png)

![Knowing versus acting](figures/Figure_2_Knowing_vs_Acting.png)

![The Unknown loophole](figures/Figure_3_Unknown_Loophole.png)

![Training answer rate](figures/Figure_4_Training_Answer_Rate.png)
