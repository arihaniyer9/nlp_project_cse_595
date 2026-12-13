# Report sources (ACL format)

[Step 9 overview](../README.md)

| File | What it is |
|---|---|
| `main.tex` | The report (`\usepackage[final]{acl}`) |
| `references.bib` | Bibliography |
| `acl.sty`, `acl_natbib.bst` | Official style files from https://github.com/acl-org/acl-style-files |
| `figures/*.pdf` | Figures, drawn by `make_figures.py` |
| `make_figures.py` | Draws every figure from committed result files only: `09_Final_Results/final_results.json`, `08_Probes_and_Analysis/behavioral_check/results_behavioral.json`, `08_Probes_and_Analysis/probes/auroc_vs_base.json`, `08_Probes_and_Analysis/probe_policy/results_probe_policy.json`, and the training logs (`metrics.jsonl`) of the core runs and the KL check |

To draw the figures, from the repository root: `python 09_Final_Results/report/make_figures.py`. It writes the PDFs
here and PNG copies to `09_Final_Results/figures/`.

To compile: on Overleaf, upload a zip of this folder (main document `main.tex`, pdfLaTeX). Locally:
`pdflatex main && bibtex main && pdflatex main && pdflatex main`.

Every number in the report comes from [`../../07_Evaluation/results.json`](../../07_Evaluation/results.json),
[`../final_results.json`](../final_results.json) and the files in
[`../../08_Probes_and_Analysis/`](../../08_Probes_and_Analysis/).
