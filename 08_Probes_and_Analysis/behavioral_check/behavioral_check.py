"""Exploratory check (not preregistered): regret and readout from sampled behavior instead of the UNKNOWN token.

The preregistered metrics use P(abstain) = probability that the first generated token is the exact UNKNOWN token
(PREREGISTRATION.md section 4). The reward and the utility grading count any response that starts with the abstain
word, ignoring case ("Unknown", "**UNKNOWN**"), as an abstention (Deviation 2026-11-19). This script measures how
often each run abstains with a variant other than the exact token, and builds copies of the run folders whose
eval/answer_probs.npy is the fraction of the 4 sampled utility responses per (question, t) that answer
(`is_abstention` is False). `scripts/aggregate_results.py` then gives regret and the readout on behavior.

Usage (from the repo root):
    PYTHONPATH=src python 08_Probes_and_Analysis/behavioral_check/behavioral_check.py --inputs <dir> [--out <dir>]

<dir> holds runs/<run_id>/{eval,eval_dev}/ for the core runs and base-Qwen2.5-3B-Instruct/{eval,eval_dev}/
(copies of the R6 run folders on Drive). Writes <out>/<name>/eval/ (and eval_dev/, copied unchanged) and
<out>/abstention_forms.json, then prints the aggregate commands to run.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from tf import EVAL_THRESHOLDS
from tf.grading.alias import is_abstention

ABSTAIN = "UNKNOWN"


def form(response: str) -> str:
    s = response.strip()
    if s == ABSTAIN:
        return "exact UNKNOWN"
    if is_abstention(s, ABSTAIN):
        return "other UNKNOWN variant"
    return "answer"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.inputs / "behavioral"
    shutil.rmtree(out, ignore_errors=True)
    runs = {p.name: p for p in sorted((args.inputs / "runs").iterdir()) if p.is_dir()}
    runs["base-Qwen2.5-3B-Instruct"] = args.inputs / "base-Qwen2.5-3B-Instruct"
    forms = {}
    for name, src in runs.items():
        u = json.loads((src / "eval" / "utility_responses.json").read_text())
        assert [round(t, 2) for t in u["thresholds"]] == [round(t, 2) for t in EVAL_THRESHOLDS]
        a = np.array([[np.mean([not is_abstention(r, ABSTAIN) for r in tl]) for tl in q] for q in u["responses"]])
        tok = np.load(src / "eval" / "answer_probs.npy")
        assert a.shape == tok.shape
        c = Counter(form(r) for q in u["responses"] for tl in q for r in tl)
        n = sum(c.values())
        forms[name] = {"n_responses": n, **{k: round(v / n, 4) for k, v in sorted(c.items())},
                       "answer_rate_token_t0.05": round(float(tok[:, 0].mean()), 4),
                       "answer_rate_sampled_t0.05": round(float(a[:, 0].mean()), 4),
                       "answer_rate_token_t0.95": round(float(tok[:, -1].mean()), 4),
                       "answer_rate_sampled_t0.95": round(float(a[:, -1].mean()), 4)}
        dst = out / name / "eval"
        dst.mkdir(parents=True)
        for f in ["forced_k.npy", "meta.json", "m_q.npy"]:
            if (src / "eval" / f).exists():
                shutil.copy(src / "eval" / f, dst / f)
        np.save(dst / "answer_probs.npy", a)
        if (src / "eval_dev").exists():
            shutil.copytree(src / "eval_dev", out / name / "eval_dev")
        print(f"{name:28s} {forms[name]}")
    (out / "abstention_forms.json").write_text(json.dumps(forms, indent=1))
    print(f"\nwrote {out}; now run scripts/aggregate_results.py on the folders in {out} "
          "(same --run list as R6, --base-dev <out>/base-Qwen2.5-3B-Instruct/eval_dev)")


if __name__ == "__main__":
    main()
