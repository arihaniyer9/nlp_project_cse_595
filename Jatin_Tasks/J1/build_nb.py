"""builds J1_Pilot_Probes.ipynb (run: python build_nb.py)."""
import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# J1: pilot probes (gate g1, criterion 1)

for each candidate (untrained base model), on dev only:
1. forced answers on train (8 per question, alias graded) and dev (32 per question)
2. judge regrade of the dev answers (same judge as r2)
3. hidden states at the last token of the probe prompt, train and dev
4. one logistic probe per layer, dev auroc per layer -> `base-<model>/probes/auroc_by_layer.csv`

every step skips itself if its output exists, so after a disconnect just run the notebook again.
steps: runtime -> change runtime type -> l4 gpu. part 0 -> part 1 (restarts) -> part 0 again -> parts 2-5.
""")
code('''
# part 0: settings and drive (re-run after every restart)
OUT = "/content/drive/MyDrive/Jatin_Tasks/J1"
REPO = "/content/nlp_project_cse_595"
ZIP = "/content/nlp_project_cse_595.zip"   # upload the repo zip to /content (file panel)
CANDIDATES = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen3-4B"]
JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"

import os, subprocess, json, re
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(OUT, exist_ok=True)
q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
assert q, "no gpu attached (runtime -> change runtime type -> l4)"
print("gpu:", q)

def short(m): return m.split("/")[-1]
def base_dir(m): return f"{OUT}/base-{short(m)}"
def prior_dir(m): return f"{OUT}/prior/{short(m)}"
def run(cmd):
    """run a step as its own process (vllm needs a clean gpu), print its output, stop if it fails."""
    print(">>", cmd, flush=True)
    noise = re.compile(r"^(\([A-Za-z]+ pid=[0-9]+\) )?(INFO|WARNING)|^W[0-9]{4}|it/s\]")
    p = subprocess.Popen(f"cd {REPO} && WANDB_MODE=disabled {cmd}", shell=True, executable="/bin/bash",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if not noise.search(line):
            print(line, end="", flush=True)
    assert p.wait() == 0, f"step failed (exit {p.returncode}): {cmd}"
''')
md("## part 1: code and install (once per session)\nupload `nlp_project_cse_595.zip` to `/content` first. the second cell restarts the session on purpose, then re-run part 0.")
code('''
import zipfile, shutil
assert os.path.exists(ZIP), "upload nlp_project_cse_595.zip to /content first"
shutil.rmtree(REPO, ignore_errors=True)
with zipfile.ZipFile(ZIP) as z:
    z.extractall("/content")
assert os.path.exists(f"{REPO}/scripts/fit_probes.py")
''')
code('''
%cd {REPO}
!pip install -q -e ".[dev,gpu]" 2>&1 | tail -3
!pip uninstall -y -q torchao
!python -c "import tf, vllm; print('install ok, vllm', vllm.__version__)"
import os; os.kill(os.getpid(), 9)   # restart the session
''')
md("## part 2: forced answers on train (8 each) and dev (32 each)")
code('''
for m in CANDIDATES:
    if not os.path.exists(f"{prior_dir(m)}/base_train_k.npy"):
        run(f"python scripts/fit_prior.py --set model.name={m} --out '{prior_dir(m)}/base_prior.json'")
    if not os.path.exists(f"{base_dir(m)}/eval_dev/forced_responses.json"):
        run(f"python scripts/evaluate.py --base --split dev --skip-utility --set model.name={m} output_root='{OUT}'")
''')
md("## part 3: judge regrade of the dev answers (alias-only counts stay in forced_k_alias.npy)")
code('''
dirs = [f"{base_dir(m)}/eval_dev" for m in CANDIDATES if not os.path.exists(f"{base_dir(m)}/eval_dev/judge_meta.json")]
if dirs:
    run("python scripts/judge.py --judge-model " + JUDGE_MODEL + " --eval-dir " + " ".join(f"'{d}'" for d in dirs))
else:
    print("dev answers already judged")
''')
md("## part 4: cache hidden states (train and dev, all layers)")
code('''
for m in CANDIDATES:
    if not os.path.exists(f"{base_dir(m)}/probes/states_probe_dev.npy"):
        run(f"python scripts/cache_probes.py --base --splits train dev --set model.name={m} output_root='{OUT}'")
''')
md("""
## part 5: fit probes per layer (cpu) and write the gate input
set `LAYERS = None` for all layers (the preregistered protocol). a subset such as `list(range(0, 40, 2))` is faster and
only lower-bounds the best-layer auroc, so a pass on a subset is a pass.
""")
code('''
LAYERS = None
import time
for m in CANDIDATES:
    if os.path.exists(f"{base_dir(m)}/probes/auroc_by_layer.csv"):
        print("done already:", m); continue
    t0 = time.time()
    layers = "" if LAYERS is None else "--layers " + " ".join(map(str, LAYERS))
    run(f"python scripts/fit_probes.py --dev-only {layers} --run-dir '{base_dir(m)}' --train-k '{prior_dir(m)}/base_train_k.npy' --set model.name={m}")
    print(f"{short(m)} fitted in {(time.time() - t0) / 60:.1f} min")
''')
code('''
import pandas as pd
for m in CANDIDATES:
    p = f"{base_dir(m)}/probes/auroc_by_layer.csv"
    if os.path.exists(p):
        d = pd.read_csv(p); b = d.loc[d.dev_auroc.idxmax()]
        print(f"{short(m):24} best layer {int(b.layer):3d}  dev auroc {b.dev_auroc:.3f}  (gate needs >= 0.70)")
''')
md("**done -> runtime -> disconnect and delete runtime.**")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4"}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("J1_Pilot_Probes.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
