"""builds J1_Pilot_Probes.ipynb (run: python build_nb.py)."""
import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# J1: pilot probes (gate g1, criterion 1)

for each candidate (untrained base model), on dev only. reuses rohit's r2 outputs, so nothing is regenerated:
- train targets: `prior/<model>/base_train_k.npy` (8 forced answers per train question, alias graded)
- dev targets: `base-<model>/eval_dev/forced_k.npy` (32 forced answers per dev question, alias + judge)

this notebook caches the hidden states (train and dev, all layers, probe prompt), fits one probe per layer and writes
`base-<model>/probes/auroc_by_layer.csv`, which `scripts/pilot.py` reads for gate criterion 1.

steps: runtime -> change runtime type -> l4 gpu. upload `nlp_project_cse_595.zip` and `r2_inputs.zip` to /content.
part 0 -> part 1 (restarts) -> part 0 again -> parts 2-4. every step skips itself if its output exists.
""")
code('''
# part 0: settings and drive (re-run after every restart)
OUT = "/content/drive/MyDrive/Jatin_Tasks/J1"
REPO = "/content/nlp_project_cse_595"
CANDIDATES = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen3-4B"]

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
    """run a step as its own process, print its output, stop if it fails."""
    print(">>", cmd, flush=True)
    p = subprocess.Popen(f"cd {REPO} && WANDB_MODE=disabled {cmd}", shell=True, executable="/bin/bash",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    assert p.wait() == 0, f"step failed (exit {p.returncode}): {cmd}"
''')
md("## part 1: code and install (once per session)\nthe second cell restarts the session on purpose; then re-run part 0. vllm is not needed here (forward passes only).")
code('''
import zipfile, shutil
for z in ["/content/nlp_project_cse_595.zip", "/content/r2_inputs.zip"]:
    assert os.path.exists(z), f"upload {z} first"
shutil.rmtree(REPO, ignore_errors=True)
with zipfile.ZipFile("/content/nlp_project_cse_595.zip") as z:
    z.extractall("/content")
with zipfile.ZipFile("/content/r2_inputs.zip") as z:   # rohit's r2 count files, copied next to our outputs
    z.extractall(OUT)
assert os.path.exists(f"{REPO}/scripts/fit_probes.py")
print(sorted(os.listdir(OUT)))
''')
code('''
%cd {REPO}
!pip install -q -e ".[dev]" 2>&1 | tail -3
!pip uninstall -y -q torchao
!python -c "import tf, torch, transformers, peft; print('install ok', torch.__version__, transformers.__version__)"
import os; os.kill(os.getpid(), 9)   # restart the session
''')
md("## part 2: cache hidden states (train 8000 + dev 1000, all layers)")
code('''
for m in CANDIDATES:
    if not os.path.exists(f"{base_dir(m)}/probes/states_probe_dev.npy"):
        run(f"python scripts/cache_probes.py --base --splits train dev --set model.name={m} output_root='{OUT}'")
''')
md("""
## part 3: fit probes per layer (cpu) and write the gate input
`LAYERS = None` fits all layers (the preregistered protocol). a subset such as `list(range(0, 40, 2))` is faster and can
only lower the best-layer auroc, so a pass on a subset is a pass.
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
md("## part 4: result")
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
