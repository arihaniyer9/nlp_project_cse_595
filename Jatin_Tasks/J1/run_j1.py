"""j1 pilot probes as one script (same steps as J1_Pilot_Probes.ipynb), for a colab cell: !python /content/run_j1.py [model ...]

needs /content/nlp_project_cse_595.zip and /content/r2_inputs.zip, and drive mounted. no restart needed: every step is its own process.
"""
import os
import subprocess
import sys
import time
import zipfile

OUT = "/content/drive/MyDrive/Jatin_Tasks/J1"
REPO = "/content/nlp_project_cse_595"
ALL = ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-4B"]  # 3b first: it decides the gate
models = sys.argv[1:] or ALL
short = lambda m: m.split("/")[-1]


def sh(cmd):
    print(">>", cmd, flush=True)
    p = subprocess.run(cmd, shell=True, executable="/bin/bash")
    assert p.returncode == 0, f"failed: {cmd}"


os.makedirs(OUT, exist_ok=True)
if not os.path.exists(f"{REPO}/scripts/fit_probes.py"):
    zipfile.ZipFile("/content/nlp_project_cse_595.zip").extractall("/content")
zipfile.ZipFile("/content/r2_inputs.zip").extractall(OUT)  # rohit's r2 count files
sh(f"cd {REPO} && python -c 'import tf' 2>/dev/null || (pip install -q -e . && pip uninstall -y -q torchao)")

for m in models:
    base, prior = f"{OUT}/base-{short(m)}", f"{OUT}/prior/{short(m)}"
    t0 = time.time()
    if not os.path.exists(f"{base}/probes/states_probe_dev.npy"):
        sh(f"cd {REPO} && WANDB_MODE=disabled python scripts/cache_probes.py --base --splits train dev --set model.name={m} output_root='{OUT}'")
    print(f"{short(m)} states cached ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if not os.path.exists(f"{base}/probes/auroc_by_layer.csv"):
        sh(f"cd {REPO} && WANDB_MODE=disabled python scripts/fit_probes.py --dev-only --run-dir '{base}' --train-k '{prior}/base_train_k.npy' --set model.name={m}")
    print(f"{short(m)} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
