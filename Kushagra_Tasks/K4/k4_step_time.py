"""Task K4: seconds per training step for one candidate model.

Builds the repo's Trainer exactly as scripts/train.py does (vLLM generation + LoRA training on one GPU),
then:
  1. finds the largest micro-batch that fits in memory (tries the --mb list from large to small; the
     default list depends on GPU memory; if none fits, retries with gradient checkpointing on),
  2. runs --steps full training steps with it and times each part (generation, learning, vLLM sync).

The RL+Target condition is timed because it does the most work per step (RL plus the decision-token
BCE pass with gradients); RL and RL+Bonus are slightly cheaper.

The base prior (outputs/prior/base_prior.json, task R2) only changes reward labels, not the amount of
work, so a Beta(1, 1) placeholder is used for timing.

Usage (called from the K4 notebook):
  python k4_step_time.py --model Qwen/Qwen2.5-3B-Instruct --repo /content/nlp_project_cse_595 --out <results dir>

Writes <out>/k4_<model>_<gpu>.json and <out>/<gpu>/<model>/step_time.json ({"sec_per_step": ...}, the
format scripts/pilot.py reads). Results are kept per GPU type (e.g. L4 and A100-40GB), so both can be measured.
"""
import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback


def gpu_tag(name: str, total_gb: float) -> str:
    """Short GPU label used in file names, e.g. L4, A100-40GB, A100-80GB."""
    for key in ("H100", "A100", "L4", "T4", "V100", "A10"):
        if key in name:
            return f"{key}-{round(total_gb / 8) * 8}GB" if key in ("A100", "H100", "V100") else key
    return name.replace(" ", "_")


def auto_micro_batches(total_gb: float) -> str:
    """Largest-first list of micro-batches to try; bigger GPUs start higher (fewer, larger passes are faster)."""
    if total_gb >= 70:
        return "128,64,32,16,8,4,2,1"
    if total_gb >= 35:
        return "64,32,16,8,4,2,1"
    return "32,16,8,4,2,1"


def gpu_used_gb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split(",")
    return round(int(out[0]) / 1024, 2), round(int(out[1]) / 1024, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mb", default="auto", help="micro-batch sizes to try, largest first; auto = by GPU memory")
    ap.add_argument("--steps", type=int, default=3, help="timed steps after the first (warm-up) step")
    ap.add_argument("--condition", default="rl_target", help="config to time: rl, rl_target, rl_bonus")
    args = ap.parse_args()

    os.chdir(args.repo)
    sys.path.insert(0, os.path.join(args.repo, "src"))
    import torch
    import vllm

    from tf.config import load_config, parse_overrides
    from tf.train.loop import Trainer
    from tf.train.model import enable_gradient_checkpointing

    short = args.model.split("/")[-1]
    total_gb = gpu_used_gb()[1]
    tag = gpu_tag(torch.cuda.get_device_name(0), total_gb)
    step_dir = os.path.join(args.out, tag, short)
    os.makedirs(step_dir, exist_ok=True)
    out_file = os.path.join(args.out, f"k4_{short}_{tag}.json")
    work = f"/content/k4_work_{short}"                       # local disk; deleted at the start of every run
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    prior = os.path.join(work, "placeholder_prior.json")
    json.dump({"alpha": 1.0, "beta": 1.0}, open(prior, "w"))

    mbs = [int(x) for x in (auto_micro_batches(total_gb) if args.mb == "auto" else args.mb).split(",")]
    cfg = load_config(f"configs/{args.condition}.yaml", parse_overrides([
        f"model.name={args.model}", f"run_name=k4_{short}", f"output_root={work}/outputs",
        f"generation.adapter_sync_dir={work}/live", f"train.prior_path={prior}", f"train.micro_batch={mbs[0]}",
    ]))

    R = {"model": args.model, "condition": args.condition, "gpu": torch.cuda.get_device_name(0), "gpu_tag": tag,
         "gpu_total_gb": total_gb, "micro_batches_tried": mbs, "vllm": vllm.__version__, "torch": torch.__version__,
         "dtype": cfg.model.dtype, "gpu_memory_utilization": cfg.generation.gpu_memory_utilization,
         "answers_per_step": cfg.train.questions_per_step * (cfg.train.forced_per_question
                                                             + len(cfg.train.train_thresholds) * cfg.train.rollouts_per_group),
         "attempts": [], "steps": []}

    def save():
        json.dump(R, open(out_file, "w"), indent=1)

    print(">>>", {k: R[k] for k in ("model", "condition", "gpu_tag", "micro_batches_tried", "vllm")}, flush=True)

    # 1. Build the trainer (training model + vLLM next to it)
    try:
        t0 = time.time()
        trainer = Trainer(cfg, use_wandb=False)
        R["setup_seconds"] = round(time.time() - t0)
        print(f">>> trainer ready in {R['setup_seconds']}s, GPU used {gpu_used_gb()[0]} GB", flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        R["verdict"] = f"trainer did not start: {type(e).__name__}: {e}"
        save()
        print(f"\nK4_FAILED: {R['verdict']}", flush=True)
        sys.exit(1)

    def one_step(i):
        m = trainer.step(i)
        t = time.time()
        trainer._sync_vllm(i + 1)
        m["train/sync_seconds"] = time.time() - t
        return m

    # 2. Largest micro-batch that fits (first step also serves as warm-up)
    step_idx, chosen = 0, None
    for use_gc in (False, True):
        if use_gc:
            enable_gradient_checkpointing(trainer.model)
        for mb in mbs:
            cfg.train.micro_batch = mb
            try:
                m = one_step(step_idx)
                step_idx += 1
                R["attempts"].append({"micro_batch": mb, "gradient_checkpointing": use_gc, "fits": True,
                                      "peak_train_mem_gb": round(m.get("train/peak_mem_gb", 0), 2)})
                chosen = (mb, use_gc)
                print(f">>> micro_batch {mb}{' + checkpointing' if use_gc else ''}: fits "
                      f"(peak {m.get('train/peak_mem_gb', 0):.1f} GB in the training process)", flush=True)
                break
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if not isinstance(e, torch.OutOfMemoryError) and "out of memory" not in str(e).lower() \
                        and "ALLOC_FAILED" not in str(e):
                    raise
                R["attempts"].append({"micro_batch": mb, "gradient_checkpointing": use_gc, "fits": False})
                print(f">>> micro_batch {mb}{' + checkpointing' if use_gc else ''}: out of memory", flush=True)
                trainer.opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
            save()
        if chosen:
            break
    if not chosen:
        R["verdict"] = "no micro-batch fits, even with gradient checkpointing"
        save()
        print(f"\nK4_FAILED: {R['verdict']}", flush=True)
        sys.exit(1)
    R["micro_batch"], R["gradient_checkpointing"] = chosen

    # 3. Timed steps
    max_used = 0.0
    for _ in range(args.steps):
        m = one_step(step_idx)
        step_idx += 1
        max_used = max(max_used, gpu_used_gb()[0])
        s = {"step_seconds": round(m["train/step_seconds"] + m["train/sync_seconds"], 1),
             "gen_seconds": round(m["train/gen_seconds"], 1),
             "learn_seconds": round(m["train/step_seconds"] - m["train/gen_seconds"], 1),
             "sync_seconds": round(m["train/sync_seconds"], 1),
             "peak_train_mem_gb": round(m.get("train/peak_mem_gb", 0), 2),
             "reward_mean": round(m["train/reward_mean"], 3)}
        R["steps"].append(s)
        print(">>> step:", s, flush=True)
        save()

    def mean(k):
        return round(sum(s[k] for s in R["steps"]) / len(R["steps"]), 1)

    R["sec_per_step"] = mean("step_seconds")
    R["breakdown"] = {k: mean(k) for k in ("gen_seconds", "learn_seconds", "sync_seconds")}
    R["peak_train_mem_gb"] = max(s["peak_train_mem_gb"] for s in R["steps"])
    R["gpu_used_total_gb"] = max_used
    R["hours_per_250_steps"] = round(R["sec_per_step"] * 250 / 3600, 2)
    R["verdict"] = "ok"
    save()
    json.dump({"sec_per_step": R["sec_per_step"], "model": args.model, "gpu": R["gpu"], "condition": args.condition,
               "micro_batch": R["micro_batch"], "gradient_checkpointing": R["gradient_checkpointing"],
               "backend": cfg.generation.backend, "note": "K4, Colab Pro; placeholder prior (does not affect timing)"},
              open(os.path.join(step_dir, "step_time.json"), "w"), indent=1)
    print(f"\nK4_OK: {R['sec_per_step']} s/step (micro-batch {R['micro_batch']}"
          f"{', checkpointing' if R['gradient_checkpointing'] else ''}) -> {R['hours_per_250_steps']} h per 250-step run", flush=True)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
