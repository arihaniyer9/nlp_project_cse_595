"""Task K1: does vLLM work the way our trainer uses it?

Copies the setup in tf.train.loop.Trainer exactly:
  1. load the training model (base + LoRA) on the GPU with the repo's load_policy
  2. start vLLM next to it with the repo's VLLMGenerator (same GPU, gpu_memory_utilization from the config)
  3. save the LoRA add-on and hot-load it into vLLM (the trainer does this every step)
Then it checks that hot-loading really uses the new weights, and times one training step of generation.

Usage (called from the K1 notebook):
  python k1_vllm_test.py --model Qwen/Qwen2.5-3B-Instruct --repo /content/nlp_project_cse_595 --out <results dir>

Writes <out>/k1_<model>.json, saving after every stage so a crash still leaves partial results.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback


def gpu_used_gb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split(",")
    return round(int(out[0]) / 1024, 2), round(int(out[1]) / 1024, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mem", type=float, default=None, help="override generation.gpu_memory_utilization (config default 0.45)")
    args = ap.parse_args()

    os.chdir(args.repo)
    sys.path.insert(0, os.path.join(args.repo, "src"))
    os.makedirs(args.out, exist_ok=True)

    import peft
    import torch
    import transformers
    import vllm

    from tf import TRAIN_THRESHOLDS
    from tf.config import load_config, parse_overrides
    from tf.data.prompts import build_prompt
    from tf.data.splits import load_questions
    from tf.train.generate import HFGenerator, make_generator
    from tf.train.model import load_policy, load_tokenizer

    short = args.model.split("/")[-1]
    out_file = os.path.join(args.out, f"k1_{short}.json")
    adapter_root = f"/content/k1_adapters_{short}"       # local disk, not Drive
    shutil.rmtree(adapter_root, ignore_errors=True)

    overrides = [f"model.name={args.model}"]
    if args.mem is not None:
        overrides.append(f"generation.gpu_memory_utilization={args.mem}")
    cfg = load_config("configs/base.yaml", parse_overrides(overrides))
    mem = cfg.generation.gpu_memory_utilization

    R = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "gpu_total_gb": gpu_used_gb()[1],
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "versions": {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__, "python": sys.version.split()[0]},
        "dtype": cfg.model.dtype,
        "gpu_memory_utilization": mem,
        "stages": {},
    }

    def save():
        with open(out_file, "w") as f:
            json.dump(R, f, indent=1)

    def stage(name, value):
        R["stages"][name] = value
        save()
        print(f">>> {name}: {value}", flush=True)

    print(">>>", {k: R[k] for k in ("model", "gpu", "compute_capability", "gpu_total_gb")}, R["versions"], flush=True)

    # ---------------------------------------------------------------- 1. questions and prompts
    dev = load_questions("dev", cfg.data.splits_dir, cfg.data.dataset, cfg.data.subset)
    dev = list({q["question_id"]: q for q in dev}.values())          # repo loader returns duplicates
    qs = random.Random(595).sample(dev, 32)
    tok = load_tokenizer(args.model)
    forced = [build_prompt(tok, "forced", q["question"]) for q in qs]
    thr = [build_prompt(tok, "threshold", q["question"], t=t) for q in qs for t in TRAIN_THRESHOLDS]
    check_prompts = [build_prompt(tok, "threshold", q["question"], t=0.5) for q in qs[:8]]
    n = cfg.train.rollouts_per_group                                  # 8
    n_answers = (len(forced) + len(thr)) * n                          # 1,280 = one training step

    # ---------------------------------------------------------------- 2. training model, as the trainer loads it
    t0 = time.time()
    policy = load_policy(cfg, torch.device("cuda"))
    stage("training_model_loaded", {"seconds": round(time.time() - t0), "gpu_used_gb": gpu_used_gb()[0]})

    # HF generator speed (the fallback), on a quarter of a step, scaled up
    hf = HFGenerator(policy, tok)
    sub = forced[:8] + thr[:32]
    torch.cuda.synchronize()
    t0 = time.time()
    hf.generate(sub, n=n, max_new_tokens=cfg.generation.max_new_tokens, temperature=cfg.generation.temperature, seed=0)
    torch.cuda.synchronize()
    hf_step = (time.time() - t0) * n_answers / (len(sub) * n)
    stage("hf_generation", {"seconds_per_step_estimate": round(hf_step, 1)})
    del hf
    torch.cuda.empty_cache()
    used_before_vllm = gpu_used_gb()[0]

    # ---------------------------------------------------------------- 3. start vLLM next to it
    try:
        t0 = time.time()
        gen = make_generator("vllm", model_name=args.model, max_lora_rank=cfg.model.lora_r,
                             gpu_memory_utilization=mem, seed=cfg.train.seed)
        stage("vllm_starts", {"ok": True, "seconds": round(time.time() - t0), "gpu_used_before_gb": used_before_vllm,
                              "gpu_used_after_gb": gpu_used_gb()[0]})
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        stage("vllm_starts", {"ok": False, "error": f"{type(e).__name__}: {e}", "gpu_used_before_gb": used_before_vllm})
        R["verdict"] = "vLLM does not start next to the training model"
        save()
        print("\nK1_FAILED: vLLM did not start (see the error above)", flush=True)
        sys.exit(1)

    greedy = dict(n=1, max_new_tokens=cfg.generation.max_new_tokens, temperature=0.0, seed=0)

    def vllm_texts(prompts):
        return [g[0].text.strip() for g in gen.generate(prompts, **greedy)]

    try:
        # ------------------------------------------------------------ 4. hot-load the untrained add-on (step 0)
        gen.lora_request = None
        base_out = vllm_texts(check_prompts)
        t0 = time.time()
        d0 = f"{adapter_root}/step_00000"
        policy.save_pretrained(d0)
        gen.sync_adapter(d0, 0)
        step0_out = vllm_texts(check_prompts)
        same0 = sum(a == b for a, b in zip(base_out, step0_out))
        stage("hotload_untrained", {"answers_same_as_base": f"{same0}/8", "seconds_save_and_load": round(time.time() - t0, 1),
                                    "expected": "8/8 (an untrained add-on changes nothing)"})

        # ------------------------------------------------------------ 5. change the add-on (like a training update), hot-load again
        torch.manual_seed(0)
        with torch.no_grad():
            for name, p in policy.named_parameters():
                if "lora_B" in name:
                    p.add_(torch.randn_like(p) * 0.01)   # small update; answers stay coherent
        d1 = f"{adapter_root}/step_00001"
        policy.save_pretrained(d1)
        gen.sync_adapter(d1, 1)
        step1_out = vllm_texts(check_prompts)
        changed = sum(a != b for a, b in zip(step0_out, step1_out))

        # the training model's own greedy answers with the same changed weights
        policy.eval()
        tok.padding_side = "left"
        enc = tok(check_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = policy.generate(**enc, do_sample=False, max_new_tokens=cfg.generation.max_new_tokens, pad_token_id=tok.pad_token_id)
        hf_out = [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in g]
        agree = sum(a == b for a, b in zip(step1_out, hf_out))
        head = lambda s: " ".join(s.split()[:3])                     # fp16 rounding can change late words
        agree_start = sum(head(a) == head(b) for a, b in zip(step1_out, hf_out))
        stage("hotload_updated", {"answers_changed_vs_step0": f"{changed}/8", "answers_match_training_model": f"{agree}/8",
                                  "answers_start_the_same": f"{agree_start}/8",
                                  "expected": "changed > 0, match ~8/8 (small fp16 differences are OK)"})
        R["examples"] = [{"question": q["question"], "base": b, "updated_vllm": v, "updated_training_model": h}
                         for q, b, v, h in zip(qs[:4], base_out, step1_out, hf_out)]
        save()

        # ------------------------------------------------------------ 6. speed: one full step of generation
        gen.sync_adapter(d0, 2)
        t0 = time.time()
        out_f = gen.generate(forced, n=n, max_new_tokens=cfg.generation.max_new_tokens, temperature=cfg.generation.temperature, seed=0)
        out_t = gen.generate(thr, n=n, max_new_tokens=cfg.generation.max_new_tokens, temperature=cfg.generation.temperature, seed=0)
        dt = time.time() - t0
        texts = [c.text for grp in out_f + out_t for c in grp]
        unknown = sum(c.text.strip().upper().startswith(cfg.prompt.abstain_word) for grp in out_t for c in grp) / (len(thr) * n)
        stage("vllm_generation", {"answers": len(texts), "seconds_per_step": round(dt, 1),
                                  "speedup_vs_hf": round(hf_step / dt, 1), "empty_answers": sum(not t.strip() for t in texts),
                                  "unknown_rate_threshold_prompts": round(unknown, 2)})
        R["gpu_left_for_training_gb"] = round(R["gpu_total_gb"] - gpu_used_gb()[0], 2)

        ok = same0 >= 7 and changed > 0 and agree_start >= 6
        R["verdict"] = "vLLM works (starts, hot-loads LoRA, matches training model)" if ok else \
            "vLLM starts but hot-loading needs a closer look (see stages)"
        save()
        print(f"\n{'K1_OK' if ok else 'K1_CHECK'}: {R['verdict']}", flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        R["verdict"] = f"vLLM started but failed later: {type(e).__name__}: {e}"
        save()
        print(f"\nK1_FAILED: {R['verdict']}", flush=True)
        sys.exit(1)
    finally:
        shutil.rmtree(adapter_root, ignore_errors=True)
    print("Saved:", out_file)


if __name__ == "__main__":
    main()
