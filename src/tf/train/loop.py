"""Training loop for RL, RL+Target, RL+Bonus, and TAPS accuracy-only training (Dr. GRPO).

Per step (defaults from PREREGISTRATION.md):
  1. Sample 32 training questions.
  2. Draw 8 forced answers per question from the current policy; posterior mean
     p_bar = (alpha + k) / (alpha + beta + 8) with the Base prior; label y = [p_bar > t].
  3. For each (q, t) with t in {0.2, 0.4, 0.6, 0.8}, draw 8 rollouts from the threshold
     prompt (one group per (q, t)); reward 1-t / 0 / -t; RL+Bonus adds +/-delta for
     agreement with y.
     TAPS: the forced answers are the rollouts, reward 1/0, one group per question.
  4. Advantage = reward - group mean; loss = -sum A log pi / (max_new_tokens * N).
  5. RL+Target adds lambda * BCE(P(answer), y) on the first decision token of each (q, t).
  6. One optimizer step (on-policy, no ratio clipping), fp16 with dynamic loss scaling on GPU.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tf.config import Config
from tf.data.prompts import abstain_token_id, build_prompt
from tf.grading.alias import alias_match, is_abstention
from tf.labels import BetaPrior, decision_label, posterior_mean
from tf.logging_utils import RunLogger
from tf.rewards import accuracy_reward, agreement_bonus, rescaled_reward
from tf.train.advantage import group_advantages
from tf.train.calibrate_delta import DeltaCalibrator
from tf.train.generate import make_generator
from tf.train.losses import (
    completion_logprobs,
    drgrpo_pg_loss,
    drop_first_completion_token,
    first_token_abstain_logprob,
    k3_kl,
    left_pad,
    target_bce,
)
from tf.train.model import (
    latest_checkpoint,
    load_checkpoint_state,
    load_policy,
    load_tokenizer,
    pick_device,
    save_checkpoint,
    set_seed,
)

CONDITIONS = ("rl", "rl_target", "rl_bonus", "taps_accuracy")


@dataclass
class Rollout:
    group: int
    prompt_ids: list[int]
    completion_ids: list[int]
    reward: float
    answered: bool
    outcome: str


def load_prior(path: str | Path, dry_run: bool) -> BetaPrior:
    p = Path(path)
    if p.exists():
        d = json.loads(p.read_text())
        return BetaPrior(d["alpha"], d["beta"])
    if dry_run:
        print(f"[train] prior {p} not found; dry run uses Beta(1, 1)")
        return BetaPrior(1.0, 1.0)
    raise FileNotFoundError(f"Base prior not found at {p}; run scripts/fit_prior.py first")


def completion_stats(completions: list, max_new_tokens: int) -> dict[str, float]:
    """Degenerate-output diagnostics: empty, cut off at max_new_tokens, or one token repeated."""
    n = max(len(completions), 1)
    lens = [len(c.token_ids) for c in completions]

    def repetitive(ids: list[int]) -> bool:
        return len(ids) >= 8 and max(ids.count(t) for t in set(ids)) > len(ids) / 2

    return {
        "train/mean_completion_tokens": float(np.mean(lens)) if lens else 0.0,
        "train/empty_frac": sum(not c.text.strip() for c in completions) / n,
        "train/truncated_frac": sum(L >= max_new_tokens for L in lens) / n,
        "train/repetitive_frac": sum(repetitive(c.token_ids) for c in completions) / n,
    }


def grade(text: str, aliases: list[str], abstain_word: str, match_mode: str) -> str:
    if is_abstention(text, abstain_word):
        return "abstain"
    return "correct" if alias_match(text, aliases, match_mode) else "wrong"  # type: ignore[arg-type]


class Trainer:
    def __init__(self, cfg: Config, dry_run: bool = False, calibrate_delta: bool = False, use_wandb: bool = True):
        if cfg.train.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}; the Conf condition was planned as a stretch goal and not implemented")
        self.cfg = cfg
        self.dry_run = dry_run
        self.device = pick_device(dry_run)
        set_seed(cfg.train.seed)
        self.out_dir = cfg.output_dir()
        self.tok = load_tokenizer(cfg.model.name)
        self.abstain_id = abstain_token_id(self.tok, cfg.prompt.abstain_word)
        self.prior = load_prior(cfg.train.prior_path, dry_run)

        if dry_run:
            from tf.data.splits import load_dryrun_questions

            self.questions = load_dryrun_questions()
        else:  # pragma: no cover - network
            from tf.data.splits import load_questions

            self.questions = load_questions("train", cfg.data.splits_dir, cfg.data.dataset, cfg.data.subset)

        ck = latest_checkpoint(self.out_dir)
        self.model = load_policy(cfg, self.device, adapter_dir=(ck / "adapter") if ck else None)
        self.model.train()
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        self.use_amp = self.device.type == "cuda" and cfg.model.dtype == "float16"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None
        self.start_step = 0
        if ck is not None:
            state = load_checkpoint_state(ck, self.opt, self.scaler)
            self.start_step = state["step"]
            print(f"[train] resumed from {ck} at step {self.start_step}")

        backend = "hf" if dry_run else cfg.generation.backend
        if backend == "vllm":  # pragma: no cover - GPU
            self.gen = make_generator("vllm", model_name=cfg.model.name, max_lora_rank=cfg.model.lora_r,
                                      gpu_memory_utilization=cfg.generation.gpu_memory_utilization, seed=cfg.train.seed)
            self._sync_vllm(self.start_step)
        else:
            self.gen = make_generator("hf", model=self.model, tokenizer=self.tok)

        self.logger = RunLogger(cfg, self.out_dir, use_wandb=use_wandb and not dry_run)
        self.calibrator = DeltaCalibrator(lam=cfg.train.target_lambda or 0.3, delta0=cfg.train.bonus_delta or 0.1) if calibrate_delta else None
        self.total_steps = cfg.train.steps

    # ------------------------------------------------------------------ helpers
    def _sync_vllm(self, step: int) -> None:  # pragma: no cover - GPU
        """Save the current adapter and hot-load it into vLLM; keep only the two newest copies on disk."""
        root = Path(self.cfg.generation.adapter_sync_dir) / self.cfg.run_id() if self.cfg.generation.adapter_sync_dir \
            else self.out_dir / "live_adapter"
        d = root / f"step_{step:05d}"
        self.model.save_pretrained(d)
        self.gen.sync_adapter(d, step)
        # vLLM reads an adapter when it is first used (the next generate call), after which the previous
        # copy is no longer needed. Without pruning, a 250-step run leaves 250 copies (~20-30 GB).
        old = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("step_") and p.name < d.name)
        for p in old[:-1]:
            shutil.rmtree(p, ignore_errors=True)

    def _ids(self, prompt: str) -> list[int]:
        return self.tok(prompt, add_special_tokens=False)["input_ids"]

    def _batch_questions(self, step: int) -> list[dict]:
        n = self.cfg.train.questions_per_step
        per_epoch = max(1, len(self.questions) // n)
        epoch, pos = divmod(step, per_epoch)
        perm = np.random.default_rng(self.cfg.train.seed * 1000 + epoch).permutation(len(self.questions))
        idx = [perm[(pos * n + i) % len(perm)] for i in range(n)]
        return [self.questions[i] for i in idx]

    def _write_samples(self, step: int, batch: list[dict], pairs: list[tuple[int, float, int]], groups: list, n_questions: int = 2) -> None:
        """Append one completion per threshold for the first questions of the batch to samples.jsonl."""
        with (self.out_dir / "samples.jsonl").open("a") as f:
            for (qi, t, _y), grp in zip(pairs, groups):
                if qi < n_questions:
                    f.write(json.dumps({"step": step + 1, "question": batch[qi]["question"], "t": t, "text": grp[0].text}) + "\n")

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.float16) if self.use_amp else torch.autocast("cpu", enabled=False)

    # ------------------------------------------------------------------ step
    def collect(self, batch: list[dict], step: int) -> tuple[list[Rollout], dict, list[tuple[int, float, int]]]:
        cfg = self.cfg
        aw, mm = cfg.prompt.abstain_word, cfg.grading.match_mode
        T, temp = cfg.generation.max_new_tokens, cfg.generation.temperature
        seed = cfg.train.seed * 100003 + step

        forced_prompts = [build_prompt(self.tok, "forced", q["question"], abstain_word=aw, enable_thinking=cfg.prompt.enable_thinking) for q in batch]
        t_gen = time.time()
        forced = self.gen.generate(forced_prompts, cfg.train.forced_per_question, T, temp, seed)
        gen_seconds = time.time() - t_gen
        forced_correct = [[alias_match(c.text, q["aliases"], mm) for c in grp] for q, grp in zip(batch, forced)]  # type: ignore[arg-type]
        k = np.array([sum(fc) for fc in forced_correct])
        p_bar = posterior_mean(k, cfg.train.forced_per_question, self.prior)
        metrics = {"train/forced_acc": float(k.mean() / cfg.train.forced_per_question), "train/gen_seconds": gen_seconds}

        rollouts: list[Rollout] = []
        pairs: list[tuple[int, float, int]] = []  # (question index, t, label)
        if cfg.train.condition == "taps_accuracy":
            for qi, (p, grp, fc) in enumerate(zip(forced_prompts, forced, forced_correct)):
                pid = self._ids(p)
                for c, ok in zip(grp, fc):
                    rollouts.append(Rollout(qi, pid, c.token_ids[:T], accuracy_reward(ok), True, "correct" if ok else "wrong"))
            metrics.update(completion_stats([c for grp in forced for c in grp], T))
            return rollouts, metrics, pairs

        prompts = []
        for qi, q in enumerate(batch):
            for t in cfg.train.train_thresholds:
                prompts.append(build_prompt(self.tok, "threshold", q["question"], t=t, abstain_word=aw, enable_thinking=cfg.prompt.enable_thinking))
                pairs.append((qi, t, int(decision_label(p_bar[qi], t))))
        t_gen = time.time()
        groups = self.gen.generate(prompts, cfg.train.rollouts_per_group, T, temp, seed + 1)
        metrics["train/gen_seconds"] += time.time() - t_gen
        metrics.update(completion_stats([c for grp in forced + groups for c in grp], T))
        self._write_samples(step, batch, pairs, groups)
        for g, ((qi, t, y), p, grp) in enumerate(zip(pairs, prompts, groups)):
            pid = self._ids(p)
            for c in grp:
                outcome = grade(c.text, batch[qi]["aliases"], aw, mm)
                answered = outcome != "abstain"
                r = rescaled_reward(outcome, t)  # type: ignore[arg-type]
                if cfg.train.condition == "rl_bonus":
                    r += agreement_bonus(answered, y, cfg.train.bonus_delta)
                rollouts.append(Rollout(g, pid, c.token_ids[:T], r, answered, outcome))
        # Per-threshold diagnostics
        for t in cfg.train.train_thresholds:
            rs = [r for r in rollouts if pairs[r.group][1] == t]
            ans = [r for r in rs if r.answered]
            metrics[f"train/answer_rate_t{t}"] = len(ans) / max(len(rs), 1)
            metrics[f"train/acc_when_answering_t{t}"] = sum(r.outcome == "correct" for r in ans) / max(len(ans), 1)
        metrics["train/label_answer_frac"] = float(np.mean([y for _, _, y in pairs]))
        metrics["train/label_agreement"] = float(np.mean([int(r.answered) == pairs[r.group][2] for r in rollouts]))
        return rollouts, metrics, pairs

    def step(self, step: int) -> dict:
        cfg = self.cfg
        t0 = time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        batch = self._batch_questions(step)
        rollouts, metrics, pairs = self.collect(batch, step)
        n_groups = max(r.group for r in rollouts) + 1
        G = len(rollouts) // n_groups
        rewards = np.array([r.reward for r in rollouts]).reshape(n_groups, G)
        adv = group_advantages(rewards).reshape(-1)
        N, T = len(rollouts), cfg.generation.max_new_tokens
        pad = self.tok.pad_token_id
        mb = 8 if self.dry_run else cfg.train.micro_batch  # per-model value measured in K4

        self.opt.zero_grad(set_to_none=True)
        pg_total, kl_total = 0.0, 0.0
        for s in range(0, N, mb):
            chunk = rollouts[s : s + mb]
            seqs = [r.prompt_ids + r.completion_ids for r in chunk]
            ids, att = left_pad(seqs, pad)
            cmask = torch.zeros_like(ids)
            for i, r in enumerate(chunk):
                if r.completion_ids:
                    cmask[i, ids.shape[1] - len(r.completion_ids):] = 1
            ids, att, cmask = ids.to(self.device), att.to(self.device), cmask.to(self.device)
            a = torch.tensor(adv[s : s + mb], dtype=torch.float32, device=self.device)
            with self._autocast():
                lp = completion_logprobs(self.model, ids, att, cmask)
                loss = drgrpo_pg_loss(lp, cmask[:, 1:], a, T, N)
                if cfg.train.kl_coef > 0:
                    with torch.no_grad(), self.model.disable_adapter():
                        ref = completion_logprobs(self.model, ids, att, cmask)
                    kmask = drop_first_completion_token(cmask)[:, 1:] if cfg.train.kl_exclude_decision_token else cmask[:, 1:]
                    kl = k3_kl(lp, ref, kmask.to(lp.dtype)) * len(chunk) / N
                    loss = loss + cfg.train.kl_coef * kl
                    kl_total += float(kl.detach())
            self._backward(loss)
            pg_total += float(loss.detach())

        # Decision-token pass over (q, t) pairs: RL+Target loss and/or P(abstain) diagnostics.
        p_abstain_all = []
        if pairs:
            need_grad = cfg.train.condition == "rl_target" and cfg.train.target_lambda > 0
            P = len(pairs)
            bce_total = 0.0
            for s in range(0, P, mb):
                chunk = pairs[s : s + mb]
                prompt_ids = [rollouts[(s + i) * G].prompt_ids for i in range(len(chunk))]
                ids, att = left_pad(prompt_ids, pad)
                ids, att = ids.to(self.device), att.to(self.device)
                y = torch.tensor([c[2] for c in chunk], device=self.device)
                ctx = torch.enable_grad() if need_grad else torch.no_grad()
                with ctx, self._autocast():
                    lpa, lpn = first_token_abstain_logprob(self.model, ids, att, self.abstain_id)
                    if need_grad:
                        bce = cfg.train.target_lambda * target_bce(lpa, lpn, y) * len(chunk) / P
                        self._backward(bce)
                        bce_total += float(bce.detach())
                p_abstain_all.append(lpa.detach().exp().float().cpu().numpy())
            p_abstain = np.concatenate(p_abstain_all)
            metrics["train/p_abstain_mean"] = float(p_abstain.mean())
            if need_grad:
                metrics["train/target_bce"] = bce_total
            if self.calibrator is not None:
                abstained = np.array([not r.answered for r in rollouts]).reshape(n_groups, G)
                metrics.update(self.calibrator.update(step, p_abstain, abstained, np.array([c[2] for c in pairs]), float(T * N), cfg.train.cosine_log_every))

        gnorm = self._optimizer_step()
        metrics.update({
            "train/reward_mean": float(rewards.mean()),
            "train/pg_loss": pg_total,
            "train/kl": kl_total,
            "train/grad_norm": gnorm,
            "train/step_seconds": time.time() - t0,
            "train/frac_zero_adv_groups": float(np.mean(np.all(np.isclose(group_advantages(rewards), 0), axis=1))),
        })
        if self.scaler is not None:
            metrics["train/loss_scale"] = float(self.scaler.get_scale())
        if self.device.type == "cuda":
            metrics["train/peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        return metrics

    def _backward(self, loss: torch.Tensor) -> None:
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def _optimizer_step(self) -> float:
        params = [p for p in self.model.parameters() if p.requires_grad]
        if self.scaler is not None:
            self.scaler.unscale_(self.opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, self.cfg.train.max_grad_norm))
        if self.scaler is not None:
            self.scaler.step(self.opt)
            self.scaler.update()
        elif math.isfinite(gnorm):
            self.opt.step()
        return gnorm

    # ------------------------------------------------------------------ main
    def train(self, max_steps: int | None = None) -> Path:
        end = self.total_steps if max_steps is None else min(self.total_steps, self.start_step + max_steps)
        for step in range(self.start_step, end):
            m = self.step(step)
            if self.cfg.generation.backend == "vllm" and not self.dry_run:  # pragma: no cover - GPU
                t_sync = time.time()
                self._sync_vllm(step + 1)
                m["train/sync_seconds"] = time.time() - t_sync
            self.logger.log(m, step + 1)
            print(f"[train] step {step + 1}/{self.total_steps} reward={m['train/reward_mean']:.3f} "
                  f"gnorm={m['train/grad_norm']:.3f} {m['train/step_seconds']:.1f}s (gen {m['train/gen_seconds']:.1f}s)", flush=True)
            if (step + 1) % self.cfg.train.checkpoint_every == 0 or step + 1 == self.total_steps:
                save_checkpoint(self.out_dir, step + 1, self.model, self.opt, self.scaler, {"config_hash": self.cfg.hash()})
        if self.calibrator is not None:
            res = self.calibrator.save(self.out_dir / "delta_calibration.json")
            print(f"[calibrate] delta = {res['delta']:.5f} (record this in configs/rl_bonus.yaml)")
        self.logger.finish()
        return self.out_dir


def run_training(cfg: Config, dry_run: bool = False, calibrate_delta: bool = False, max_steps: int | None = None) -> Path:
    return Trainer(cfg, dry_run=dry_run, calibrate_delta=calibrate_delta).train(max_steps)
