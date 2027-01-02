#!/usr/bin/env python3
"""Stage A GRPO on multi-block stepwise 50M model (GSM8K-train + blindspot prompts, outcome-only reward).

- Prompts: 65% GSM8K-train (indices 0..6799; disjoint from test and dev holdout 7000+), 35% blindspot schemas.
- RLTask configured for multi-block printing: soft_max_prints=10, target_seq=[] (pure final-answer reward
  plus tiny clean-format credit in score_rollout, no misaligned intermediate-print partial credit).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "gpu_50m"))

import torch  # noqa: E402
from rl_vm import grpo_step, make_engine  # noqa: E402
from tinyllmvm.rl_tasks import RLTask  # noqa: E402
from tinyllmvm.stepwise_compiler import compile_stepwise_f32  # noqa: E402
import gsm_blindspots as BS  # noqa: E402

from grpo_50m_f32 import load_gsm_train_prompts, gsm_dev_acc, optb_dev_acc  # noqa: E402


def make_bs_outcome_task(tok, rng: random.Random) -> RLTask:
    for _ in range(20):
        s = rng.randrange(12)
        v = rng.randrange(12)
        q, code = BS.blindspot_pair(rng, s, v)
        cp = compile_stepwise_f32(tok, q, code, max_seq_len=1024, min_ops=1)
        if cp is not None and isinstance(cp.ans, int):
            return RLTask(fam="bs_step_rl", prompt=cp.prompt, gold=int(cp.ans),
                          target_seq=[], soft_max_prints=10)
    raise RuntimeError("could not make blindspot RL task")


def enable_layer_grad_checkpointing(model: torch.nn.Module):
    """Wrap per-layer forward in torch.utils.checkpoint (use_reentrant=False).

    compute_policy_logps keeps all segment-chunk graphs alive until one final backward();
    checkpointing stores only per-layer input boundaries, cutting ~21 GB of activations to ~3–4 GB
    for multi-block rollouts while leaving state_dict keys and logits identical.
    """
    import torch.utils.checkpoint as ckpt
    wrapped = 0
    for layer in model.model.layers:
        orig_forward = layer.forward

        def make_fwd(fn):
            def forward_ckpt(x, cos, sin):
                return ckpt.checkpoint(fn, x, cos, sin, use_reentrant=False)
            return forward_ckpt

        layer.forward = make_fwd(orig_forward)
        wrapped += 1
    return wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="/vol/step_rl_work")
    ap.add_argument("--gsm-train-jsonl", default="/root/code/data/gsm8k_train.jsonl")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--oversample", type=int, default=3)
    ap.add_argument("--epochs-per-batch", type=int, default=1)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl-beta", type=float, default=0.01)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=9090)
    ap.add_argument("--grad-ckpt", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    wdir = os.path.dirname(args.ckpt)
    eng = make_engine(wdir, args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    for p in eng.model.parameters():
        p.requires_grad_(True)
    eng.model.eval()

    ref = copy.deepcopy(eng.model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    if args.grad_ckpt and torch.cuda.is_available():
        n_wr = enable_layer_grad_checkpointing(eng.model)
        print(f"Enabled gradient checkpointing on {n_wr} policy layers (multi-block OOM guard).", flush=True)

    tok = eng.tok
    shutil.copyfile(os.path.join(wdir, "tokenizer.json"), os.path.join(args.out_dir, "tokenizer.json"))
    gsm_pool = load_gsm_train_prompts(args.gsm_train_jsonl, 6800)
    print(f"GSM-train prompt pool: {len(gsm_pool):,} prompts (indices 0..6799)", flush=True)

    d0_gsm = gsm_dev_acc(eng, args.gsm_train_jsonl, 300)
    d0_op = optb_dev_acc(eng, 100)
    print(f"Initial dev (GSM train holdout): {d0_gsm:.1f}% | Option B ood_phrasing: {d0_op:.1f}%", flush=True)

    init_ck = {"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
               "config": eng.cfg.__dict__, "step": 0, "compact_exec": True, "vocab_size": eng.cfg.vocab_size}
    torch.save(init_ck, os.path.join(args.out_dir, "fc_step0.pt"))
    best_score = round(d0_gsm + 0.5 * d0_op, 2)
    torch.save(init_ck, os.path.join(args.out_dir, "fc_best_dev.pt"))

    opt = torch.optim.AdamW(eng.model.parameters(), lr=args.lr)

    class GArgs:
        group_size = args.group_size
        prompts_per_step = args.prompts_per_step
        oversample = args.oversample
        temp = args.temp
        top_k = args.top_k
        max_new = args.max_new
        epochs_per_batch = args.epochs_per_batch
        clip_eps = 0.2
        kl_beta = args.kl_beta
        sft_replay = 0
        sft_replay_coef = 0.0
        max_grad_norm = 1.0
        scorer_batch = 16
        seed = args.seed
        check_first_ratio = True

    gargs = GArgs()
    rng = random.Random(args.seed)
    history = []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        def task_factory(g_idx, _tried):
            if rng.random() < 0.65:
                prompt, gold = gsm_pool[rng.randrange(len(gsm_pool))]
                return RLTask(fam="gsm_train_rl", prompt=prompt, gold=gold, target_seq=[], soft_max_prints=10)
            return make_bs_outcome_task(tok, rng)

        st = grpo_step(eng, ref, opt, task_factory, gargs, rng, step)
        eng.model.eval()
        history.append({"step": step, **{k: v for k, v in st.items() if k != "per_task"}})

        if step % 5 == 0 or step == 1:
            el = (time.time() - t0) / 60
            eta = el / step * (args.steps - step)
            print(f"GRPO-step step {step:4d}/{args.steps} | r={st['mean_reward']:.3f} pass={st['pass_rate']:.3f} "
                  f"kl={st['kl']:.4f} gn={st['grad_norm']:.2f} act={st['active_groups']}/{st['groups_tried']} "
                  f"| elapsed {el:.1f}m ETA {eta:.1f}m", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ck = {"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
                  "config": eng.cfg.__dict__, "step": step, "compact_exec": True, "vocab_size": eng.cfg.vocab_size}
            torch.save(ck, os.path.join(args.out_dir, f"fc_step{step}.pt"))
            dev_gsm = gsm_dev_acc(eng, args.gsm_train_jsonl, 300)
            dev_op = optb_dev_acc(eng, 100)
            score = round(dev_gsm + 0.5 * dev_op, 2)
            print(f"  [dev step {step}] GSM-holdout={dev_gsm:.1f}%  optb_ood_phrasing={dev_op:.1f}%  dev_score={score}", flush=True)
            history[-1]["dev_gsm_holdout"] = dev_gsm
            history[-1]["dev_ood_phrasing"] = dev_op
            history[-1]["dev_score"] = score
            if score > best_score:
                best_score = score
                torch.save(ck, os.path.join(args.out_dir, "fc_best_dev.pt"))

        with open(os.path.join(args.out_dir, "grpo_log.json"), "w") as f:
            json.dump(history, f, indent=2)

    torch.save({"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
                "config": eng.cfg.__dict__, "step": args.steps, "compact_exec": True, "vocab_size": eng.cfg.vocab_size},
               os.path.join(args.out_dir, "fc_last.pt"))
    print("GRPO-step COMPLETE ->", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
