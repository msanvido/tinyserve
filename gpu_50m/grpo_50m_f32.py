#!/usr/bin/env python3
"""Single-lineage GRPO on GSM8K-train prompts + targeted blindspot tasks (float ISA, vocab 1062).

Prompt pools:
  - GSM8K TRAIN items 0..6799 (gold answers from `####` labels; disjoint from GSM8K test and from
    GSM8K-train holdout indices 7000..7399 used by eval_f32.py for dev selection!).
  - Targeted blindspot training schemas (gsm_blindspots, schemas all in training-only pool).
Never uses GSM8K test or held-out Option B variant 5 in GRPO prompts.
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
from tinyllmvm import GreedyController  # noqa: E402
from optionb_words import make_optionb_eval_items  # noqa: E402
import gsm_blindspots as BS  # noqa: E402


def load_gsm_train_prompts(path: str, limit: int = 6800) -> list[tuple[str, int]]:
    out = []
    for l in open(path):
        if not l.strip():
            continue
        g = json.loads(l)
        gold_f = float(g["answer"].split("####")[-1].replace(",", "").strip().lstrip("$"))
        if abs(gold_f - round(gold_f)) > 1e-6 or abs(gold_f) > 100_000_000:
            continue
        q = " ".join(g["question"].split())
        if len(q) < 12 or len(q) > 590:
            continue
        out.append(("Q: " + q + " A:", int(round(gold_f))))
        if len(out) >= limit:
            break
    return out


def gsm_dev_acc(eng, holdout_path: str, n_items: int = 300) -> float:
    rows = []
    for l in open(holdout_path):
        if l.strip():
            rows.append(json.loads(l))
    sl = rows[7000:7000 + n_items]
    ok = 0
    for g in sl:
        gold = float(g["answer"].split("####")[-1].replace(",", "").strip().lstrip("$"))
        r = eng.generate("Q: " + " ".join(g["question"].split()) + " A:", GreedyController(), max_new=240)
        if r.output and abs(float(r.output[-1]) - gold) < 1e-6:
            ok += 1
    return 100.0 * ok / max(1, len(sl))


def optb_dev_acc(eng, n_items: int = 100) -> float:
    items = make_optionb_eval_items(eng.tok, "ood_phrasing", n=n_items, seed=555)
    ok = 0
    for it in items:
        r = eng.generate(it["prompt"], GreedyController(), max_new=240)
        if r.output and abs(float(r.output[-1]) - it["gold"]) < 1e-6:
            ok += 1
    return 100.0 * ok / len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="/vol/f32_rl_work")
    ap.add_argument("--gsm-train-jsonl", default="/root/code/data/gsm8k_train.jsonl")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--oversample", type=int, default=4)
    ap.add_argument("--epochs-per-batch", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=240)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=777)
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

    tok = eng.tok
    shutil.copyfile(os.path.join(wdir, "tokenizer.json"), os.path.join(args.out_dir, "tokenizer.json"))
    if not os.path.exists(args.gsm_train_jsonl):
        raise RuntimeError(f"GSM train jsonl missing: {args.gsm_train_jsonl}")
    gsm_pool = load_gsm_train_prompts(args.gsm_train_jsonl, 6800)
    print(f"GSM-train prompt pool: {len(gsm_pool):,} prompts (indices 0..6799; holdout 7000+ untouched)", flush=True)

    d0_gsm = gsm_dev_acc(eng, args.gsm_train_jsonl, 300)
    d0_op = optb_dev_acc(eng, 100)
    print(f"Initial dev (GSM train holdout): {d0_gsm:.1f}% | Option B ood_phrasing: {d0_op:.1f}%", flush=True)

    init_ck = {"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
               "config": eng.cfg.__dict__, "step": 0, "compact_exec": True, "vocab_size": eng.cfg.vocab_size}
    torch.save(init_ck, os.path.join(args.out_dir, "fc_step0.pt"))
    best_score = d0_gsm + 0.5 * d0_op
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
        scorer_batch = 8
        seed = args.seed
        check_first_ratio = True

    gargs = GArgs()
    rng = random.Random(args.seed)
    history = []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        def task_factory(g_idx, _tried):
            if rng.random() < 0.75:
                prompt, gold = gsm_pool[rng.randrange(len(gsm_pool))]
                return RLTask(fam="gsm_train_rl", prompt=prompt, gold=gold, target_seq=[gold], soft_max_prints=4)
            return BS.make_blindspot_rl_task(tok, rng)

        st = grpo_step(eng, ref, opt, task_factory, gargs, rng, step)
        eng.model.eval()
        history.append({"step": step, **{k: v for k, v in st.items() if k != "per_task"}})

        if step % 5 == 0 or step == 1:
            el = (time.time() - t0) / 60
            eta = el / step * (args.steps - step)
            print(f"GRPO-f32 step {step:4d}/{args.steps} | r={st['mean_reward']:.3f} pass={st['pass_rate']:.3f} "
                  f"kl={st['kl']:.4f} gn={st['grad_norm']:.2f} act={st['active_groups']}/{st['groups_tried']} "
                  f"| elapsed {el:.1f}m ETA {eta:.1f}m", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ck = {"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
                  "config": eng.cfg.__dict__, "step": step, "compact_exec": True, "vocab_size": eng.cfg.vocab_size}
            torch.save(ck, os.path.join(args.out_dir, f"fc_step{step}.pt"))
            dev_gsm = gsm_dev_acc(eng, args.gsm_train_jsonl, 300)
            dev_op = optb_dev_acc(eng, 100)
            print(f"  [dev step {step}] GSM-holdout={dev_gsm:.1f}%  optb_ood_phrasing={dev_op:.1f}%", flush=True)
            history[-1]["dev_gsm_holdout"] = dev_gsm
            history[-1]["dev_ood_phrasing"] = dev_op
            score = dev_gsm + 0.5 * dev_op
            if score > best_score:
                best_score = score
                torch.save(ck, os.path.join(args.out_dir, "fc_best_dev.pt"))

        with open(os.path.join(args.out_dir, "grpo_log.json"), "w") as f:
            json.dump(history, f, indent=2)

    torch.save({"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
                "config": eng.cfg.__dict__, "step": args.steps, "compact_exec": True, "vocab_size": eng.cfg.vocab_size},
               os.path.join(args.out_dir, "fc_last.pt"))
    print("GRPO-f32 COMPLETE ->", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
