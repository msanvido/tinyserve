#!/usr/bin/env python3
"""Stage 3: Difficulty mining + single-lineage GRPO on GPU for 50M Option B model.

- Never trains on held-out phrasing variant 5 or held-out schemas 26..31.
- Mines borderline prompts (pass rate in [lo, hi] at K samples) from train schema pool + word schemas.
- Runs GRPO using the proven, log-prob-verified `scripts/rl_vm.py` machinery on CUDA.
- Saves periodic snapshots and best-dev checkpoint into --out-dir on Modal Volume.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "gpu_50m"))

import torch  # noqa: E402
from rl_vm import (  # noqa: E402
    RecordingController, run_rollout, plan_rollout, compute_policy_logps, grpo_step, make_engine,
)
from tinyllmvm.rl_tasks import RLTask, make_rl_task, score_rollout  # noqa: E402
from optionb_words import TRAIN_SCHEMAS, TRAIN_VARIANTS, gen_pair, make_optionb_eval_items  # noqa: E402
from tinyllmvm.clean_compiler import compile_clean_program  # noqa: E402


def make_optb_rl_task(tok, rng: random.Random):
    """Prompt from train schemas & train variants ONLY (never held-out variant 5 / schemas 26..31)."""
    for _ in range(25):
        s = rng.choice(TRAIN_SCHEMAS)
        v = rng.choice(TRAIN_VARIANTS)
        q, code = gen_pair(rng, s, v)
        cp = compile_clean_program(tok, q, code, max_seq_len=900, min_ops=1)
        if cp is not None:
            return RLTask(fam="optb_rl", prompt=cp.prompt, gold=int(cp.ans), target_seq=[int(cp.ans)], soft_max_prints=4)
    raise RuntimeError("could not generate optionb task")


def eval_dev_acc(eng, tok, split: str, n: int, seed: int = 555) -> float:
    from tinyllmvm import GreedyController
    items = make_optionb_eval_items(tok, split, n=n, seed=seed)
    ok = 0
    for it in items:
        res = eng.generate(it["prompt"], GreedyController(), max_new=240)
        if res.output and abs(res.output[-1] - it["gold"]) < 1e-6:
            ok += 1
    return 100.0 * ok / len(items)


def mine_pool(eng, args) -> list:
    tok = eng.tok
    rng = random.Random(args.seed)
    cands = []
    for _ in range(args.mine_candidates):
        cands.append(make_optb_rl_task(tok, rng))
    # Also mix in a smaller slice of clean_words general phrasing to prevent narrow overfitting
    from tinyllmvm.clean_words import make_clean_word_example
    for _ in range(args.mine_candidates // 4):
        d = make_clean_word_example(tok, rng)
        if d is not None:
            cands.append(RLTask(fam="cw_rl", prompt=d["prompt"], gold=int(d["target"][0]),
                                target_seq=[int(d["target"][0])], soft_max_prints=4))

    pool = []
    t0 = time.time()
    for i, t in enumerate(cands):
        hits = 0
        rews = []
        for k in range(args.mine_k):
            ctrl = RecordingController(temp=args.temp, top_k=40)
            r = run_rollout(eng, t.prompt, ctrl, max_new=args.max_new, seed=args.seed + i * 101 + k * 997, tools=None)
            sc = score_rollout(t, r["result"].output, ram=r["ram"], faults=r["result"].faults,
                               finished=r["result"].success, calls=r["tool_calls"])
            hits += int(sc["correct"])
            rews.append(sc["reward"])
        pr = hits / args.mine_k
        mu = sum(rews) / len(rews)
        sd = (sum((x - mu) ** 2 for x in rews) / max(1, len(rews) - 1)) ** 0.5
        if args.lo <= pr <= args.hi and sd > 1e-4:
            pool.append({"fam": t.fam, "prompt": t.prompt, "gold": t.gold, "target_seq": t.target_seq,
                         "soft_max_prints": t.soft_max_prints, "pass_rate": round(pr, 4)})
        if (i + 1) % 100 == 0:
            print(f"[mine] {i+1}/{len(cands)} tested, kept {len(pool)} ({time.time()-t0:.0f}s)", flush=True)

    out_path = os.path.join(args.out_dir, "rl_pool.json")
    with open(out_path, "w") as f:
        json.dump(pool, f)
    print(f"[mine] DONE: kept {len(pool)}/{len(cands)} borderline prompts -> {out_path}", flush=True)
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="/vol/sft_work")
    ap.add_argument("--ckpt", default="/vol/sft_work/fc.pt")
    ap.add_argument("--out-dir", default="/vol/rl_work")
    ap.add_argument("--mode", choices=["mine_and_grpo", "grpo_only"], default="mine_and_grpo")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--oversample", type=int, default=4)
    ap.add_argument("--epochs-per-batch", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--dev-every", type=int, default=50)
    ap.add_argument("--mine-candidates", type=int, default=700)
    ap.add_argument("--mine-k", type=int, default=8)
    ap.add_argument("--lo", type=float, default=0.125)
    ap.add_argument("--hi", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--pool-file", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wdir = os.path.dirname(args.ckpt)
    eng = make_engine(wdir, args.ckpt, device)
    for p in eng.model.parameters():
        p.requires_grad_(True)
    eng.model.eval()

    # Reference frozen model from same SFT init
    import copy
    ref = copy.deepcopy(eng.model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    tok = eng.tok
    import shutil
    shutil.copyfile(os.path.join(wdir, "tokenizer.json"), os.path.join(args.out_dir, "tokenizer.json"))

    print("Initial dev accuracies (seed=555):",
          f"id={eval_dev_acc(eng, tok, 'id_template', 200):.1f}%",
          f"ood_phrasing={eval_dev_acc(eng, tok, 'ood_phrasing', 200):.1f}%", flush=True)

    pool_path = args.pool_file or os.path.join(args.out_dir, "rl_pool.json")
    if args.mode == "mine_and_grpo" and not os.path.exists(pool_path):
        pool = mine_pool(eng, args)
    else:
        pool = json.load(open(pool_path))
        print(f"Loaded RL pool of {len(pool)} prompts from {pool_path}", flush=True)

    # Reset eng state after mining
    for p in eng.model.parameters():
        p.requires_grad_(True)

    # Save initial baseline as step 0
    torch.save({"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
                "config": eng.cfg.__dict__, "step": 0, "compact_exec": True},
               os.path.join(args.out_dir, "fc_step0.pt"))

    opt = torch.optim.AdamW(eng.model.parameters(), lr=args.lr)
    pool_json = pool  # use in-memory pool via pool-json temp file
    pool_json_file = os.path.join(args.out_dir, "rl_pool_used.json")
    with open(pool_json_file, "w") as f:
        json.dump(pool, f)

    # Build args namespace compatible with rl_vm.grpo_step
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
    best_score = -1.0
    t0 = time.time()
    history = []

    for step in range(1, args.steps + 1):
        # fresh unseen prompts from mined pool? Mined pool items are fixed prompts; GRPO samples rollouts fresh
        pool_items = pool_json

        def task_factory(g_idx, _tried):
            e = pool_items[rng.randrange(len(pool_items))]
            return RLTask(fam=e["fam"], prompt=e["prompt"], gold=e.get("gold"),
                          target_seq=e.get("target_seq") or [], soft_max_prints=e.get("soft_max_prints", 4))

        st = grpo_step(eng, ref, opt, task_factory, gargs, rng, step)
        eng.model.eval()
        history.append({"step": step, **{k: v for k, v in st.items() if k != "per_task"}})

        if step % 10 == 0 or step == 1:
            print(f"GRPO step {step:4d}/{args.steps} | r={st['mean_reward']:.3f} pass={st['pass_rate']:.3f} "
                  f"kl={st['kl']:.4f} gn={st['grad_norm']:.2f} act={st['active_groups']}/{st['groups_tried']} "
                  f"elapsed={(time.time()-t0)/60:.1f}m", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ck = {"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
                  "config": eng.cfg.__dict__, "step": step, "compact_exec": True}
            torch.save(ck, os.path.join(args.out_dir, f"fc_step{step}.pt"))
            # Evaluate on DEV seed 555 to track learning and pick best dev checkpoint
            dev_op = eval_dev_acc(eng, tok, "ood_phrasing", 300, seed=555)
            dev_id = eval_dev_acc(eng, tok, "id_template", 300, seed=555)
            print(f"  [dev step {step}] ood_phrasing={dev_op:.1f}%  id_template={dev_id:.1f}%", flush=True)
            history[-1]["dev_ood_phrasing"] = dev_op
            history[-1]["dev_id_template"] = dev_id
            score = dev_op + 0.25 * dev_id
            if score > best_score:
                best_score = score
                torch.save(ck, os.path.join(args.out_dir, "fc_best_dev.pt"))
        with open(os.path.join(args.out_dir, "grpo_log.json"), "w") as f:
            json.dump(history, f, indent=2)

    torch.save({"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
                "config": eng.cfg.__dict__, "step": args.steps, "compact_exec": True},
               os.path.join(args.out_dir, "fc_last.pt"))
    print("GRPO COMPLETE ->", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
