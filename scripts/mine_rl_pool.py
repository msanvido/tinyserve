#!/usr/bin/env python3
"""Difficulty mining for GRPO (Option 1): pre-filter prompts to pass@K in [lo, hi].

Runs K sampled rollouts per candidate prompt on a 10.5M checkpoint and keeps prompts whose
empirical pass rate lies inside [lo, hi] (default 0.125..0.75 at K=8 -> 1..6 correct out of 8).
Output JSON entries contain ONLY prompt strings + expected outputs (no reference traces or tool
state), ready for `scripts/rl_vm.py --pool-json mined_pool.json`.

Sources of fresh candidates (all decontaminated from GSM8K *test* / SVAMP):
  - gsm8k_train : GSM8K train questions with gold `####` answer (outcome-only reward).
  - wordmath    : freshly generated `wordmath` multi-step word problems.
  - ast_sft     : freshly generated AST expressions with exact Python oracle value.
  - ram         : `ramtasks` families (included only if they land in [lo, hi] pass band).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time

WORK_ROOT = "/Users/marco/src/tinyserve-rl"
MAIN_ROOT = "/Users/marco/src/tinyserve"
sys.path.insert(0, MAIN_ROOT)
sys.path.insert(0, WORK_ROOT)


def load_ast_sft_module():
    spec = importlib.util.spec_from_file_location("tinyllmvm.ast_sft", os.path.join(WORK_ROOT, "tinyllmvm", "ast_sft.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tinyllmvm.ast_sft"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="", help="checkpoint dir containing tokenizer.json")
    ap.add_argument("--ckpt", default="", help="explicit .pt file (e.g. weights_10m_sft4/fc.pt)")
    ap.add_argument("--out", default=os.path.join(WORK_ROOT, "rl_pool_mined.json"))
    ap.add_argument("--n-candidates", type=int, default=1000, help="fallback candidate prompts per source group")
    ap.add_argument("--n-gsm", type=int, default=600)
    ap.add_argument("--n-wm", type=int, default=400)
    ap.add_argument("--n-ast", type=int, default=200)
    ap.add_argument("--n-ram", type=int, default=100)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lo", type=float, default=0.125)
    ap.add_argument("--hi", type=float, default=0.75)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=340)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    sys.path.insert(0, os.path.join(WORK_ROOT, "scripts"))
    from rl_vm import make_engine, RecordingController, run_rollout
    from tinyllmvm.rl_tasks import RLTask, make_gsm8k_train_task, make_rl_task, score_rollout
    ast_sft = load_ast_sft_module()

    wdir = args.weights or os.path.dirname(args.ckpt)
    eng = make_engine(wdir, args.ckpt, "cpu")
    tok = eng.tok
    print(f"Mining RL pool on {args.ckpt or wdir} ({sum(p.numel() for p in eng.model.parameters()):,} params)", flush=True)

    rng = random.Random(args.seed)
    candidates: list[RLTask] = []

    # 1. GSM8K train
    for _ in range(args.n_gsm):
        candidates.append(make_gsm8k_train_task(rng, os.path.join(MAIN_ROOT, "pretrain/data/public/gsm8k_train.jsonl"),
                                                max_prompt_tokens=170, tok=tok))
    # 2. wordmath
    n_wm = 0
    while n_wm < args.n_wm:
        t = make_rl_task(tok, rng, fam="wordmath")
        if len(tok.encode(t.prompt)) <= 190:
            candidates.append(t)
            n_wm += 1
    # 3. fresh AST prompts (spaced & tight balanced via digit profiles) with Python gold
    n_ast = 0
    while n_ast < args.n_ast:
        dp = rng.choice(["standard", "heavy_multi"])
        d = ast_sft.make_ast_sft_example(tok, rng, target_style="rpn", spacing="mixed",
                                         digit_profile=dp, prompt_variety=0.05)
        candidates.append(RLTask(fam="ast_rl", prompt=d["prompt"], gold=int(d["target"][0]),
                                 target_seq=[int(d["target"][0])], soft_max_prints=4, level=1))
        n_ast += 1
    # 4. RAM candidates
    ram_fams = ["ram0", "ram1", "ram2", "ram3", "ram5", "ram6", "ram7"]
    for i in range(args.n_ram):
        fam = ram_fams[i % len(ram_fams)]
        candidates.append(make_rl_task(tok, rng, fam=fam, level=1))

    rng.shuffle(candidates)
    kept = []
    t0 = time.time()
    by_src: dict[str, list[int]] = {}

    for idx, t in enumerate(candidates):
        hits = 0
        rews = []
        for k in range(args.k):
            ctrl = RecordingController(temp=args.temp, top_k=args.top_k)
            r = run_rollout(eng, t.prompt, ctrl, max_new=args.max_new,
                            seed=args.seed + idx * 97 + k * 1000003, tools=t.tools)
            sc = score_rollout(t, r["result"].output, ram=r["ram"], faults=r["result"].faults,
                               finished=r["result"].success, calls=r["tool_calls"])
            hits += int(sc["correct"])
            rews.append(sc["reward"])
        pr = hits / args.k
        mu = sum(rews) / len(rews)
        rstd = (sum((x - mu) ** 2 for x in rews) / max(1, len(rews) - 1)) ** 0.5

        is_kept = (args.lo <= pr <= args.hi) and rstd > 1e-4
        src = t.fam
        by_src.setdefault(src, [0, 0])
        by_src[src][1] += 1
        if is_kept:
            by_src[src][0] += 1
            kept.append({
                "fam": t.fam, "prompt": t.prompt, "gold": t.gold,
                "expected_prints": t.expected_prints, "target_seq": t.target_seq,
                "soft_max_prints": t.soft_max_prints,
                "pass_rate": round(pr, 4), "reward_std": round(rstd, 4),
            })
        if (idx + 1) % 50 == 0:
            el = time.time() - t0
            eta = el / (idx + 1) * (len(candidates) - idx - 1)
            print(f"  [{idx+1}/{len(candidates)}] kept {len(kept)} ({100*len(kept)/(idx+1):.1f}%) "
                  f"elapsed {el/60:.1f}m ETA {eta/60:.1f}m", flush=True)
            with open(args.out + ".partial", "w") as f:
                json.dump(kept, f)

    with open(args.out, "w") as f:
        json.dump(kept, f)
    summary = {
        "total_candidates": len(candidates), "total_kept": len(kept),
        "band": [args.lo, args.hi], "k": args.k, "elapsed_min": round((time.time() - t0) / 60, 2),
        "by_family": {k: {"kept": v[0], "tested": v[1], "keep_frac": round(v[0] / max(1, v[1]), 3)}
                      for k, v in sorted(by_src.items())},
    }
    with open(args.out + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved {len(kept)} borderline prompts -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
