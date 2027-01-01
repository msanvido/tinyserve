#!/usr/bin/env python3
"""Stage 3: Single-lineage GRPO (RLVR) on GPU for 50M Option B model.

- Fresh procedural prompts on every step (zero prompt memorization):
    70% Option B TRAIN schemas (0..25) & TRAIN variants (0..4) ONLY with fresh random values;
    30% clean_words general phrasing schemas.
  Held-out phrasing variant 5 and held-out schemas 26..31 are NEVER sampled.
- Uses logprob-verified `scripts/rl_vm.py:grpo_step` on CUDA.
- Tracks dev accuracy on seed=555 (`ood_phrasing` + `id_template`) to save `fc_best_dev.pt`.
- Saves periodic step checkpoints + `fc_last.pt` to `--out-dir` on Modal Volume.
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
from tinyllmvm.rl_tasks import RLTask, make_rl_task  # noqa: E402
from tinyllmvm.clean_words import make_clean_word_example  # noqa: E402
from tinyllmvm import GreedyController  # noqa: E402
from optionb_words import TRAIN_SCHEMAS, TRAIN_VARIANTS, gen_pair, make_optionb_eval_items  # noqa: E402
from optionb_paraphrases import make_para_rl_task, make_para_eval_items  # noqa: E402
from tinyllmvm.clean_compiler import compile_clean_program  # noqa: E402


def make_optb_rl_task(tok, rng: random.Random) -> RLTask:
    """Prompt from train schemas & train variants ONLY (never held-out variant 5 / schemas 26..31)."""
    for _ in range(25):
        s = rng.choice(TRAIN_SCHEMAS)
        v = rng.choice(TRAIN_VARIANTS)
        q, code = gen_pair(rng, s, v)
        cp = compile_clean_program(tok, q, code, max_seq_len=900, min_ops=1)
        if cp is not None:
            return RLTask(fam="optb_rl", prompt=cp.prompt, gold=int(cp.ans),
                          target_seq=[int(cp.ans)], soft_max_prints=4)
    raise RuntimeError("could not generate optionb RL task")


def eval_dev_acc(eng, tok, split: str, n: int, seed: int = 555) -> float:
    items = make_optionb_eval_items(tok, split, n=n, seed=seed)
    ok = 0
    for it in items:
        res = eng.generate(it["prompt"], GreedyController(), max_new=240)
        if res.output and abs(res.output[-1] - it["gold"]) < 1e-6:
            ok += 1
    return 100.0 * ok / len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="/vol/sft_work")
    ap.add_argument("--ckpt", default="/vol/sft_work/fc.pt")
    ap.add_argument("--out-dir", default="/vol/rl_work")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--oversample", type=int, default=4)
    ap.add_argument("--epochs-per-batch", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--save-every", type=int, default=75)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--pool-type", choices=["orig", "para"], default="orig")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wdir = os.path.dirname(args.ckpt)
    eng = make_engine(wdir, args.ckpt, device)
    for p in eng.model.parameters():
        p.requires_grad_(True)
    eng.model.eval()

    ref = copy.deepcopy(eng.model)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    tok = eng.tok
    shutil.copyfile(os.path.join(wdir, "tokenizer.json"), os.path.join(args.out_dir, "tokenizer.json"))

    def eval_opb(n_items):
        items = make_para_eval_items(tok, n=n_items, seed=555)
        ok = 0
        for it in items:
            res = eng.generate(it["prompt"], GreedyController(), max_new=240)
            if res.output and abs(res.output[-1] - it["gold"]) < 1e-6:
                ok += 1
        return 100.0 * ok / len(items)

    use_para = (args.pool_type == "para")
    n_dev = 150 if use_para else 200
    dev0_op = eval_dev_acc(eng, tok, "ood_phrasing", n_dev, seed=555)
    dev0_id = eval_dev_acc(eng, tok, "id_template", n_dev, seed=555)
    dev0_pb = eval_opb(150) if use_para else None

    def dev_score(op, id_, pb):
        if pb is not None:
            return 0.5 * op + 0.5 * pb + 0.25 * id_
        return op + 0.25 * id_

    print(f"Initial dev (seed=555): ood_phrasing={dev0_op:.1f}% id_template={dev0_id:.1f}%"
          + (f" ood_phrasing_b={dev0_pb:.1f}%" if dev0_pb is not None else ""), flush=True)

    init_ck = {"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
               "config": eng.cfg.__dict__, "step": 0, "compact_exec": True}
    torch.save(init_ck, os.path.join(args.out_dir, "fc_step0.pt"))
    best_score = dev_score(dev0_op, dev0_id, dev0_pb)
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
            r = rng.random()
            if use_para:
                if r < 0.80:
                    return make_para_rl_task(tok, rng)
                for _ in range(10):
                    d = make_clean_word_example(tok, rng)
                    if d is not None:
                        return RLTask(fam="cw_rl", prompt=d["prompt"], gold=int(d["target"][0]),
                                      target_seq=[int(d["target"][0])], soft_max_prints=4)
                return make_para_rl_task(tok, rng)
            if r < 0.70:
                return make_optb_rl_task(tok, rng)
            if r < 0.92:
                for _ in range(10):
                    d = make_clean_word_example(tok, rng)
                    if d is not None:
                        return RLTask(fam="cw_rl", prompt=d["prompt"], gold=int(d["target"][0]),
                                      target_seq=[int(d["target"][0])], soft_max_prints=4)
            return make_optb_rl_task(tok, rng)

        st = grpo_step(eng, ref, opt, task_factory, gargs, rng, step)
        eng.model.eval()
        history.append({"step": step, **{k: v for k, v in st.items() if k != "per_task"}})

        if step % 5 == 0 or step == 1:
            el = (time.time() - t0) / 60
            eta = el / step * (args.steps - step)
            print(f"GRPO step {step:4d}/{args.steps} | r={st['mean_reward']:.3f} pass={st['pass_rate']:.3f} "
                  f"kl={st['kl']:.4f} gn={st['grad_norm']:.2f} act={st['active_groups']}/{st['groups_tried']} "
                  f"| elapsed {el:.1f}m ETA {eta:.1f}m", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            ck = {"model": {k: v.detach().cpu() for k, v in eng.model.state_dict().items()},
                  "config": eng.cfg.__dict__, "step": step, "compact_exec": True}
            torch.save(ck, os.path.join(args.out_dir, f"fc_step{step}.pt"))
            dev_op = eval_dev_acc(eng, tok, "ood_phrasing", n_dev, seed=555)
            dev_id = eval_dev_acc(eng, tok, "id_template", n_dev, seed=555)
            dev_pb = eval_opb(150) if use_para else None
            print(f"  [dev step {step}] ood_phrasing={dev_op:.1f}%  id_template={dev_id:.1f}%"
                  + (f"  ood_phrasing_b={dev_pb:.1f}%" if dev_pb is not None else ""), flush=True)
            history[-1]["dev_ood_phrasing"] = dev_op
            history[-1]["dev_id_template"] = dev_id
            if dev_pb is not None:
                history[-1]["dev_ood_phrasing_b"] = dev_pb
            score = dev_score(dev_op, dev_id, dev_pb)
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
