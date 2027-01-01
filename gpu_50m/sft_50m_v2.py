#!/usr/bin/env python3
"""Stage 2b SFT round 2 for 50M: paraphrase-diverse Option B + clean TinyGSM + replay.

Continues from an already-trained SFT checkpoint (single-lineage gradient training) with a fresh
lower cosine schedule. Never samples benchmark skeletons (enforced inside optionb_paraphrases).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gpu_50m"))

import torch  # noqa: E402

from tinyllmvm.tokenizer import BPETokenizer  # noqa: E402
from tinyllmvm.model import Config, Transformer  # noqa: E402
from tinyllmvm.ast_sft import make_ast_sft_dataset  # noqa: E402
from tinyllmvm.tasks import make_dataset, make_task, make_algo_task  # noqa: E402
from tinyllmvm.ramtasks import make_ram_task  # noqa: E402
from tinyllmvm.algos import ALGO_FAMILIES  # noqa: E402

from sft_utils import expand_compacted_examples, make_batch, masked_cross_entropy, LengthBucketSampler  # noqa: E402
from sft_50m import build_clean_tinygsm_sft, build_prose_replay_from_bins  # noqa: E402
from optionb_words import make_optionb_sft_example  # noqa: E402
from optionb_paraphrases import make_para_sft_example  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-dir", default="/vol/pretrain_work")
    ap.add_argument("--init-ckpt", default="/vol/sft2_work/fc_step5000.pt")
    ap.add_argument("--out-dir", default="/vol/sft3_work")
    ap.add_argument("--raw-cache-dir", default="")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=3131)
    args = ap.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and args.scale >= 1) else "cpu")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    tok = BPETokenizer.load(os.path.join(args.pretrain_dir, "tokenizer.json"))
    shutil.copyfile(os.path.join(args.pretrain_dir, "tokenizer.json"), os.path.join(args.out_dir, "tokenizer.json"))

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    model = Transformer(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.train()
    print(f"SFT-v2 model on {device}: {sum(p.numel() for p in model.parameters()):,} params, init {args.init_ckpt}", flush=True)

    s = args.scale
    ml = cfg.max_seq_len - 16
    t_data = time.time()

    n_para = max(50, int(180000 * s))
    rng_pa = random.Random(202)
    tr_para_raw = []
    while len(tr_para_raw) < n_para:
        d = make_para_sft_example(tok, rng_pa)
        if d is not None:
            tr_para_raw.append(d)
    print(f"Para pool ready: {len(tr_para_raw):,} ({time.time()-t_data:.1f}s)", flush=True)

    n_optb = max(30, int(50000 * s))
    rng_ob = random.Random(101)
    tr_optb_raw = []
    while len(tr_optb_raw) < n_optb:
        d = make_optionb_sft_example(tok, rng_ob)
        if d is not None:
            tr_optb_raw.append(d)

    raw_dir = args.raw_cache_dir or os.path.join(args.out_dir, "raw_sft")
    tr_tg_raw = build_clean_tinygsm_sft(tok, max(50, int(80000 * s)), raw_dir, max_seq_len=ml)
    tr_ast_raw = make_ast_sft_dataset(tok, max(30, int(20000 * s)), seed=778, target_style="rpn", spacing="mixed", digit_profile="standard")
    tr_core_raw = make_dataset(tok, max(30, int(20000 * s)), seed=11, split="train")
    tr_dyn_raw = [make_task(tok, random.Random(19100 + i), fam="dyn_tool", split="train") for i in range(max(20, int(10000 * s)))]
    tr_expr_raw = [make_task(tok, random.Random(19200 + i), fam="expr", split="train") for i in range(max(20, int(8000 * s)))]
    tr_ram_raw = [make_ram_task(tok, random.Random(19300 + i), split="train") for i in range(max(20, int(6000 * s)))]
    tr_algo_raw = [make_algo_task(tok, random.Random(19400 + i), random.Random(19400 + i).choice(ALGO_FAMILIES), split="train") for i in range(max(20, int(6000 * s)))]

    groups = [tr_para_raw, tr_optb_raw, tr_tg_raw, tr_ast_raw, tr_core_raw, tr_dyn_raw, tr_expr_raw, tr_ram_raw, tr_algo_raw]
    tr_nc = []
    rng_nc = random.Random(5)
    for g in groups:
        tr_nc.extend(ex for ex in g if rng_nc.random() < 0.15)

    exp_groups = [expand_compacted_examples(g) for g in groups]
    tr = [x for g in exp_groups for x in g] + expand_compacted_examples(tr_nc) + build_prose_replay_from_bins(pretrain_dir := args.pretrain_dir, max(50, int(12000 * s)))

    va_core = expand_compacted_examples(make_dataset(tok, 320, seed=2, split="train"))
    va_all = va_core + expand_compacted_examples(tr_tg_raw[:200])
    print(f"SFT-v2 DATA total {len(tr):,} (para={len(exp_groups[0]):,}) | assembly {time.time()-t_data:.1f}s", flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    use_amp = (device.type == "cuda")
    if use_amp and torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 20.0 and args.batch > 16:
        eff = args.batch * args.grad_accum
        args.batch = 16
        args.grad_accum = max(1, eff // 16)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    def lr_at(st):
        if st < args.warmup:
            return args.lr * (st + 1) / args.warmup
        prog = (st - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, prog)))

    @torch.no_grad()
    def eval_loss(dataset, n_max=512):
        model.eval()
        ls = []
        n = min(len(dataset), n_max)
        order = sorted(range(n), key=lambda i: len(dataset[i]["ids"]))
        for i0 in range(0, n, args.batch):
            idx = order[i0:i0 + args.batch]
            x, y = make_batch(dataset, idx, mask_obs=True, max_seq_len=cfg.max_seq_len)
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext():
                logits = model(x)
                ls.append(masked_cross_entropy(logits, y).item())
        model.train()
        return sum(ls) / max(1, len(ls))

    sampler = LengthBucketSampler(tr, args.batch, seed=args.seed, max_seq_len=cfg.max_seq_len)
    history = {"train": [], "val": [], "meta": {"init": args.init_ckpt, "steps": args.steps, "lr": args.lr}}
    best = float("inf")
    seen_tok = 0
    t0 = time.time()
    for step in range(args.steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            idx = sampler.next_batch()
            x, y = make_batch(tr, idx, mask_obs=True, max_seq_len=cfg.max_seq_len)
            seen_tok += int(x.numel())
            x, y = x.to(device), y.to(device)
            if use_amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                    loss = masked_cross_entropy(logits, y) / args.grad_accum
                scaler.scale(loss).backward()
            else:
                logits = model(x)
                loss = masked_cross_entropy(logits, y) / args.grad_accum
                loss.backward()
            accum_loss += float(loss.detach()) * args.grad_accum

        if use_amp:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        if step % 100 == 0 or step == args.steps - 1:
            el = time.time() - t0
            tps = seen_tok / max(1e-6, el)
            eta = (args.steps - step) * (el / (step + 1)) / 60
            print(f"step {step:5d} lr {lr:.2e} loss {accum_loss:.4f} ({tps:,.0f} tok/s, elapsed {el/60:.1f}m, ETA {eta:.1f}m)", flush=True)
            history["train"].append({"step": step, "loss": round(accum_loss, 4), "lr": lr})

        if (step + 1) % 1000 == 0 or step == args.steps - 1:
            vl = eval_loss(va_all)
            print(f"   [val step {step+1}] policy_loss {vl:.4f}", flush=True)
            history["val"].append({"step": step + 1, "policy_loss": round(vl, 5)})
            ck_out = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      "config": cfg.__dict__, "step": step, "val_loss": vl, "compact_exec": True}
            torch.save(ck_out, os.path.join(args.out_dir, f"fc_step{step+1}.pt"))
            if vl < best:
                best = vl
                torch.save(ck_out, os.path.join(args.out_dir, "fc_best.pt"))
                torch.save(ck_out, os.path.join(args.out_dir, "fc.pt"))

    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg.__dict__, "step": args.steps - 1, "val_loss": history["val"][-1]["policy_loss"], "compact_exec": True},
               os.path.join(args.out_dir, "fc_last.pt"))
    with open(os.path.join(args.out_dir, "train_log.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"SFT-v2 DONE in {(time.time()-t0)/60:.1f}m -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
