#!/usr/bin/env python3
"""Stage 2 GPU SFT for 50M Option B model (runs on Modal after pretrain, or locally for dry-run tests).

- Expands pretrain base (vocab 1024) -> 1055 action vocab via embedding row copy.
- Trains on clean local-RPN Option B traces (26 train schemas x 5 train paraphrases ONLY) +
  decontaminated clean variable-faithful TinyGSM traces + clean AST traces + core VM replay + prose slices.
- Policy-only loss masking (prompts and `=ans;` observations masked out).
- Saves to persistent out-dir (Modal Volume): tokenizer.json, fc_best.pt, fc_step*.pt, fc.pt, train_log.json.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gpu_50m"))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tinyllmvm.tokenizer import BPETokenizer  # noqa: E402
from tinyllmvm.clean_compiler import compile_clean_program, make_sft_dict  # noqa: E402
from tinyllmvm.ast_sft import make_ast_sft_dataset  # noqa: E402
from tinyllmvm.tasks import make_dataset, make_task, make_algo_task  # noqa: E402
from tinyllmvm.ramtasks import make_ram_task  # noqa: E402
from tinyllmvm.algos import ALGO_FAMILIES  # noqa: E402

from sft_utils import (  # noqa: E402
    expand_compacted_examples, make_batch, masked_cross_entropy, LengthBucketSampler, build_model_from_base,
)
from optionb_words import make_optionb_sft_example, make_optionb_eval_items  # noqa: E402

WORD_NGRAM = re.compile(r"[a-z0-9]+")


def build_contamination_sets(raw_dir: str):
    """Download GSM8K test & SVAMP on demand for 8-gram contamination filtering (no training on them)."""
    import urllib.request
    os.makedirs(raw_dir, exist_ok=True)
    exact, ngrams = set(), set()
    gsm_path = os.path.join(raw_dir, "gsm8k_test.jsonl")
    if not os.path.exists(gsm_path):
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
            gsm_path,
        )
    for l in open(gsm_path):
        if l.strip():
            q = json.loads(l)["question"]
            w = WORD_NGRAM.findall(q.lower())
            exact.add(" ".join(w))
            for i in range(len(w) - 8 + 1):
                ngrams.add(tuple(w[i:i + 8]))
    sv_path = os.path.join(raw_dir, "svamp.json")
    if not os.path.exists(sv_path):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json", sv_path)
    for s in json.load(open(sv_path)):
        q = s["Body"] + " " + s["Question"]
        w = WORD_NGRAM.findall(q.lower())
        exact.add(" ".join(w))
        for i in range(len(w) - 8 + 1):
            ngrams.add(tuple(w[i:i + 8]))
    return exact, ngrams


def is_contaminated(q: str, exact: set, ngrams: set) -> bool:
    w = WORD_NGRAM.findall(q.lower())
    if " ".join(w) in exact:
        return True
    for i in range(max(0, len(w) - 8 + 1)):
        if tuple(w[i:i + 8]) in ngrams:
            return True
    return False


def download_hf(url: str, dst: str):
    import urllib.request
    if os.path.exists(dst) and os.path.getsize(dst) > 10_000_000:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "tinyllmvm-sft/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst + ".part", "wb") as f:
        while True:
            b = r.read(8 * 1024 * 1024)
            if not b:
                break
            f.write(b)
    os.replace(dst + ".part", dst)
    return dst


def build_clean_tinygsm_sft(tok, n_target: int, raw_dir: str, max_seq_len: int = 960):
    exact, ngrams = build_contamination_sets(raw_dir)
    seen_q = set()
    pool = []
    shard = 0
    scanned = 0
    t0 = time.time()
    while len(pool) < n_target and shard < 6:
        local_p = os.path.join(raw_dir, f"sft_gsm_{shard}.parquet")
        download_hf(f"https://huggingface.co/api/datasets/TinyGSM/TinyGSM/parquet/default/train/{shard}.parquet", local_p)
        pf = pq.ParquetFile(local_p)
        for batch in pf.iter_batches(batch_size=2048, columns=["question", "code"]):
            for q, c in zip(batch.column("question").to_pylist(), batch.column("code").to_pylist()):
                scanned += 1
                if not q or not c:
                    continue
                key = " ".join(q.lower().split())[:140]
                if key in seen_q:
                    continue
                cp = compile_clean_program(tok, q, c, max_seq_len=max_seq_len, min_ops=2)
                if cp is None or is_contaminated(cp.question, exact, ngrams):
                    continue
                seen_q.add(key)
                pool.append(make_sft_dict(cp, fam="clean_tinygsm"))
                if len(pool) >= n_target:
                    break
            if len(pool) >= n_target:
                break
        shard += 1
    print(f"clean tinygsm pool: {len(pool):,} compiled from {scanned:,} rows across {shard} shards ({time.time()-t0:.1f}s)", flush=True)
    return pool


def build_prose_replay_from_bins(pretrain_dir: str, n: int, seq_len: int = 96, seed: int = 42):
    rng = random.Random(seed)
    eos = 1023
    out = []
    sources = ["stories.bin", "web.bin", "cosmo.bin"]
    paths = [os.path.join(pretrain_dir, f) for f in sources if os.path.exists(os.path.join(pretrain_dir, f))]
    if not paths:
        return []
    arrs = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
    for i in range(n):
        arr = arrs[i % len(arrs)]
        st = int(rng.integers(0, len(arr) - seq_len - 4))
        seg = [int(x) for x in arr[st:st + seq_len]]
        ids = [eos] + seg + [eos]
        # mask loss on first ~20 tokens (prompt context) and EOS separator, supervise body
        loss_mask = [0] * 21 + [1] * (len(ids) - 22) + [0]
        # Keep action ids out of pure text (bins are all <1024 except 1023 sep)
        loss_mask = [m if t < 1024 else 0 for t, m in zip(ids, loss_mask)]
        out.append({"fam": "prose", "ids": ids, "loss_mask": loss_mask})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-dir", default="/vol/pretrain_work")
    ap.add_argument("--out-dir", default="/vol/sft_work")
    ap.add_argument("--preset", default="fifty")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32, help="micro-batch per forward")
    ap.add_argument("--grad-accum", type=int, default=2, help="effective batch = batch*grad_accum")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--scale", type=float, default=1.0, help="scale data sizes for dry-run (<1 runs on CPU)")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and args.scale >= 1) else "cpu")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    pretrain_dir = args.pretrain_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    tok_path = os.path.join(pretrain_dir, "tokenizer.json")
    tok = BPETokenizer.load(tok_path)
    shutil.copyfile(tok_path, os.path.join(out_dir, "tokenizer.json"))

    base_path = os.path.join(pretrain_dir, "base.pt")
    if not os.path.exists(base_path):
        base_path = os.path.join(pretrain_dir, "base_last.pt")
    model, cfg = build_model_from_base(base_path, device, vocab_size=1055, preset=args.preset)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    print(f"SFT model on {device}: {sum(p.numel() for p in model.parameters()):,} params, vocab {cfg.vocab_size}", flush=True)

    s = args.scale
    t_data = time.time()
    ml = cfg.max_seq_len - 16

    n_optb = max(50, int(140000 * s))
    rng_ob = random.Random(101)
    tr_optb_raw = []
    while len(tr_optb_raw) < n_optb:
        d = make_optionb_sft_example(tok, rng_ob)
        if d is not None:
            tr_optb_raw.append(d)
    print(f"Option B train pool ready: {len(tr_optb_raw):,} ({time.time()-t_data:.1f}s)", flush=True)

    tr_tg_raw = build_clean_tinygsm_sft(tok, max(50, int(120000 * s)), os.path.join(out_dir, "raw_sft"), max_seq_len=ml)
    tr_ast_raw = make_ast_sft_dataset(tok, max(50, int(40000 * s)), seed=777, target_style="rpn", spacing="mixed", digit_profile="standard")
    tr_core_raw = make_dataset(tok, max(50, int(35000 * s)), seed=1, split="train")
    tr_dyn_raw = [make_task(tok, random.Random(9100 + i), fam="dyn_tool", split="train") for i in range(max(20, int(15000 * s)))]
    tr_expr_raw = [make_task(tok, random.Random(9200 + i), fam="expr", split="train") for i in range(max(20, int(10000 * s)))]
    tr_ram_raw = [make_ram_task(tok, random.Random(9300 + i), split="train") for i in range(max(20, int(10000 * s)))]
    tr_algo_raw = [make_algo_task(tok, random.Random(9400 + i), random.Random(9400 + i).choice(ALGO_FAMILIES), split="train") for i in range(max(20, int(10000 * s)))]

    all_groups = [tr_optb_raw, tr_tg_raw, tr_ast_raw, tr_core_raw, tr_dyn_raw, tr_expr_raw, tr_ram_raw, tr_algo_raw]
    tr_nc = []
    rng_nc = random.Random(5)
    for g in all_groups:
        tr_nc.extend(ex for ex in g if rng_nc.random() < 0.2)
    exp_groups = [expand_compacted_examples(g) for g in all_groups]
    tr_optb, tr_tg, tr_ast, tr_core, tr_dyn, tr_expr, tr_ram, tr_algo = exp_groups
    tr_nc = expand_compacted_examples(tr_nc)
    tr_prose = build_prose_replay_from_bins(pretrain_dir, max(50, int(15000 * s))) if s >= 1 else []

    tr = tr_optb + tr_tg + tr_ast + tr_core + tr_dyn + tr_expr + tr_ram + tr_algo + tr_nc + tr_prose

    # Dev set for checkpoint selection (seed=555 — separate from final test seed=999)
    va_core = expand_compacted_examples(make_dataset(tok, 320, seed=2, split="train"))
    va_all = va_core + expand_compacted_examples(tr_tg[:300])
    print(f"SFT DATA total {len(tr):,} (optb={len(tr_optb):,}, tinygsm={len(tr_tg):,}) | assembly {time.time()-t_data:.1f}s", flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    use_amp = (device.type == "cuda")
    if use_amp and torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 20.0 and args.batch > 16:
        eff = args.batch * args.grad_accum
        args.batch = 16
        args.grad_accum = max(1, eff // 16)
        print(f"SFT auto-scaled batch={args.batch}, grad_accum={args.grad_accum} for <20 GiB GPU", flush=True)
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
    history = {"train": [], "val": [], "meta": {"init": base_path, "steps": args.steps, "lr": args.lr}}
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
            ck = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                  "config": cfg.__dict__, "step": step, "val_loss": vl, "compact_exec": True}
            torch.save(ck, os.path.join(out_dir, f"fc_step{step+1}.pt"))
            if vl < best:
                best = vl
                torch.save(ck, os.path.join(out_dir, "fc_best.pt"))
                torch.save(ck, os.path.join(out_dir, "fc.pt"))

    # Always write final weights alias as fc_last.pt too
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg.__dict__, "step": args.steps - 1, "val_loss": history["val"][-1]["policy_loss"], "compact_exec": True},
               os.path.join(out_dir, "fc_last.pt"))
    with open(os.path.join(out_dir, "train_log.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"SFT DONE in {(time.time()-t0)/60:.1f}m -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
