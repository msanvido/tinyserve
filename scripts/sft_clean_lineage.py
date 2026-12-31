#!/usr/bin/env python3
"""Clean single-lineage SFT on 10.5M from ORIGINAL `weights_10m/fc.pt` (zero TinyGSM compiler bug history).

Uses `tinyllmvm/clean_compiler.py` variable-faithful local-RPN traces (no <i32.const> inlining of computed
intermediates, no free-text labels before <exec>, <print> once at end) + clean core replay pools.
Policy-only loss masking (observations `=ans;` masked out). Writes ONLY inside `--out-dir` in worktree.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time

MAIN_ROOT = "/Users/marco/src/tinyserve"
WORK_ROOT = "/Users/marco/src/tinyserve-rl"
sys.path.insert(0, MAIN_ROOT)


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cc_mod = _load_mod("tinyllmvm.clean_compiler", os.path.join(WORK_ROOT, "tinyllmvm", "clean_compiler.py"))
cw_mod = _load_mod("tinyllmvm.clean_words", os.path.join(WORK_ROOT, "tinyllmvm", "clean_words.py"))
train_mod = _load_mod("main_train_clean_sft", os.path.join(MAIN_ROOT, "train.py"))
from tinyllmvm.tinygsm_vm import load_eval_contamination_index, _is_contaminated  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from tinyllmvm.model import Config, Transformer  # noqa: E402
from tinyllmvm.isa import ACTION_NAMES, BASE  # noqa: E402
from tinyllmvm.tasks import make_dataset, make_task, make_algo_task  # noqa: E402
from tinyllmvm.algos import ALGO_FAMILIES  # noqa: E402
from tinyllmvm.ramtasks import make_ram_task  # noqa: E402


def build_clean_tinygsm_pool(tok, target_n: int, val_n: int, start_shard: int = 0, skip_rows: int = 0):
    exact, ngrams = load_eval_contamination_index()
    seen_q = set()
    pool, val_pool = [], []
    scanned = 0
    t0 = time.time()
    for shard in range(start_shard, 6):
        if len(pool) >= target_n and len(val_pool) >= val_n:
            break
        path = os.path.join(MAIN_ROOT, f"pretrain/data/public/tinygsm_{shard}.parquet")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=["question", "code"]):
            for q, c in zip(batch.column("question").to_pylist(), batch.column("code").to_pylist()):
                scanned += 1
                if scanned <= skip_rows:
                    continue
                if not q or not c:
                    continue
                key = " ".join(q.lower().split())[:140]
                if key in seen_q:
                    continue
                cp = cc_mod.compile_clean_program(tok, q, c, max_seq_len=960)
                if cp is None:
                    continue
                if _is_contaminated(cp.question, exact, ngrams):
                    continue
                seen_q.add(key)
                ex = cc_mod.make_sft_dict(cp)
                if len(val_pool) < val_n:
                    val_pool.append(ex)
                elif len(pool) < target_n:
                    pool.append(ex)
                else:
                    break
            if len(pool) >= target_n and len(val_pool) >= val_n:
                break
        print(f"  clean tinygsm after shard {shard}: pool={len(pool):,} val={len(val_pool):,} scanned={scanned:,} ({time.time()-t0:.1f}s)", flush=True)
    return pool, val_pool, scanned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(MAIN_ROOT, "weights_10m", "fc.pt"))
    ap.add_argument("--tokenizer-dir", default=os.path.join(MAIN_ROOT, "weights_10m"))
    ap.add_argument("--out-dir", default=os.path.join(WORK_ROOT, "weights_10m_clean_sft"))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--n-clean-gsm", type=int, default=150000)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--skip-rows", type=int, default=0)
    ap.add_argument("--n-clean-words", type=int, default=0)
    ap.add_argument("--n-core", type=int, default=30000)
    ap.add_argument("--n-dyn", type=int, default=12000)
    ap.add_argument("--n-expr", type=int, default=12000)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--seed", type=int, default=31337)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)
    s = args.scale
    if s < 1:
        args.steps = 6

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    assert cfg.vocab_size == 1055 and cfg.max_seq_len == 1024
    model = Transformer(cfg)
    model.load_state_dict(ck["model"])
    tok = train_mod.BPETokenizer.load(os.path.join(args.tokenizer_dir, "tokenizer.json"))
    print(f"Init: {args.init} ({sum(p.numel() for p in model.parameters()):,} params, clean original lineage)", flush=True)

    t_data = time.time()
    target_clean = max(50, int(args.n_clean_gsm * s))
    tr_clean_raw, va_clean_raw, scanned = build_clean_tinygsm_pool(tok, target_clean, max(32, int(256 * s)), skip_rows=args.skip_rows)

    tr_cw_raw = []
    if args.n_clean_words > 0:
        cw_rng = random.Random(5566)
        n_want = int(args.n_clean_words * s)
        while len(tr_cw_raw) < n_want:
            d = cw_mod.make_clean_word_example(tok, cw_rng)
            if d is not None:
                tr_cw_raw.append(d)
    print(f"clean_words pool ready: {len(tr_cw_raw):,} ({time.time()-t_data:.1f}s)", flush=True)

    tr_core_raw = make_dataset(tok, int(args.n_core * s), seed=1, split="train")
    tr_dyn_raw = [make_task(tok, random.Random(9100 + i), fam="dyn_tool", split="train") for i in range(int(args.n_dyn * s))]
    tr_expr_raw = [make_task(tok, random.Random(9200 + i), fam="expr", split="train") for i in range(int(args.n_expr * s))]
    tr_ram_raw = [make_ram_task(tok, random.Random(9300 + i), split="train") for i in range(int(10000 * s))]
    tr_algo_raw = [make_algo_task(tok, random.Random(9400 + i), random.Random(9400 + i).choice(ALGO_FAMILIES), split="train")
                   for i in range(int(6000 * s))]

    compact_exec = bool(ck.get("compact_exec", True))
    groups = [tr_clean_raw, tr_cw_raw, tr_core_raw, tr_dyn_raw, tr_expr_raw, tr_ram_raw, tr_algo_raw]
    tr_nc = []
    if compact_exec:
        rng_nc = random.Random(5)
        for g in groups:
            tr_nc.extend(ex for ex in g if rng_nc.random() < 0.25)
        tr_clean, tr_cw, tr_core, tr_dyn, tr_expr, tr_ram, tr_algo = [train_mod.expand_compacted_examples(g) for g in groups]
        va_clean = train_mod.expand_compacted_examples(va_clean_raw)
        tr_nc = train_mod.expand_compacted_examples(tr_nc)
    else:
        tr_clean, tr_cw, tr_core, tr_dyn, tr_expr, tr_ram, tr_algo = groups
        va_clean = va_clean_raw
        tr_nc = []

    prose_cache = os.path.join(args.out_dir, "prose_cache_clean.pt")
    round1_cache = os.path.join(WORK_ROOT, "weights_10m_clean_sft", "prose_cache_clean.pt")
    if not os.path.exists(prose_cache) and os.path.exists(round1_cache) and s >= 1:
        shutil.copyfile(round1_cache, prose_cache)
    tr_prose = train_mod.sample_base_prose(
        os.path.join(MAIN_ROOT, "weights", "base.pt"), tok, max(64, int(12000 * s)),
        device="cpu", seed=42, seq_len=96, cache_path=prose_cache) if s >= 1 else []
    va_prose = train_mod.sample_base_prose(
        os.path.join(MAIN_ROOT, "weights", "base.pt"), tok, 128,
        device="cpu", seed=999, n_unique=256, seq_len=96, cache_path=prose_cache) if s >= 1 else []

    tr = tr_clean + tr_cw + tr_core + tr_dyn + tr_expr + tr_ram + tr_algo + tr_nc + tr_prose
    va_core = train_mod.expand_compacted_examples(make_dataset(tok, 320, seed=2, split="train"))
    va_all = va_core + va_clean
    shutil.copyfile(os.path.join(args.tokenizer_dir, "tokenizer.json"), os.path.join(args.out_dir, "tokenizer.json"))

    print(f"DATA total {len(tr):,} (clean_tinygsm={len(tr_clean):,}, core={len(tr_core):,}, dyn={len(tr_dyn):,}) | "
          f"supervised tokens {sum(sum(x['loss_mask']) for x in tr):,} | assembly {time.time()-t_data:.1f}s", flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    sampler = train_mod.LengthBucketSampler(tr, args.batch, seed=args.seed, max_seq_len=cfg.max_seq_len)

    @torch.no_grad()
    def eval_loss(dataset, n_max=640):
        model.eval()
        ls = []
        n = min(len(dataset), n_max)
        order = sorted(range(n), key=lambda i: len(dataset[i]["ids"]))
        for i0 in range(0, n, args.batch):
            idx = order[i0:i0 + args.batch]
            x, y = train_mod.make_batch(dataset, idx, mask_obs=True, max_seq_len=cfg.max_seq_len, quantize_len=False)
            ls.append(train_mod.masked_cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1)).item())
        model.train()
        return sum(ls) / max(1, len(ls))

    warmup = args.warmup if s >= 1 else 2
    steps = args.steps
    t0 = time.time()
    best = float("inf")
    seen_tokens = 0
    history = {"train": [], "val": [], "meta": {"init": args.init, "steps": steps, "lr": args.lr, "n_clean_gsm": len(tr_clean)}}
    model.train()
    for step in range(steps):
        if step < warmup:
            lr = args.lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = args.lr * 0.05 + 0.95 * args.lr * 0.5 * (1 + math.cos(math.pi * prog))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        idx = sampler.next_batch()
        x, y = train_mod.make_batch(tr, idx, mask_obs=True, max_seq_len=cfg.max_seq_len, quantize_len=False)
        seen_tokens += int(x.numel())
        loss = train_mod.masked_cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 250 == 0 or step == steps - 1:
            el = time.time() - t0
            tps = seen_tokens / max(1e-9, el)
            eta = el / (step + 1) * (steps - step - 1)
            print(f"step {step:5d} lr {lr:.2e} loss {loss.item():.4f} ({tps:,.0f} tok/s, elapsed {el/60:.1f}m, ETA {eta/60:.1f}m)", flush=True)
            history["train"].append({"step": step, "lr": round(lr, 7), "loss": round(float(loss.item()), 4)})
        if (step + 1) % 2000 == 0 or step == steps - 1 or s < 1:
            vl = eval_loss(va_all)
            pl = eval_loss(va_prose, n_max=128) if va_prose else float("nan")
            print(f"   val combined policy_loss {vl:.4f} prose_loss {pl:.4f}", flush=True)
            history["val"].append({"step": step + 1, "policy_loss": round(vl, 5), "prose_loss": round(pl, 4)})
            # Always save periodic snapshot (and best)
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "config": cfg.__dict__, "step": step, "val_loss": vl, "compact_exec": compact_exec},
                       os.path.join(args.out_dir, f"fc_step{step+1}.pt"))
            if vl < best:
                best = vl
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "config": cfg.__dict__, "step": step, "val_loss": vl, "compact_exec": compact_exec},
                           os.path.join(args.out_dir, "fc_best.pt"))

    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg.__dict__, "step": steps - 1,
                "val_loss": history["val"][-1]["policy_loss"] if history["val"] else None,
                "compact_exec": compact_exec},
               os.path.join(args.out_dir, "fc.pt"))
    with open(os.path.join(args.out_dir, "train_log.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"DONE clean SFT in {(time.time()-t0)/60:.1f}m -> {args.out_dir}/fc.pt", flush=True)


if __name__ == "__main__":
    main()
