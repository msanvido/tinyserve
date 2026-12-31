#!/usr/bin/env python3
"""Targeted SFT v4 on the 10.5M model (Option 2): English->program diversity + AST coverage.

Starts from finished SFT `fc_v3.pt` (never modified) and mixes:
  - compiled TinyGSM multi-step stories -> verified VM traces (fc_v3 SFT had n_tinygsm=0!),
  - `wordmath` 15-schema compositional word problems,
  - our `ast_sft.py` dual-target AST generator (4-5 digit leaves in deep trees + 50% tight spacing),
  - modest compiled GSM8K *train* traces,
  - core replay (`make_dataset` + extra `dyn_tool` to repair BFCL + `expr` + algos + RAM + vault),
  - base prose replay + 25% non-compacted sequences (same as main train.py).

Uses main checkout's `tinyllmvm` package (so `wordmath`, `tinygsm_vm`, `gsm8k_vm` import cleanly) and
`train.py`'s exact helpers (`expand_compacted_examples`, `LengthBucketSampler`, `make_batch`,
`masked_cross_entropy`, `sample_base_prose`). Writes ONLY to `--out-dir` inside our worktree.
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
sys.path.insert(0, MAIN_ROOT)  # main tinyllmvm package (has wordmath.py, tinygsm_vm.py, gsm8k_vm.py)


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


train_mod = _load_mod("main_train_for_sft4", os.path.join(MAIN_ROOT, "train.py"))
# load worktree ast_sft under package namespace so relative imports resolve against main tinyllmvm
ast_sft_mod = _load_mod("tinyllmvm.ast_sft", os.path.join(WORK_ROOT, "tinyllmvm", "ast_sft.py"))

import torch  # noqa: E402
from tinyllmvm.model import Config, Transformer  # noqa: E402
from tinyllmvm.isa import ACTION_NAMES, BASE  # noqa: E402
from tinyllmvm.tasks import make_dataset, make_task
from tinyllmvm.algos import make_algo_task
from tinyllmvm.ramtasks import make_ram_task  # noqa: E402
from tinyllmvm.algos import ALGO_FAMILIES  # noqa: E402
from tinyllmvm.vault import make_vault_task  # noqa: E402
from tinyllmvm.wordmath import make_wordmath_task  # noqa: E402
from tinyllmvm.gsm8k_vm import load_gsm8k_train_vm  # noqa: E402
from tinyllmvm.tinygsm_vm import load_tinygsm_vm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(MAIN_ROOT, "weights_tinygsm_10m", "fc_v3.pt"))
    ap.add_argument("--tokenizer-dir", default=os.path.join(MAIN_ROOT, "weights_tinygsm_10m"))
    ap.add_argument("--out-dir", default=os.path.join(WORK_ROOT, "weights_10m_sft4"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scale", type=float, default=1.0, help="scale data pool sizes (for dry-run)")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)
    s = args.scale
    steps = max(4, int(args.steps * (s if s < 1 else 1)))
    if args.scale < 1:
        steps = 4

    device = torch.device("cpu")
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    assert cfg.max_seq_len == 1024 and cfg.vocab_size == 1055, f"expected 10.5M config, got {cfg}"
    model = Transformer(cfg).to(device)
    model.load_state_dict(ck["model"])
    tok = train_mod.BPETokenizer.load(os.path.join(args.tokenizer_dir, "tokenizer.json"))
    print(f"Loaded init {args.init}: {sum(p.numel() for p in model.parameters()):,} params, "
          f"max_seq={cfg.max_seq_len}", flush=True)

    t_data = time.time()
    ml = cfg.max_seq_len - 16

    tr_core = make_dataset(tok, int(12000 * s), seed=1, split="train")
    dt_rng = random.Random(909)
    tr_core += [make_task(tok, dt_rng, fam="dyn_tool", split="train") for _ in range(int(8000 * s))]
    ex_rng = random.Random(919)
    tr_core += [make_task(tok, ex_rng, fam="expr", split="train") for _ in range(int(5000 * s))]
    print(f"core ready: {len(tr_core):,} ({time.time()-t_data:.1f}s)", flush=True)

    wm_rng = random.Random(929)
    tr_wm = [make_wordmath_task(tok, wm_rng, max_len=min(ml, 480)) for _ in range(int(8000 * s))]
    print(f"wordmath ready: {len(tr_wm):,} ({time.time()-t_data:.1f}s)", flush=True)

    tr_ast = ast_sft_mod.make_ast_sft_dataset(tok, int(12000 * s), seed=202612,
                                              target_style="mixed", spacing="mixed",
                                              digit_profile="standard", max_leaves=8)
    print(f"ast_sft ready: {len(tr_ast):,} ({time.time()-t_data:.1f}s)", flush=True)

    g_pool = load_gsm8k_train_vm(tok, max_seq_len=ml)
    random.Random(939).shuffle(g_pool)
    tr_g = [g_pool[i % len(g_pool)] for i in range(int(3000 * s))] if s > 0 else []
    print(f"gsm8k_train compiled ready: {len(tr_g):,} ({time.time()-t_data:.1f}s)", flush=True)

    tg_paths = [os.path.join(MAIN_ROOT, f"pretrain/data/public/tinygsm_{i}.parquet") for i in (0, 1, 2)]
    tr_tg = load_tinygsm_vm(tok, n_examples=int(12000 * s), parquet_path=tg_paths,
                            max_seq_len=ml, verify_every=10,
                            max_single_step_frac=0.4)
    print(f"tinygsm ready: {len(tr_tg):,} ({time.time()-t_data:.1f}s)", flush=True)

    algo_rng = random.Random(11)
    tr_algos = [make_algo_task(tok, algo_rng, algo_rng.choice(ALGO_FAMILIES), split="train")
                for _ in range(int(4000 * s))]
    ram_rng = random.Random(123)
    tr_ram = [make_ram_task(tok, ram_rng, split="train") for _ in range(int(8000 * s))]
    vault_rng = random.Random(88)
    tr_vault = [make_vault_task(tok, vault_rng) for _ in range(max(1, int(1000 * s)))]

    compact_exec = bool(ck.get("compact_exec", True))
    tr_nc = []
    if compact_exec:
        rng_nc = random.Random(5)
        for grp in (tr_core, tr_wm, tr_ast, tr_tg, tr_algos, tr_ram):
            tr_nc.extend(ex for ex in grp if rng_nc.random() < 0.25)
        tr_core = train_mod.expand_compacted_examples(tr_core)
        tr_wm = train_mod.expand_compacted_examples(tr_wm)
        tr_ast = train_mod.expand_compacted_examples(tr_ast)
        tr_g = train_mod.expand_compacted_examples(tr_g)
        tr_tg = train_mod.expand_compacted_examples(tr_tg)
        tr_algos = train_mod.expand_compacted_examples(tr_algos)
        tr_ram = train_mod.expand_compacted_examples(tr_ram)
        tr_vault = train_mod.expand_compacted_examples(tr_vault)
        tr_nc = train_mod.expand_compacted_examples(tr_nc)

    prose_cache = os.path.join(args.out_dir, "prose_cache_sft4.pt")
    tr_prose = train_mod.sample_base_prose(
        os.path.join(MAIN_ROOT, "weights_tinygsm_10m", "base_v3.pt"), tok, int(8000 * s),
        device="cpu", seed=42, seq_len=96, cache_path=prose_cache) if s > 0 else []
    va_prose = train_mod.sample_base_prose(
        os.path.join(MAIN_ROOT, "weights_tinygsm_10m", "base_v3.pt"), tok, 256,
        device="cpu", seed=999, n_unique=256, seq_len=96, cache_path=prose_cache) if s > 0 else []

    tr = tr_core + tr_wm + tr_ast + tr_g + tr_tg + tr_algos + tr_ram + tr_vault + tr_nc + tr_prose

    # Combined validation pool reflecting targeted mix + core
    va_core = train_mod.expand_compacted_examples(make_dataset(tok, 256, seed=2, split="train"))
    va_wm = train_mod.expand_compacted_examples(
        [make_wordmath_task(tok, random.Random(7000 + i), max_len=min(ml, 480)) for i in range(160)])
    va_ast = train_mod.expand_compacted_examples(
        ast_sft_mod.make_ast_sft_dataset(tok, 160, seed=8888, target_style="mixed",
                                         spacing="mixed", digit_profile="standard"))
    va_all = va_core + va_wm + va_ast

    shutil.copyfile(os.path.join(args.tokenizer_dir, "tokenizer.json"),
                    os.path.join(args.out_dir, "tokenizer.json"))

    print(f"DATA total: {len(tr):,} examples, supervised tokens {sum(sum(x['loss_mask']) for x in tr):,}; "
          f"val {len(va_all)} | assembly {time.time()-t_data:.1f}s", flush=True)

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
            x, y = train_mod.make_batch(dataset, idx, mask_obs=True,
                                        max_seq_len=cfg.max_seq_len, quantize_len=False)
            ls.append(train_mod.masked_cross_entropy(
                model(x).reshape(-1, cfg.vocab_size), y.reshape(-1)).item())
        model.train()
        return sum(ls) / max(1, len(ls))

    warmup = 100 if args.scale >= 1 else 2
    t0 = time.time()
    best = float("inf")
    seen_tokens = 0
    history = {"train": [], "val": [], "meta": {"init": args.init, "steps": steps, "batch": args.batch,
                                                 "lr": args.lr, "ast_pool": int(12000 * s),
                                                 "tinygsm_pool": len(tr_tg), "wm_pool": len(tr_wm)}}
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
        x, y = train_mod.make_batch(tr, idx, mask_obs=True,
                                    max_seq_len=cfg.max_seq_len, quantize_len=False)
        seen_tokens += int(x.numel())
        loss = train_mod.masked_cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == steps - 1:
            tps = seen_tokens / max(1e-9, time.time() - t0)
            el = time.time() - t0
            eta = el / (step + 1) * (steps - step - 1)
            print(f"step {step:5d}  lr {lr:.2e}  loss {loss.item():.4f}  ({tps:,.0f} tok/s, "
                  f"elapsed {el/60:.1f}m, ETA {eta/60:.1f}m)", flush=True)
            history["train"].append({"step": step, "lr": round(lr, 7), "loss": round(float(loss.item()), 4)})
        if (step + 1) % 500 == 0 or step == steps - 1 or args.scale < 1:
            vl = eval_loss(va_all)
            pl = eval_loss(va_prose, n_max=256) if va_prose else float("nan")
            print(f"   val combined policy_loss {vl:.4f}  prose_loss {pl:.4f}", flush=True)
            history["val"].append({"step": step + 1, "policy_loss": round(vl, 5), "prose_loss": round(pl, 4)})
            if vl < best:
                best = vl
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "config": cfg.__dict__, "step": step, "val_loss": vl,
                            "val_prose_loss": pl, "compact_exec": compact_exec,
                            "init": args.init, "loss_mask": "policy_only"},
                           os.path.join(args.out_dir, "fc.pt"))
            # also periodic snapshots at multiples of 1000
            if (step + 1) % 1000 == 0:
                torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "config": cfg.__dict__, "step": step, "val_loss": vl,
                            "compact_exec": compact_exec, "init": args.init},
                           os.path.join(args.out_dir, f"fc_step{step+1}.pt"))

    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg.__dict__, "step": steps - 1, "val_loss": history["val"][-1]["policy_loss"] if history["val"] else None,
                "compact_exec": compact_exec, "init": args.init},
               os.path.join(args.out_dir, "fc_last.pt"))
    with open(os.path.join(args.out_dir, "train_log.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"DONE SFT v4 in {(time.time()-t0)/60:.1f}m, best combined val loss {best:.4f}, out_dir={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
