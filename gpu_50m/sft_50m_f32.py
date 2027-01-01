#!/usr/bin/env python3
"""Float-native SFT for 50M Option B / GSM8K model (vocab 1062 with <f.*> opcodes).

- Initializes from SFT2 checkpoint (1055 vocab), expanding embed_tokens & lm_head rows to 1062
  with float-op rows seeded from analogous i32 op rows.
- Builds multi-million clean float-verified TinyGSM traces in parallel (spawn Pool) with
  GSM8K-test + SVAMP 8-gram decontamination, plus blind-spot relation traces, Option B paraphrase
  replay, AST/core/BFCL replay, and pretrain prose slices.
- Packed compact trace representation (array('H') + bytes masks) -> multi-million traces fit in few GB RAM.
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
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gpu_50m"))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from tinyllmvm.tokenizer import BPETokenizer  # noqa: E402
from tinyllmvm.model import Config, Transformer  # noqa: E402
from tinyllmvm.isa import ACTION_ID, VOCAB_SIZE_F32  # noqa: E402
from tinyllmvm.clean_compiler_f32 import compile_f32_program  # noqa: E402
from tinyllmvm.ast_sft import make_ast_sft_dataset  # noqa: E402
from tinyllmvm.tasks import make_dataset, make_task, make_algo_task  # noqa: E402
from tinyllmvm.ramtasks import make_ram_task  # noqa: E402
from tinyllmvm.algos import ALGO_FAMILIES  # noqa: E402

from sft_50m import build_contamination_sets, is_contaminated, download_hf  # noqa: E402
from f32_data import pack_ids_mask, expand_packed_trace, make_batch_packed, PackedLengthSampler  # noqa: E402
from sft_utils import masked_cross_entropy  # noqa: E402
import gsm_blindspots as BS  # noqa: E402
import optionb_paraphrases as PARA  # noqa: E402

_TOK = None


def _pool_init(tok_path: str):
    global _TOK
    _TOK = BPETokenizer.load(tok_path)


def _pool_compile(row):
    q, c = row
    cp = compile_f32_program(_TOK, q, c, max_seq_len=960, min_ops=2)
    if cp is None:
        return None
    return q, pack_ids_mask(cp.ids, cp.loss_mask)


FLOAT_TO_I32_ANALOG = {
    "<f.const>": "<i32.const>",
    "<f.add>": "<i32.add>",
    "<f.sub>": "<i32.sub>",
    "<f.mul>": "<i32.mul>",
    "<f.div>": "<i32.div>",
    "<f.to_i>": "<i32.abs>",
    "<f.eq>": "<i32.lt>",
}


def build_f32_model_from_sft(init_ckpt: str, device: torch.device) -> tuple[Transformer, Config]:
    ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    old_v = cfg.vocab_size
    cfg.vocab_size = VOCAB_SIZE_F32
    model = Transformer(cfg)
    new_sd = model.state_dict()
    for k, v in ck["model"].items():
        if k in ("model.embed_tokens.weight", "lm_head.weight"):
            new_sd[k][:old_v, :] = v[:old_v, :].to(dtype=new_sd[k].dtype)
            for fname, srcname in FLOAT_TO_I32_ANALOG.items():
                fid = ACTION_ID[fname]
                sid = ACTION_ID[srcname]
                if fid >= old_v and fid < new_sd[k].shape[0]:
                    new_sd[k][fid].copy_(v[sid].to(dtype=new_sd[k].dtype))
                    new_sd[k][fid].add_(torch.randn_like(new_sd[k][fid]) * 0.001)
        elif k in new_sd and new_sd[k].shape == v.shape:
            new_sd[k].copy_(v)
    model.load_state_dict(new_sd)
    model.to(device)
    return model, cfg


def build_prose_packed(pretrain_dir: str, n: int, seq_len: int = 96, seed: int = 42):
    rng = random.Random(seed)
    eos = 1023
    out = []
    paths = [os.path.join(pretrain_dir, f"{s}.bin") for s in ("stories", "web", "cosmo")
             if os.path.exists(os.path.join(pretrain_dir, f"{s}.bin"))]
    if not paths:
        return out
    arrs = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
    for i in range(n):
        arr = arrs[i % len(arrs)]
        st = rng.randrange(0, len(arr) - seq_len - 4)
        seg = [int(x) for x in arr[st:st + seq_len]]
        ids = [eos] + seg + [eos]
        m = [0] * 21 + [1] * (len(ids) - 22) + [0]
        m = [mm if t < 1024 else 0 for t, mm in zip(ids, m)]
        out.append(pack_ids_mask(ids, m))
    return out


def dicts_to_packed(raw_dicts):
    return [pack_ids_mask(d["ids"], d["loss_mask"]) for d in raw_dicts]


def expand_list(packed_list):
    out = []
    for ex in packed_list:
        out.extend(expand_packed_trace(ex))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-dir", default="/vol/pretrain_work")
    ap.add_argument("--init-ckpt", default="/vol/sft3_work/fc.pt")
    ap.add_argument("--out-dir", default="/vol/f32_sft_work")
    ap.add_argument("--raw-dir", default="/vol/f32_raw")
    ap.add_argument("--steps", type=int, default=45000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cpu-workers", type=int, default=12)
    ap.add_argument("--n-tg", type=int, default=3000000)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and args.scale >= 1) else "cpu")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.raw_dir, exist_ok=True)
    tok_path = os.path.join(args.pretrain_dir, "tokenizer.json")
    tok = BPETokenizer.load(tok_path)
    shutil.copyfile(tok_path, os.path.join(args.out_dir, "tokenizer.json"))

    model, cfg = build_f32_model_from_sft(args.init_ckpt, device)
    model.train()
    print(f"F32 SFT model on {device}: {sum(p.numel() for p in model.parameters()):,} params, vocab {cfg.vocab_size}, init {args.init_ckpt}", flush=True)

    s = args.scale
    ml = cfg.max_seq_len - 16
    t_data = time.time()

    n_shards = 6 if s >= 1 else 1
    shard_paths = [os.path.join(args.raw_dir, f"sft_gsm_{i}.parquet") for i in range(n_shards)]
    to_dl = [(i, p) for i, p in enumerate(shard_paths) if not (os.path.exists(p) and os.path.getsize(p) > 50_000_000)]
    if to_dl:
        def _dl(item):
            i, p = item
            download_hf(f"https://huggingface.co/api/datasets/TinyGSM/TinyGSM/parquet/default/train/{i}.parquet", p)
            return p
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_dl, to_dl))
    print(f"TinyGSM shards ready ({time.time()-t_data:.1f}s)", flush=True)

    exact, ngrams = build_contamination_sets(args.raw_dir)

    # Parallel float compile of unique, decontaminated TinyGSM rows
    n_tg_want = max(100, int(args.n_tg * s))
    n_tg_with_va = int(n_tg_want * 1.005) + 200
    seen_q = set()
    va_target = 2000 if s >= 1 else 20
    tr_tg_packed = []
    va_tg_packed = []
    shard_idx = 0
    scanned = 0
    mp_ctx = mp.get_context("spawn")
    workers = max(2, args.cpu_workers if s >= 1 else 2)
    with mp_ctx.Pool(workers, initializer=_pool_init, initargs=(tok_path,)) as pool:
        while len(tr_tg_packed) + len(va_tg_packed) < n_tg_with_va and shard_idx < n_shards:
            pf = pq.ParquetFile(shard_paths[shard_idx])
            shard_done = False
            for batch in pf.iter_batches(batch_size=8000, columns=["question", "code"]):
                rows_cand = []
                for q, c in zip(batch.column("question").to_pylist(), batch.column("code").to_pylist()):
                    scanned += 1
                    if not q or not c:
                        continue
                    key = " ".join(q.lower().split())[:150]
                    if key in seen_q:
                        continue
                    seen_q.add(key)
                    rows_cand.append((q, c))
                for res in pool.imap_unordered(_pool_compile, rows_cand, chunksize=64):
                    if res is None:
                        continue
                    q, packed = res
                    if is_contaminated(q, exact, ngrams):
                        continue
                    if len(va_tg_packed) < va_target:
                        va_tg_packed.append(packed)
                    else:
                        tr_tg_packed.append(packed)
                    if len(tr_tg_packed) >= n_tg_want and len(va_tg_packed) >= va_target:
                        shard_done = True
                        break
                if shard_done:
                    break
            shard_idx += 1
            print(f"  TinyGSM shard {shard_idx} scanned {scanned:,} rows -> kept train {len(tr_tg_packed):,}, val {len(va_tg_packed):,} ({time.time()-t_data:.0f}s)", flush=True)

    print(f"TinyGSM f32 pool built: {len(tr_tg_packed):,} train + {len(va_tg_packed):,} val ({time.time()-t_data:.0f}s)", flush=True)

    # Targeted blind-spot relations + Option B paraphrase replay + core/AST/BFCL replay
    rng_gen = random.Random(2029)
    n_bs = max(50, int(250000 * s))
    tr_bs_packed = []
    while len(tr_bs_packed) < n_bs:
        d = BS.make_blindspot_sft_example(tok, rng_gen)
        if d is not None:
            tr_bs_packed.append(pack_ids_mask(d["ids"], d["loss_mask"]))
    n_para = max(50, int(200000 * s))
    tr_para_packed = []
    while len(tr_para_packed) < n_para:
        d = PARA.make_para_sft_example(tok, rng_gen)
        if d is not None:
            tr_para_packed.append(pack_ids_mask(d["ids"], d["loss_mask"]))
    print(f"Blindspot ({len(tr_bs_packed):,}) + paraphrase ({len(tr_para_packed):,}) pools ready ({time.time()-t_data:.0f}s)", flush=True)

    groups = [
        tr_tg_packed,
        tr_bs_packed,
        tr_para_packed,
        dicts_to_packed(make_ast_sft_dataset(tok, max(50, int(40000 * s)), seed=777, target_style="rpn", spacing="mixed", digit_profile="standard")),
        dicts_to_packed(make_dataset(tok, max(50, int(25000 * s)), seed=1, split="train")),
        dicts_to_packed([make_task(tok, random.Random(9100 + i), fam="dyn_tool", split="train") for i in range(max(20, int(12000 * s)))]),
        dicts_to_packed([make_task(tok, random.Random(9200 + i), fam="expr", split="train") for i in range(max(20, int(8000 * s)))]),
        dicts_to_packed([make_ram_task(tok, random.Random(9300 + i), split="train") for i in range(max(20, int(6000 * s)))]),
        dicts_to_packed([make_algo_task(tok, random.Random(9400 + i), random.Random(9400 + i).choice(ALGO_FAMILIES), split="train") for i in range(max(20, int(6000 * s)))]),
        build_prose_packed(args.pretrain_dir, max(50, int(15000 * s))),
    ]
    exp_groups = [expand_list(g) for g in groups]
    # Non-compacted 8% replay from clean non-prose groups for robustness
    rng_nc = random.Random(5)
    tr_nc = []
    for g in exp_groups[:-1]:
        tr_nc.extend(g)
    nc_sample = [ex for ex in tr_nc if rng_nc.random() < 0.08]
    # tr_nc above flattened already-expanded traces (all pure segments -> expansion idempotent mostly, avoid double-expanding)
    tr = [ex for g in exp_groups for ex in g] + nc_sample
    print(f"F32 SFT packed segments total {len(tr):,} (TinyGSM segments {len(exp_groups[0]):,}) | assembly {time.time()-t_data:.0f}s", flush=True)

    va_core_packed = expand_list(dicts_to_packed(make_dataset(tok, 256, seed=2, split="train")))
    va_all = va_core_packed + va_tg_packed[:400]

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    def lr_at(st):
        if st < args.warmup:
            return args.lr * (st + 1) / args.warmup
        prog = (st - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, prog)))

    @torch.no_grad()
    def eval_loss(n_max=512):
        model.eval()
        ls = []
        n = min(len(va_all), n_max)
        order = sorted(range(n), key=lambda i: len(va_all[i][0]))
        for i0 in range(0, n, args.batch):
            idx = order[i0:i0 + args.batch]
            x, y = make_batch_packed(va_all, idx, max_seq_len=cfg.max_seq_len)
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext():
                logits = model(x)
                ls.append(masked_cross_entropy(logits, y).item())
        model.train()
        return sum(ls) / max(1, len(ls))

    sampler = PackedLengthSampler(tr, args.batch, seed=args.seed, max_seq_len=cfg.max_seq_len)
    history = {"train": [], "val": [], "meta": {"init": args.init_ckpt, "steps": args.steps, "lr": args.lr, "n_pool": len(tr)}}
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
            x, y = make_batch_packed(tr, idx, max_seq_len=cfg.max_seq_len)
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

        if step % 200 == 0 or step == args.steps - 1:
            el = time.time() - t0
            tps = seen_tok / max(1e-6, el)
            eta = (args.steps - step) * (el / (step + 1)) / 60
            print(f"step {step:6d}/{args.steps} lr {lr:.2e} loss {accum_loss:.4f} ({tps:,.0f} tok/s, elapsed {el/60:.1f}m, ETA {eta:.1f}m)", flush=True)
            history["train"].append({"step": step, "loss": round(accum_loss, 4), "lr": lr})

        if (step + 1) % 10000 == 0 or step == args.steps - 1:
            vl = eval_loss()
            print(f"   [val step {step+1}] policy_loss {vl:.4f}", flush=True)
            history["val"].append({"step": step + 1, "policy_loss": round(vl, 5)})
            ck_out = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      "config": cfg.__dict__, "step": step, "val_loss": vl, "compact_exec": True, "vocab_size": cfg.vocab_size}
            torch.save(ck_out, os.path.join(args.out_dir, f"fc_step{step+1}.pt"))
            if vl < best:
                best = vl
                torch.save(ck_out, os.path.join(args.out_dir, "fc_best.pt"))
                torch.save(ck_out, os.path.join(args.out_dir, "fc.pt"))

    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg.__dict__, "step": args.steps - 1, "val_loss": history["val"][-1]["policy_loss"], "compact_exec": True, "vocab_size": cfg.vocab_size},
               os.path.join(args.out_dir, "fc_last.pt"))
    with open(os.path.join(args.out_dir, "train_log.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"F32 SFT DONE in {(time.time()-t0)/60:.1f}m -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
