#!/usr/bin/env python3
"""Stage A SFT: multi-block stepwise float traces with <print> feedback per block + 4+ op curriculum.

- Multi-block traces expanded to exact post-compaction training segments (verified token-identical
  to live TinyEngine compact_exec=True KV contexts in tests/test_stepwise_compiler.py).
- Integer-answer traces prioritized for GSM8K alignment; curriculum weights shift from broad mix
  to multi-step (n_ops >= 4) segments in later training phases.
- Packed compact representation (array('H') ids + bytes masks) for low RAM on multi-million pools.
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
from tinyllmvm.stepwise_compiler import compile_stepwise_f32  # noqa: E402
from tinyllmvm.ast_sft import make_ast_sft_dataset  # noqa: E402
from tinyllmvm.tasks import make_dataset, make_task, make_algo_task  # noqa: E402
from tinyllmvm.ramtasks import make_ram_task  # noqa: E402
from tinyllmvm.algos import ALGO_FAMILIES  # noqa: E402

from sft_50m import build_contamination_sets, is_contaminated, download_hf  # noqa: E402
from sft_50m_f32 import build_prose_packed, dicts_to_packed  # noqa: E402
from sft_utils import masked_cross_entropy  # noqa: E402
from f32_data import pack_ids_mask, expand_packed_trace, make_batch_packed, PackedLengthSampler  # noqa: E402
import gsm_blindspots as BS  # noqa: E402
import optionb_paraphrases as PARA  # noqa: E402

_TOK = None


def _pool_init(tok_path: str):
    global _TOK
    _TOK = BPETokenizer.load(tok_path)


def _pool_compile_step(row):
    q, c = row
    p = compile_stepwise_f32(_TOK, q, c, max_seq_len=1024, min_ops=2, max_blocks=8)
    if p is None or not isinstance(p.ans, int):
        return None
    segs = expand_packed_trace(pack_ids_mask(p.ids, p.loss_mask))
    return q, p.n_ops, segs


def expand_list(packed_list):
    out = []
    for ex in packed_list:
        out.extend(expand_packed_trace(ex))
    return out


class CurriculumSampler:
    """Mixes length-bucketed samplers from medium / hard / replay segment pools with phase-dependent weights."""
    def __init__(self, medium, hard, replay, batch_size, seed=1234):
        self.rng = random.Random(seed)
        self.samplers = [
            PackedLengthSampler(medium, batch_size, seed=seed + 1, max_seq_len=1024) if medium else None,
            PackedLengthSampler(hard, batch_size, seed=seed + 2, max_seq_len=1024) if hard else None,
            PackedLengthSampler(replay, batch_size, seed=seed + 3, max_seq_len=1024) if replay else None,
        ]
        self.batch_size = batch_size

    def weights_at(self, prog: float) -> list[float]:
        # Phase 1 (0..0.45): broad mix; Phase 2 (0.45..0.8): balanced; Phase 3 (0.8..1): multi-step heavy
        if prog < 0.45:
            w = [0.68, 0.22, 0.10]
        elif prog < 0.8:
            w = [0.50, 0.40, 0.10]
        else:
            w = [0.35, 0.55, 0.10]
        # Fallback if any pool is empty
        w = [wi if si is not None else 0.0 for wi, si in zip(w, self.samplers)]
        tot = sum(w)
        return [x / tot for x in w]

    def next_batch(self, step: int, total_steps: int) -> list[int]:
        # Return (pool_idx, batch_indices) since each pool has its own index space!
        raise NotImplementedError

    def next_pool_batch(self, step: int, total_steps: int):
        w = self.weights_at(step / max(1, total_steps))
        r = self.rng.random()
        acc = 0.0
        pick = 0
        for i, wi in enumerate(w):
            acc += wi
            if r <= acc:
                pick = i
                break
        return pick, self.samplers[pick].next_batch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-dir", default="/vol/pretrain_work")
    ap.add_argument("--init-ckpt", default="/vol/f32_sft_work/fc.pt")
    ap.add_argument("--out-dir", default="/vol/step_sft_work")
    ap.add_argument("--raw-dir", default="/vol/f32_raw")
    ap.add_argument("--steps", type=int, default=120000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cpu-workers", type=int, default=12)
    ap.add_argument("--n-stepwise", type=int, default=4000000, help="target unique integer stepwise traces")
    ap.add_argument("--save-every", type=int, default=20000)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=4242)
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

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    model = Transformer(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.train()
    print(f"Stepwise SFT model on {device}: {sum(p.numel() for p in model.parameters()):,} params, vocab {cfg.vocab_size}, init {args.init_ckpt}", flush=True)

    s = args.scale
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
    exact, ngrams = build_contamination_sets(args.raw_dir)

    # Parallel compile of stepwise integer-answer traces (collect per-trace segment lists for n_ops grouping)
    n_want = max(150, int(args.n_stepwise * s))
    seen_q = set()
    traces_hard = []   # segments from traces with n_ops >= 4
    traces_med = []    # segments from traces with n_ops in [2, 3]
    va_tg_segs = []
    va_target = 2000 if s >= 1 else 30
    scanned = 0
    shard_idx = 0
    mp_ctx = mp.get_context("spawn")
    workers = max(2, args.cpu_workers if s >= 1 else 2)
    with mp_ctx.Pool(workers, initializer=_pool_init, initargs=(tok_path,)) as pool:
        while len(traces_hard) + len(traces_med) < n_want and shard_idx < n_shards:
            pf = pq.ParquetFile(shard_paths[shard_idx])
            stop = False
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
                for res in pool.imap_unordered(_pool_compile_step, rows_cand, chunksize=64):
                    if res is None:
                        continue
                    q, n_ops, segs = res
                    if is_contaminated(q, exact, ngrams):
                        continue
                    if len(va_tg_segs) < va_target:
                        va_tg_segs.extend(segs[:1])
                    elif n_ops >= 4:
                        traces_hard.extend(segs)
                    else:
                        traces_med.extend(segs)
                    if len(traces_hard) + len(traces_med) >= n_want:
                        stop = True
                        break
                if stop:
                    break
            shard_idx += 1
            print(f"  Stepwise shard {shard_idx} scanned {scanned:,} -> med segs {len(traces_med):,}, hard segs {len(traces_hard):,} ({time.time()-t_data:.0f}s)", flush=True)

    print(f"Stepwise medium segs {len(traces_med):,}, hard (4+ op) segs {len(traces_hard):,} built ({time.time()-t_data:.0f}s)", flush=True)

    rng_gen = random.Random(2029)
    tr_bs = []
    n_bs = max(50, int(200000 * s))
    while len(tr_bs) < n_bs:
        d = BS.make_blindspot_sft_example(tok, rng_gen)
        if d is not None:
            tr_bs.append(pack_ids_mask(d["ids"], d["loss_mask"]))
    tr_para = []
    n_para = max(50, int(150000 * s))
    while len(tr_para) < n_para:
        d = PARA.make_para_sft_example(tok, rng_gen)
        if d is not None:
            tr_para.append(pack_ids_mask(d["ids"], d["loss_mask"]))

    replay_groups = [
        expand_list(tr_bs),
        expand_list(tr_para),
        expand_list(dicts_to_packed(make_ast_sft_dataset(tok, max(50, int(40000 * s)), seed=777, target_style="rpn", spacing="mixed", digit_profile="standard"))),
        expand_list(dicts_to_packed(make_dataset(tok, max(50, int(30000 * s)), seed=1, split="train"))),
        expand_list(dicts_to_packed([make_task(tok, random.Random(9100 + i), fam="dyn_tool", split="train") for i in range(max(20, int(10000 * s)))])),
        expand_list(dicts_to_packed([make_task(tok, random.Random(9200 + i), fam="expr", split="train") for i in range(max(20, int(8000 * s)))])),
        build_prose_packed(args.pretrain_dir, max(50, int(12000 * s))),
    ]
    tr_replay = [ex for g in replay_groups for ex in g]
    print(f"Replay segments {len(tr_replay):,} | assembly {time.time()-t_data:.0f}s", flush=True)

    # Pools are fixed per curriculum pool (samplers hold independent index spaces)
    va_all = va_tg_segs[:400] + expand_list(dicts_to_packed(make_dataset(tok, 256, seed=2, split="train")))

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

    sampler = CurriculumSampler(traces_med, traces_hard, tr_replay, args.batch, seed=args.seed)
    all_pools = [traces_med, traces_hard, tr_replay]

    history = {"train": [], "val": [], "meta": {"init": args.init_ckpt, "steps": args.steps, "lr": args.lr,
                                               "med_segs": len(traces_med), "hard_segs": len(traces_hard)}}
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
            p_idx, idx = sampler.next_pool_batch(step, args.steps)
            pool_data = all_pools[p_idx]
            x, y = make_batch_packed(pool_data, idx, max_seq_len=cfg.max_seq_len)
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

        if (step + 1) % args.save_every == 0 or step == args.steps - 1:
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
    print(f"STEPWISE SFT DONE in {(time.time()-t0)/60:.1f}m -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
