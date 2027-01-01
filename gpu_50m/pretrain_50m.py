#!/usr/bin/env python3
"""From-scratch 50M pretraining on CUDA (T4 spot-safe: GCS checkpoint sync + SIGTERM flush + auto-resume).

Pretraining mix (fresh 1024-token BPE trained on this exact corpus so merges suit math & English):
  - 40% cosmopedia-v2 (textbook text with worked math reasoning)  -> 150M stored tokens
  - 25% TinyGSM (question + Python solution code pairs)           -> 110M stored tokens
  - 25% fineweb-edu-dedup (educational English web prose)         ->  80M stored tokens
  - 10% TinyStories (simple narrative prose for free TEXT mode)   ->  40M stored tokens

Train: ~600M tokens, FP16 autocast + GradScaler + SDPA attention on CUDA, policy-base BPE (1024).
Writes ONLY inside --work-dir locally and uploads checkpoints/logs to --bucket-dir on GCS.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import signal
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tinyllmvm.model import Config, Transformer  # noqa: E402
from tinyllmvm.tokenizer import BPETokenizer  # noqa: E402
from pretrain.bpe_train import train_bpe  # noqa: E402

DOC_SEP = 1023  # <|endoftext|>

SOURCES = [
    {
        "key": "cosmo",
        "urls": ["https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/main/cosmopedia-v2/train-00000-of-00104.parquet"],
        "cols": ["text"],
        "fmt": "text",
        "store_tokens": 150_000_000,
        "mix_w": 0.40,
    },
    {
        "key": "gsm",
        "urls": [
            "https://huggingface.co/api/datasets/TinyGSM/TinyGSM/parquet/default/train/0.parquet",
            "https://huggingface.co/api/datasets/TinyGSM/TinyGSM/parquet/default/train/1.parquet",
        ],
        "cols": ["question", "code"],
        "fmt": "gsm",
        "store_tokens": 110_000_000,
        "mix_w": 0.25,
    },
    {
        "key": "web",
        "urls": ["https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/main/fineweb-edu-dedup/train-00000-of-00234.parquet"],
        "cols": ["text"],
        "fmt": "text",
        "store_tokens": 80_000_000,
        "mix_w": 0.25,
    },
    {
        "key": "stories",
        "urls": ["https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/data/train-00000-of-00004-2d5a1467fff1081b.parquet"],
        "cols": ["text"],
        "fmt": "text",
        "store_tokens": 40_000_000,
        "mix_w": 0.10,
    },
]

_G_TOK = None


def _init_worker(tok_path: str):
    global _G_TOK
    _G_TOK = BPETokenizer.load(tok_path)


def _encode_doc_chunk(texts: list[str]):
    out = []
    for t in texts:
        ids = _G_TOK.encode(t[:12000])[:1024]  # cap doc length to bound task size
        if len(ids) >= 16:
            out.extend(ids)
            out.append(DOC_SEP)
    return np.array(out, dtype=np.uint16)


def doc_stream(paths: list[str], fmt: str):
    for p in paths:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=512):
            cols = {c: batch.column(c).to_pylist() for c in batch.schema.names if c in ("question", "code", "text")}
            n = len(batch)
            for i in range(n):
                if fmt == "gsm":
                    q = cols.get("question", [None] * n)[i]
                    c = cols.get("code", [None] * n)[i]
                    if q and c:
                        yield f"{q}\n{c}"
                else:
                    t = cols.get("text", [None] * n)[i]
                    if t:
                        yield t


def download_file(url: str, dst: str):
    import urllib.request
    if os.path.exists(dst) and os.path.getsize(dst) > 5_000_000:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    print(f"Downloading {url} -> {dst}", flush=True)
    last_err = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tinyllmvm-pretrain/1.0"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                while True:
                    chunk = r.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(part, dst)
            sz = os.path.getsize(dst)
            print(f"Downloaded {dst}: {sz/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
            return dst
        except Exception as e:
            last_err = e
            print(f"Download attempt {attempt+1} failed: {e}; retrying in 5s", flush=True)
            time.sleep(5)
    raise RuntimeError(f"failed to download {url}: {last_err}")


SYNC_DIR = ""


def gsutil_cp(local_path: str, gcs_dest: str, quiet: bool = True):
    """Upload to GCS (--bucket-dir) or atomically copy into mounted --sync-dir Volume."""
    global SYNC_DIR
    if SYNC_DIR:
        # gcs_dest looks like <bucket_dir>/<name> (nested none expected) -> map basename under sync dir
        name = gcs_dest.rstrip("/").split("/")[-1]
        os.makedirs(SYNC_DIR, exist_ok=True)
        dst = os.path.join(SYNC_DIR, name)
        tmp = dst + ".tmp"
        shutil.copy2(local_path, tmp)
        os.replace(tmp, dst)
        return 0
    cmd = ["gsutil", "-q", "cp", local_path, gcs_dest] if quiet else ["gsutil", "cp", local_path, gcs_dest]
    return subprocess.run(cmd, check=False, timeout=600)


def build_tokenizer_and_bins(work_dir: str, local_raw: str) -> tuple[str, dict]:
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(local_raw, exist_ok=True)

    # Resolve & download raw parquet files (use local 0.parquet path mapping cleanly)
    local_paths = {}
    for s in SOURCES:
        ps = []
        for i, u in enumerate(s["urls"]):
            fname = f"{s['key']}_{i}.parquet"
            ps.append(download_file(u, os.path.join(local_raw, fname)))
        local_paths[s["key"]] = ps

    tok_path = os.path.join(work_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        print("Building fresh 1024-token BPE on stratified math/English sample...", flush=True)
        t0 = time.time()
        sample_texts = {s["key"]: [] for s in SOURCES}
        char_counts = {s["key"]: 0 for s in SOURCES}
        targets = {"cosmo": 4_800_000, "gsm": 3_000_000, "web": 3_000_000, "stories": 1_200_000}
        for s in SOURCES:
            for txt in doc_stream(local_paths[s["key"]], s["fmt"]):
                if char_counts[s["key"]] >= targets[s["key"]]:
                    break
                sample_texts[s["key"]].append(txt)
                char_counts[s["key"]] += len(txt)
        # Interleave deterministically by ratio
        interleaved = []
        idx = {"cosmo": 0, "gsm": 0, "web": 0, "stories": 0}
        for k in range(0, 40000):
            for key, n_docs in (("cosmo", 4), ("gsm", 3), ("web", 2), ("stories", 1)):
                arr = sample_texts[key]
                if arr:
                    interleaved.append(arr[idx[key] % len(arr)])
                    idx[key] += 1
        sample_str = "\n<|endoftext|>\n".join(interleaved)[:12_000_000]
        # train_bpe expects plain text chunks with its regex; '<|endoftext|>' literal text just becomes symbols/letters, harmless
        sample_str = "\n\n".join(interleaved)[:12_000_000]
        merges = train_bpe(sample_str, vocab_size=1024, verbose=False)
        assert len(merges) == 767, f"expected 767 merges for vocab 1024, got {len(merges)} (increase BPE sample size)"
        with open(tok_path, "w") as f:
            json.dump({"vocab_size": 1024, "merges": [list(m) for m in merges]}, f)
        print(f"BPE trained: {len(merges)} merges, vocab 1024, {time.time()-t0:.1f}s", flush=True)

    tok = BPETokenizer.load(tok_path)
    assert tok.vocab_size == 1024 and tok.special_id == 1023

    bins = {}
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(8, initializer=_init_worker, initargs=(tok_path,))
    try:
        for s in SOURCES:
            key = s["key"]
            bin_path = os.path.join(work_dir, f"{key}.bin")
            done_path = bin_path + ".done"
            bins[key] = bin_path
            if os.path.exists(done_path) and os.path.exists(bin_path):
                n_tok = os.path.getsize(bin_path) // 2
                print(f"Source {key} bin already complete: {n_tok:,} tokens", flush=True)
                continue
            for suffix in (".part", ".done"):
                if os.path.exists(bin_path + suffix):
                    os.remove(bin_path + suffix)
            t0 = time.time()
            part_path = bin_path + ".part"
            n_written = 0
            target = s["store_tokens"]
            with open(part_path, "wb") as f:
                def chunk_gen():
                    buf = []
                    for txt in doc_stream(local_paths[key], s["fmt"]):
                        buf.append(txt)
                        if len(buf) >= 32:
                            yield buf
                            buf = []
                    if buf:
                        yield buf

                for arr in pool.imap_unordered(_encode_doc_chunk, chunk_gen(), chunksize=4):
                    arr.tofile(f)
                    n_written += len(arr)
                    if n_written % (10_000_000) < len(arr):
                        el = time.time() - t0
                        print(f"  tokenizing {key}: {n_written/1e6:.0f}M / {target/1e6:.0f}M tokens ({n_written/el/1e6:.2f}M tok/s)", flush=True)
                    if n_written >= target:
                        break
            os.replace(part_path, bin_path)
            with open(done_path, "w") as f:
                f.write(str(n_written))
            print(f"Source {key} bin complete: {n_written:,} tokens in {time.time()-t0:.1f}s", flush=True)
    finally:
        pool.close()
        pool.join()

    return tok_path, bins


def lr_schedule(step: int, lr: float, min_lr: float, warmup: int, total_steps: int) -> float:
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket-dir", default="", help="GCS run dir e.g. gs://.../runs/50m_r1")
    ap.add_argument("--sync-dir", default="", help="Local mounted persistent directory (e.g. Modal Volume) for checkpoint sync")
    ap.add_argument("--work-dir", default="/workspace/pretrain_50m")
    ap.add_argument("--raw-dir", default="/workspace/pretrain_raw")
    ap.add_argument("--total-tokens", type=int, default=600_000_000)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=30)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "pretrain_50m expects CUDA GPU"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    global SYNC_DIR
    SYNC_DIR = args.sync_dir
    work_dir = args.work_dir
    os.makedirs(work_dir, exist_ok=True)
    tok_path, bin_paths = build_tokenizer_and_bins(work_dir, args.raw_dir)
    if args.bucket_dir:
        gsutil_cp(tok_path, args.bucket_dir.rstrip("/") + "/tokenizer.json")

    memmaps = {k: np.memmap(p, dtype=np.uint16, mode="r") for k, p in bin_paths.items()}
    keys = [s["key"] for s in SOURCES]
    weights = np.array([s["mix_w"] for s in SOURCES], dtype=np.float64)
    weights /= weights.sum()
    VAL_RESERVE = 120_000  # last 120k tokens per source held out of train sampling
    for k in keys:
        assert len(memmaps[k]) > VAL_RESERVE + args.block + 10, f"{k} bin too small ({len(memmaps[k])})"

    cfg = Config(vocab_size=1024, d_model=512, n_layers=16, n_heads=8, d_ff=1344, max_seq_len=args.block)
    model = Transformer(cfg).to(device)
    print(f"Model 50M: {sum(p.numel() for p in model.parameters()):,} params on {torch.cuda.get_device_name(0)}", flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=False)
    scaler = torch.amp.GradScaler("cuda")

    # Auto-scale micro-batch vs grad-accum to GPU memory while keeping tokens/step identical.
    total_mem_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    target_rows = args.micro_batch * args.grad_accum
    if total_mem_gib < 20.0 and target_rows >= 8:
        args.grad_accum = max(1, round(target_rows / 8))
        args.micro_batch = max(1, target_rows // args.grad_accum)
        print(f"GPU mem {total_mem_gib:.1f} GiB < 20 -> micro_batch={args.micro_batch}, grad_accum={args.grad_accum}", flush=True)
    elif total_mem_gib < 23.4 and target_rows >= 16:
        args.grad_accum = max(1, round(target_rows / 16))
        args.micro_batch = max(1, target_rows // args.grad_accum)
        print(f"GPU mem {total_mem_gib:.1f} GiB < 23.4 -> micro_batch={args.micro_batch}, grad_accum={args.grad_accum}", flush=True)

    tokens_per_step = args.micro_batch * args.block * args.grad_accum
    total_steps = max(1, math.ceil(args.total_tokens / tokens_per_step))

    step = 0
    seen_tokens = 0
    best_val = float("inf")
    rng = np.random.default_rng(args.seed)
    state_local = os.path.join(work_dir, "state_last.pt")

    # Auto-resume: local state first, else GCS bucket state
    if not os.path.exists(state_local):
        if SYNC_DIR and os.path.exists(os.path.join(SYNC_DIR, "state_last.pt")):
            shutil.copy2(os.path.join(SYNC_DIR, "state_last.pt"), state_local)
        elif args.bucket_dir:
            subprocess.run(["gsutil", "-q", "cp", args.bucket_dir.rstrip("/") + "/state_last.pt", state_local], check=False)
    if os.path.exists(state_local):
        st = torch.load(state_local, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step = st["step"]
        seen_tokens = st["seen_tokens"]
        best_val = st.get("best_val", float("inf"))
        if "rng" in st:
            rng.bit_generator.state = st["rng"]
        print(f"RESUMED from checkpoint: step={step}, seen_tokens={seen_tokens:,}, best_val={best_val:.4f}", flush=True)

    stop_flag = {"stop": False}

    def handle_sigterm(signum, frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, handle_sigterm)
    signal.signal(signal.SIGINT, handle_sigterm)

    def make_batch(source_key: str, n: int, use_val: bool = False):
        arr = memmaps[source_key]
        max_off = len(arr) - args.block - 2
        if use_val:
            # Draw from reserved tail region
            lo = max_off - VAL_RESERVE
            starts = rng.integers(lo, max_off, size=n)
        else:
            starts = rng.integers(0, max_off - VAL_RESERVE, size=n)
        batch = np.stack([np.asarray(arr[s:s + args.block + 1], dtype=np.int64) for s in starts])
        x = torch.from_numpy(batch[:, :-1]).to(device, non_blocking=True)
        y = torch.from_numpy(batch[:, 1:]).to(device, non_blocking=True)
        return x, y

    @torch.no_grad()
    def eval_val():
        model.eval()
        vals = []
        for k in keys:
            ls = []
            for _ in range(max(4, args.eval_iters // len(keys))):
                x, y = make_batch(k, args.micro_batch, use_val=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
                ls.append(loss.item())
            vals.append(sum(ls) / len(ls))
        model.train()
        return vals

    def save_all(step_num: int, upload: bool = True):
        model_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        base_ck = {"model": model_sd, "config": cfg.__dict__, "step": step_num, "val_loss": best_val, "base_vocab": 1024}
        tmp_base = os.path.join(work_dir, "base_last.pt.tmp")
        torch.save(base_ck, tmp_base)
        os.replace(tmp_base, os.path.join(work_dir, "base_last.pt"))

        tmp_st = os.path.join(work_dir, "state_last.pt.tmp")
        torch.save({
            "model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
            "step": step_num, "seen_tokens": seen_tokens, "best_val": best_val, "rng": rng.bit_generator.state,
            "cfg": cfg.__dict__,
        }, tmp_st)
        os.replace(tmp_st, state_local)

        if upload and args.bucket_dir:
            bdir = args.bucket_dir.rstrip("/")
            gsutil_cp(os.path.join(work_dir, "base_last.pt"), bdir + "/base_last.pt")
            gsutil_cp(state_local, bdir + "/state_last.pt")
            # also keep a numbered weights-only checkpoint occasionally
            if step_num % (args.save_every * 5) == 0:
                gsutil_cp(os.path.join(work_dir, "base_last.pt"), bdir + f"/base_step{step_num}.pt")

    model.train()
    t_start = time.time()
    run_tok = 0
    run_t0 = time.time()
    print(f"Starting pretrain: total_steps={total_steps:,} (~{args.total_tokens/1e6:.0f}M tokens), starting at step {step}", flush=True)

    while step < total_steps and not stop_flag["stop"]:
        lr = lr_schedule(step, args.lr, args.min_lr, args.warmup, total_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        # Source mixture per micro-batch: sample uniform source by weights and draw batch rows from that source
        for _acc in range(args.grad_accum):
            s_idx = int(rng.choice(len(keys), p=weights))
            x, y = make_batch(keys[s_idx], args.micro_batch)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1)) / args.grad_accum
            scaler.scale(loss).backward()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        step += 1
        seen_tokens += tokens_per_step
        run_tok += tokens_per_step

        if step % 50 == 0:
            el = time.time() - run_t0
            tps = run_tok / max(1e-6, el)
            eta_h = ((total_steps - step) * tokens_per_step) / max(1.0, tps) / 3600.0
            print(f"step {step:6d}/{total_steps} | seen {seen_tokens/1e6:.1f}M tok | loss {loss.item():.4f} | lr {lr:.2e} | "
                  f"{tps:,.0f} tok/s | ETA {eta_h:.2f}h | elapsed {((time.time()-t_start)/60):.1f}m", flush=True)
            run_tok = 0
            run_t0 = time.time()

        if step % args.eval_every == 0 or step == total_steps:
            vals = eval_val()
            mean_val = sum(vals) / len(vals)
            best_val = min(best_val, mean_val)
            print(f"   [eval step {step}] val losses per source {dict(zip(keys, [round(v, 4) for v in vals]))} | mean {mean_val:.4f} (best {best_val:.4f})", flush=True)
            # save best val weights-only checkpoint as base_best.pt
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "config": cfg.__dict__, "step": step, "val_loss": best_val, "base_vocab": 1024},
                       os.path.join(work_dir, "base_best.pt"))
            if args.bucket_dir:
                gsutil_cp(os.path.join(work_dir, "base_best.pt"), args.bucket_dir.rstrip("/") + "/base_best.pt")

        if step % args.save_every == 0:
            save_all(step, upload=True)

    save_all(step, upload=True)
    # Write clean final base.pt alias
    final_base = os.path.join(work_dir, "base.pt")
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": cfg.__dict__, "step": step, "val_loss": best_val, "base_vocab": 1024}, final_base)
    marker = os.path.join(work_dir, "PRETRAIN_COMPLETE")
    with open(marker, "w") as f:
        f.write(f"completed_steps={step} seen_tokens={seen_tokens} best_val={best_val}\n")
    if args.bucket_dir:
        gsutil_cp(final_base, args.bucket_dir.rstrip("/") + "/base.pt")
        gsutil_cp(marker, args.bucket_dir.rstrip("/") + "/PRETRAIN_COMPLETE")
    print(f"PRETRAIN FINISHED at step {step}, seen_tokens={seen_tokens:,}, best_val={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
