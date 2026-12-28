"""Recreate weights/base.pt from scratch: the TinyStories pretraining behind tiny-serve's base model.

    python pretrain/train_base.py                      # download TinyStories, tokenize, train 3000 steps -> weights/base.pt
    python pretrain/train_base.py --steps 50 --out /tmp/base_test.pt   # smoke test
    python pretrain/train_base.py --raw pretrain/data/tinystories.txt  # use a local text file

The recipe is the one that produced the shipped weights/base.pt (originally run in a local
tiny-llm folder that was not part of this repo; this script makes it reproducible):

  1. Data     TinyStoriesV2-GPT4-valid.txt from HuggingFace (22.5 MB). Keep the first 12 MB after
              the first <|endoftext|>, cut at a story boundary -> 11,999,567 chars, 14,788 stories.
  2. Tokenizer byte-level BPE, vocab 1024 (256 bytes + 767 merges + <|endoftext|> = 1023), trained
              by pretrain/bpe_train.py on the corpus (or reuse weights/tokenizer.json, identical).
  3. Bins     encode every story, put id 1023 between stories, split 90/10 at a story boundary
              -> train 4,495,881 tokens, val 499,377 tokens.
  4. Model    Transformer(vocab 1024, d_model 128, 4 layers, 4 heads, d_ff 384, ctx 256, RoPE,
              RMSNorm, SwiGLU, tied embeddings) = 984,192 params.
  5. Train    next-token cross-entropy, AdamW (lr 3e-3 cosine -> 3e-4, 100-step warmup, wd 0.1,
              grad clip 1.0), batch 32 x block 256 = 8192 tokens/step, 3000 steps = 24.6M tokens,
              seed 1337 -> val loss ~1.448 (ppl 4.25). weights/base.pt {"model", "config", "step", "val_loss"}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

from tinyserve.model import MODEL_PRESETS, Config, Transformer
from tinyserve.tokenizer import BPETokenizer
from pretrain.bpe_train import train_bpe

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
SLICE_CHARS = 12_000_000
DOC_SEP = "<|endoftext|>"


def load_corpus(raw_path: str | None, cache: str = "pretrain/data/tinystories.txt") -> str:
    if raw_path is None:
        raw_path = cache
        if not os.path.exists(raw_path):
            os.makedirs(os.path.dirname(raw_path), exist_ok=True)
            print("downloading", URL, flush=True)
            data = urllib.request.urlopen(URL, timeout=180).read().decode("utf-8")
            start = data.find(DOC_SEP) + len(DOC_SEP)
            cut = start + SLICE_CHARS
            end = data.rfind(DOC_SEP, 0, cut) + len(DOC_SEP)
            text = data[start:end]
            with open(raw_path, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"saved {raw_path}: {len(text):,} chars, {text.count(DOC_SEP):,} story separators")
    with open(raw_path, encoding="utf-8") as f:
        return f.read()


def prepare(text: str, tok_path: str, vocab_size: int, retrain_tokenizer: bool):
    """tokenizer + flat token tensor split 90/10 at a story boundary -> (tok, train_t, val_t, meta)"""
    docs = [d.strip("\n") for d in text.split(DOC_SEP) if d.strip()]
    if os.path.exists(tok_path) and not retrain_tokenizer:
        tok = BPETokenizer.load(tok_path)
        print(f"tokenizer: {tok_path} (vocab {tok.vocab_size})")
    else:
        t0 = time.time()
        merges = train_bpe("\n".join(docs), vocab_size=vocab_size)
        tok = BPETokenizer(merges, vocab_size)
        os.makedirs(os.path.dirname(tok_path) or ".", exist_ok=True)
        with open(tok_path, "w") as f:
            json.dump({"vocab_size": tok.vocab_size, "merges": [list(m) for m in tok.merges]}, f)
        print(f"trained BPE: {len(merges)} merges in {time.time() - t0:.1f}s -> {tok_path}")

    encoded = []
    for d in docs:
        ids = tok.encode(d)
        ids.append(tok.vocab_size - 1)             # <|endoftext|> between stories
        encoded.append(ids)
    total = sum(len(x) for x in encoded)
    target = int(total * 0.9)
    cum, cut = 0, total
    for ids in encoded:
        if cum >= target:
            cut = cum
            break
        cum += len(ids)
    flat = torch.tensor([i for ids in encoded for i in ids], dtype=torch.long)
    meta = dict(docs=len(docs), chars=sum(len(d) for d in docs), tokens=total,
                train_tokens=cut, val_tokens=total - cut, chars_per_token=round(sum(len(d) for d in docs) / total, 3))
    print(f"data: {meta['docs']:,} stories, {meta['chars']:,} chars, {total:,} tokens "
          f"({meta['chars_per_token']} chars/token) -> train {cut:,}, val {total - cut:,}")
    return tok, flat[:cut], flat[cut:], meta


def get_batch(arr: torch.Tensor, batch: int, block: int, gen: torch.Generator):
    starts = torch.randint(len(arr) - block - 1, (batch,), generator=gen).tolist()
    t = torch.stack([arr[s:s + block + 1] for s in starts])
    return t[:, :-1], t[:, 1:]


def lr_at(step: int, lr: float, min_lr: float, warmup: int, total: int) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="local corpus (default: download TinyStories)")
    ap.add_argument("--tokenizer", default="weights/tokenizer.json")
    ap.add_argument("--retrain_tokenizer", action="store_true", help="train the BPE tokenizer from scratch")
    ap.add_argument("--vocab_size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--max_seq_len", type=int, default=None, help="RoPE/model max_seq_len (defaults to --block)")
    ap.add_argument("--preset", choices=sorted(MODEL_PRESETS), default="tiny",
                    help="architecture preset (tiny=128x4 ~1M, large=256x12 ~10.5M)")
    ap.add_argument("--d_model", type=int, default=None)
    ap.add_argument("--n_layers", type=int, default=None)
    ap.add_argument("--n_heads", type=int, default=None)
    ap.add_argument("--d_ff", type=int, default=None)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min_lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=20)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="weights/base.pt")
    a = ap.parse_args()

    device = (
        a.device if a.device != "auto"
        else ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    )
    torch.manual_seed(a.seed)
    text = load_corpus(a.raw)
    tok, train_t, val_t, _ = prepare(text, a.tokenizer, a.vocab_size, a.retrain_tokenizer)

    arch = dict(MODEL_PRESETS[a.preset])
    for k in ("d_model", "n_layers", "n_heads", "d_ff"):
        if getattr(a, k) is not None:
            arch[k] = getattr(a, k)
    max_seq_len = a.max_seq_len or a.block
    cfg = Config(vocab_size=tok.vocab_size, d_model=arch["d_model"], n_layers=arch["n_layers"],
                 n_heads=arch["n_heads"], d_ff=arch["d_ff"], max_seq_len=max_seq_len,
                 rope_theta=10000.0, norm_eps=1e-6, tie_embeddings=True)
    model = Transformer(cfg).to(device)
    print(f"model: {sum(p.numel() for p in model.parameters()):,} params, config {cfg}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    gen = torch.Generator().manual_seed(a.seed)

    @torch.no_grad()
    def eval_loss(split, iters):
        model.eval()
        g = torch.Generator().manual_seed(12345 + (0 if split == "train" else 1))
        arr = train_t if split == "train" else val_t
        ls = []
        for _ in range(iters):
            x, y = get_batch(arr, a.batch, a.block, g)
            ls.append(F.cross_entropy(model(x.to(device)).reshape(-1, cfg.vocab_size),
                                      y.to(device).reshape(-1)).item())
        model.train()
        return sum(ls) / len(ls)

    t0 = time.time()
    best_val = float("inf")
    for step in range(a.steps):
        lr = lr_at(step, a.lr, a.min_lr, a.warmup, a.steps)
        for g_ in opt.param_groups:
            g_["lr"] = lr
        x, y = get_batch(train_t, a.batch, a.block, gen)
        logits = model(x.to(device))
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.to(device).reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        if step % a.log_every == 0:
            tps = (step + 1) * a.batch * a.block / max(1e-9, time.time() - t0)
            print(f"step {step:5d} | lr {lr:.2e} | train loss {loss.item():.4f} (ppl {math.exp(min(loss.item(), 20)):.1f}) "
                  f"| gnorm {gnorm:.2f} | {tps:,.0f} tok/s", flush=True)
        if (step > 0 and step % a.eval_every == 0) or step == a.steps - 1:
            tr = eval_loss("train", a.eval_iters)
            va = eval_loss("val", a.eval_iters)
            print(f"  eval step {step:5d} | train {tr:.4f} | val {va:.4f} (ppl {math.exp(va):.1f}) | {time.time() - t0:.1f}s", flush=True)
            if va < best_val:
                best_val = va
                os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                torch.save({"model": model.state_dict(), "config": cfg.__dict__, "step": step, "val_loss": va}, a.out)
                print(f"  saved {a.out} (val {va:.4f}) -> ppl {math.exp(va):.2f}", flush=True)
    print(f"done in {time.time() - t0:.1f}s, best val {best_val:.4f} (ppl {math.exp(best_val):.2f})")


if __name__ == "__main__":
    main()
