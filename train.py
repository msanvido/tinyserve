"""Train the function-calling model (weights/fc.pt) from the TinyStories base checkpoint.

    python train.py                  # 3000 steps, auto device, ~1-3M tokens of synthetic tasks
    python train.py --steps 500 --device cpu

* loads weights/base.pt (vocab 1024), builds a model with vocab 1042 (+18 action tokens),
  copies the old embedding rows, initialises the 18 new rows ~ N(0, 0.02)
* generates synthetic tasks on the fly from tinyserve.tasks (11 families; prompt + program in
  action tokens + observation text after every <print> + <|endoftext|>)
* next-token cross-entropy, AdamW, warmup + cosine, saves weights/fc.pt
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn.functional as F

from tinyserve.isa import ACTION_NAMES, BASE, VOCAB_SIZE
from tinyserve.model import Config, Transformer
from tinyserve.tasks import make_stream
from tinyserve.tokenizer import BPETokenizer


def build_model(base_path: str, device: str):
    ck = torch.load(base_path, map_location="cpu", weights_only=False)
    old = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    cfg = Config(**{**old.__dict__, "vocab_size": VOCAB_SIZE})
    model = Transformer(cfg).to(device)
    sd = model.state_dict()
    for k, v in ck["model"].items():
        if k in ("model.embed_tokens.weight", "lm_head.weight"):
            sd[k][:BASE] = v.to(device)                # rows 0..1023 copied; new rows keep the N(0,0.02) init
        elif k in sd:
            sd[k] = v.to(device)
    model.load_state_dict(sd)
    return model, cfg


def get_batch(arr: torch.Tensor, batch: int, block: int, gen: torch.Generator):
    starts = torch.randint(len(arr) - block - 1, (batch,), generator=gen).tolist()
    rows = [arr[s:s + block + 1] for s in starts]
    t = torch.stack(rows)
    return t[:, :-1], t[:, 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="weights/base.pt")
    ap.add_argument("--out", default="weights/fc.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--n_train", type=int, default=60000)
    ap.add_argument("--n_val", type=int, default=3000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    device = a.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(a.seed)
    tok = BPETokenizer.load("weights/tokenizer.json")
    model, cfg = build_model(a.base, device)
    print(f"device {device} | model vocab {cfg.vocab_size}, params {sum(p.numel() for p in model.parameters()):,}")

    t0 = time.time()
    tr_list, _ = make_stream(tok, a.n_train, seed=1)
    va_list, _ = make_stream(tok, a.n_val, seed=2)
    tr = torch.tensor(tr_list, dtype=torch.long)
    va = torch.tensor(va_list, dtype=torch.long)
    print(f"data: train {len(tr):,} tokens, val {len(va):,} tokens  ({time.time() - t0:.1f}s)")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    gen = torch.Generator().manual_seed(a.seed)
    vg = torch.Generator().manual_seed(99)

    @torch.no_grad()
    def val_loss():
        model.eval()
        ls = []
        for _ in range(10):
            x, y = get_batch(va, a.batch, a.block, vg)
            ls.append(F.cross_entropy(model(x.to(device)).reshape(-1, cfg.vocab_size), y.to(device).reshape(-1)).item())
        model.train()
        return sum(ls) / len(ls)

    warmup = 100
    t0 = time.time()
    best = float("inf")
    model.train()
    for step in range(a.steps):
        if step < warmup:
            lr = a.lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, a.steps - warmup)
            lr = a.lr * 0.1 + 0.9 * a.lr * 0.5 * (1 + math.cos(math.pi * prog))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        x, y = get_batch(tr, a.batch, a.block, gen)
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            tps = (step + 1) * a.batch * a.block / max(1e-9, time.time() - t0)
            print(f"step {step:5d}  lr {lr:.2e}  loss {loss.item():.4f}  ({tps:,.0f} tok/s)", flush=True)
        if (step + 1) % 500 == 0 or step == a.steps - 1:
            vl = val_loss()
            print(f"   val loss {vl:.4f}", flush=True)
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "config": cfg.__dict__, "step": step,
                            "val_loss": vl, "action_names": ACTION_NAMES, "base_vocab": BASE}, a.out)
                print(f"   saved {a.out}", flush=True)
    print(f"done in {time.time() - t0:.0f}s, best val {best:.4f}")


if __name__ == "__main__":
    main()
