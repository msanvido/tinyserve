"""Train the inline action-token model (weights/fc.pt) from the TinyStories base checkpoint.

    python train.py                           # default: 75k core + 25k algos + 35k prose replay, 5500 steps
    python train.py --n_prose 0               # ablation: no prose replay (catastrophic forgetting)
    python train.py --scratch --n_prose 0     # ablation: random init instead of TinyStories base
    python train.py --no-obs-mask             # ablation: unmasked loss on prompts & observations

Key training principles:
  1. Example-aligned padded batches: every example starts cleanly at position 0 (matching
     inference) with zero cross-document attention leakage across <|endoftext|>.
  2. Exact loss masking (ignore_index = -100): on compute tasks, gradients apply ONLY to
     model-emitted tokens (reasoning prose, action tokens, digits, EOS) — NEVER to prompt
     tokens or injected observations ("=v;", "=ERR:div0;"). Following Toolformer / ToRA.
  3. Zero-download Generative Replay (Shin et al. 2017): samples diverse prose stories from
     the frozen weights/base.pt checkpoint (both full stories and mid-story word-boundary
     slices) with zero <exec> tokens. Minimizing cross-entropy on x ~ p_base minimizes
     KL(p_base || p_theta), preserving general English fluency and teaching the model
     *when NOT to emit <exec>*.
  4. Ephemeral <exec> compaction alignment: splits multi-block traces into exact
     post-compaction segments so training matches inference KV-cache eviction.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
import torch.nn.functional as F

from tinyserve.algos import ALGO_FAMILIES, make_algo_task
from tinyserve.isa import ACTION_ID, ACTION_NAMES, BASE, VOCAB_SIZE
from tinyserve.model import Config, Transformer, apply_rope
from tinyserve.tasks import EOS_ID, make_dataset
from tinyserve.tokenizer import BPETokenizer


def build_model(base_path: str | None, device: str, scratch: bool = False):
    if scratch or base_path is None:
        cfg = Config(vocab_size=VOCAB_SIZE)
        model = Transformer(cfg).to(device)
        return model, cfg
    ck = torch.load(base_path, map_location="cpu", weights_only=False)
    old = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    cfg = Config(**{**old.__dict__, "vocab_size": VOCAB_SIZE})
    model = Transformer(cfg).to(device)
    sd = model.state_dict()
    for k, v in ck["model"].items():
        if k in ("model.embed_tokens.weight", "lm_head.weight"):
            n = min(sd[k].shape[0], v.shape[0])
            sd[k][:n] = v[:n].to(device)
        elif k in sd:
            sd[k] = v.to(device)
    model.load_state_dict(sd)
    return model, cfg


@torch.no_grad()
def sample_base_prose(base_path: str, tok: BPETokenizer, n_examples: int, device: str = "cpu",
                      seed: int = 42, n_unique: int = 3072, seq_len: int = 96) -> list[dict]:
    """Generate zero-download prose replay examples directly from frozen weights/base.pt.

    Uses batched KV-cached sampling at temp=0.95 (top_k=80) to draw stories from p_base,
    then constructs both full-story starts and random word-boundary slices so lowercase
    free-text prompts (e.g. 'the quick fox jumped over') stay in TEXT mode.
    """
    if n_examples <= 0:
        return []
    ck = torch.load(base_path, map_location=device, weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    base = Transformer(cfg).to(device)
    base.load_state_dict(ck["model"])
    base.eval()

    g = torch.Generator(device=device).manual_seed(seed)
    mm = base.model
    H, D, C = cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.d_model
    batch_sz = 256
    n_unique = min(n_unique, max(batch_sz, n_examples))
    stories: list[list[int]] = []

    while len(stories) < n_unique:
        B = min(batch_sz, n_unique - len(stories))
        ks = [torch.empty(B, H, seq_len, D, device=device) for _ in range(cfg.n_layers)]
        vs = [torch.empty(B, H, seq_len, D, device=device) for _ in range(cfg.n_layers)]
        cur = torch.full((B, 1), tok.special_id, dtype=torch.long, device=device)
        out = torch.empty(B, seq_len, dtype=torch.long, device=device)
        for pos in range(seq_len):
            x = mm.embed_tokens(cur)
            cos, sin = mm.rope_cos[pos:pos + 1], mm.rope_sin[pos:pos + 1]
            for li, layer in enumerate(mm.layers):
                xn = layer.input_layernorm(x)
                a = layer.self_attn
                q = apply_rope(a.q_proj(xn).view(B, 1, H, D).transpose(1, 2), cos, sin)
                kn = apply_rope(a.k_proj(xn).view(B, 1, H, D).transpose(1, 2), cos, sin)
                vn = a.v_proj(xn).view(B, 1, H, D).transpose(1, 2)
                ks[li][:, :, pos:pos + 1] = kn
                vs[li][:, :, pos:pos + 1] = vn
                K, V = ks[li][:, :, :pos + 1], vs[li][:, :, :pos + 1]
                probs = F.softmax((q @ K.transpose(-2, -1)) / math.sqrt(D), dim=-1)
                x = x + a.o_proj((probs @ V).transpose(1, 2).contiguous().view(B, 1, C))
                x = x + layer.mlp(layer.post_attention_layernorm(x))
            logits = base.lm_head(mm.norm(x))[:, 0] / 0.95
            v, idx = torch.topk(logits, 80, dim=-1)
            nxt = idx.gather(-1, torch.multinomial(F.softmax(v, dim=-1), 1, generator=g))
            out[:, pos] = nxt[:, 0]
            cur = nxt
        for row in out.cpu().tolist():
            if EOS_ID in row:
                row = row[:row.index(EOS_ID) + 1]
            if len(row) >= 16:
                stories.append(row)

    # Expand stories into full-start + random word-boundary slices (covers lowercase continuations)
    rng = random.Random(seed + 1)
    examples: list[dict] = []
    for _ in range(n_examples):
        s = rng.choice(stories)
        if rng.random() < 0.45 or len(s) < 32:
            seq = s
        else:
            # Slice at a random space-prefixed token so the continuation starts cleanly on a word
            hi = len(s) - 16
            starts = [i for i in range(4, hi) if tok.decode([s[i]]).startswith(" ")]
            st = rng.choice(starts) if starts else rng.randrange(4, hi)
            chunk = tok.decode(s[st:]).lstrip(" ")
            seq = tok.encode(chunk)
            if s[-1] == EOS_ID:
                seq = seq + [EOS_ID]
            if len(seq) < 12:
                seq = s
        examples.append({"fam": "prose", "ids": seq, "loss_mask": [1] * len(seq)})
    return examples


def expand_compacted_examples(examples: list[dict]) -> list[dict]:
    """Expand examples with <exec>...<end> blocks into exact inference-aligned compacted segments.

    When compact_exec=True at inference, exiting a top-level <exec> block rewinds the KV cache
    to before <exec> and keeps ONLY the injected observation tokens ('=v;' / '=ERR:...;').
    Training each post-<end> continuation on the compacted prefix ensures zero train/test skew
    and exact RoPE position alignment:
      [P] [B1] [T1] [B2] [T2]  -->
        1) [P] [B1]                        (loss on P_gen + B1_ops + <end>)
        2) [P] [obs1] [T1] [B2]            (loss on T1 + B2_ops + <end>)
        3) [P] [obs1] [T1] [obs2] [T2]     (loss on T2)
    """
    EXEC_ID = ACTION_ID["<exec>"]
    IF_ID = ACTION_ID["<if>"]
    END_ID = ACTION_ID["<end>"]
    OBS_ID = ACTION_ID["<observe>"]
    out: list[dict] = []

    for ex in examples:
        ids = ex["ids"]
        mask = ex["loss_mask"]
        if EXEC_ID not in ids:
            out.append(ex)
            continue

        prefix_ids: list[int] = []
        cur_ids: list[int] = []
        cur_mask: list[int] = []
        i = 0
        n = len(ids)
        saw_block = False

        while i < n:
            if ids[i] == EXEC_ID:
                saw_block = True
                depth = 0
                j = i + 1
                obs_ids: list[int] = []
                last_op = EXEC_ID
                while j < n:
                    tok_id = ids[j]
                    if tok_id == IF_ID:
                        depth += 1
                        last_op = tok_id
                    elif tok_id == END_ID:
                        if depth == 0:
                            break
                        depth -= 1
                        last_op = tok_id
                    elif mask[j] == 0:
                        if last_op != OBS_ID:
                            obs_ids.append(tok_id)
                    elif tok_id >= BASE:
                        last_op = tok_id
                    j += 1
                end_idx = min(j, n - 1)
                block_ids = ids[i:end_idx + 1]
                block_mask = mask[i:end_idx + 1]

                seg_ids = prefix_ids + cur_ids + block_ids
                seg_mask = [0] * len(prefix_ids) + cur_mask + block_mask
                if len(seg_ids) >= 2 and any(seg_mask[1:]):
                    out.append({"fam": ex["fam"], "ids": seg_ids, "loss_mask": seg_mask})

                # Compact the completed block: keep ONLY injected observations (if any)
                if obs_ids:
                    prefix_ids = prefix_ids + cur_ids + obs_ids
                else:
                    prefix_ids = prefix_ids + cur_ids + block_ids
                cur_ids = []
                cur_mask = []
                i = end_idx + 1
            else:
                cur_ids.append(ids[i])
                cur_mask.append(mask[i])
                i += 1

        if not saw_block:
            out.append(ex)
        elif cur_ids and any(cur_mask):
            seg_ids = prefix_ids + cur_ids
            seg_mask = [0] * len(prefix_ids) + cur_mask
            if len(seg_ids) >= 2 and any(seg_mask[1:]):
                out.append({"fam": ex["fam"], "ids": seg_ids, "loss_mask": seg_mask})

    return out


def make_batch(examples: list[dict], indices: list[int], mask_obs: bool = True, max_seq_len: int = 256):
    """Build an example-aligned padded (x, y) batch with -100 on prompt/observation/pad targets."""
    seqs = [examples[i]["ids"][:max_seq_len] for i in indices]
    masks = [examples[i]["loss_mask"][:max_seq_len] for i in indices]
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    x = torch.full((B, max_len - 1), EOS_ID, dtype=torch.long)
    y = torch.full((B, max_len - 1), -100, dtype=torch.long)
    for b, (s, m) in enumerate(zip(seqs, masks)):
        L = len(s) - 1
        x[b, :L] = torch.tensor(s[:-1], dtype=torch.long)
        tgt = torch.tensor(s[1:], dtype=torch.long)
        if mask_obs:
            keep = torch.tensor(m[1:], dtype=torch.bool)
            tgt = tgt.masked_fill(~keep, -100)
        y[b, :L] = tgt
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="weights/base.pt")
    ap.add_argument("--prose-base", default="weights/base.pt", help="frozen base checkpoint for prose replay")
    ap.add_argument("--out", default="weights/fc.pt")
    ap.add_argument("--log", default="weights/train_log.json", help="JSON metrics log path")
    ap.add_argument("--steps", type=int, default=5500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--n_train", type=int, default=75000)
    ap.add_argument("--n_algos", type=int, default=25000, help="modular stack algorithms (gcd, quad, sort3, collatz)")
    ap.add_argument("--n_val", type=int, default=2500)
    ap.add_argument("--n_prose", type=int, default=35000, help="generative prose replay samples from base.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--scratch", action="store_true", help="ablation: train from random init")
    ap.add_argument("--no-obs-mask", action="store_true", help="ablation: unmasked loss on prompts & observations")
    ap.add_argument("--no-compact-exec", action="store_true",
                    help="keep full <exec>...<end> bytecode in context after <end> instead of compacting to observations")
    a = ap.parse_args()

    device = a.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    tok = BPETokenizer.load("weights/tokenizer.json")
    model, cfg = build_model(a.base, device, scratch=a.scratch)
    mask_obs = not a.no_obs_mask
    compact_exec = not a.no_compact_exec
    print(f"device {device} | vocab {cfg.vocab_size} | params {sum(p.numel() for p in model.parameters()):,} | "
          f"init={'scratch' if a.scratch else a.base} | loss_mask={'policy_only' if mask_obs else 'full_stream'} | "
          f"compact_exec={compact_exec} | prose_replay={a.n_prose:,}")

    t0 = time.time()
    tr_compute = make_dataset(tok, a.n_train, seed=1, split="train")
    algo_rng = random.Random(11)
    tr_algos = [make_algo_task(tok, algo_rng, algo_rng.choice(ALGO_FAMILIES), split="train") for _ in range(a.n_algos)]
    va_compute = make_dataset(tok, min(a.n_val, 480), seed=2, split="train")
    va_algos = [make_algo_task(tok, random.Random(22 + i), ALGO_FAMILIES[i % len(ALGO_FAMILIES)], split="train") for i in range(160)] if a.n_algos > 0 else []
    va_all = va_algos + va_compute
    tr_nc = []
    if compact_exec:
        # keep ~25% non-compacted copies so the model also behaves in compact_exec=False mode
        # (rl.py rollouts use non-compacted sequences)
        rng_nc = random.Random(5)
        tr_nc = [ex for ex in tr_compute if rng_nc.random() < 0.25] + [ex for ex in tr_algos if rng_nc.random() < 0.25]
        tr_compute = expand_compacted_examples(tr_compute)
        tr_algos = expand_compacted_examples(tr_algos)
        va_all = expand_compacted_examples(va_all)
    tr_prose = sample_base_prose(a.prose_base, tok, a.n_prose, device=device, seed=42) if a.n_prose > 0 else []
    va_prose = sample_base_prose(a.prose_base, tok, 256, device=device, seed=999, n_unique=256) if a.n_prose > 0 else []
    tr = tr_compute + tr_algos + tr_nc + tr_prose
    tr_toks = sum(len(ex["ids"]) for ex in tr)
    tr_act = sum(sum(ex["loss_mask"]) for ex in tr)
    print(f"data: {len(tr_compute):,} compute + {len(tr_algos):,} algos + {len(tr_nc):,} non-compacted + {len(tr_prose):,} prose = {len(tr):,} train "
          f"({tr_toks:,} tok, {tr_act:,} supervised) | {len(va_all):,} val  ({time.time() - t0:.1f}s)")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    gen = torch.Generator().manual_seed(a.seed)

    @torch.no_grad()
    def eval_loss(dataset, n_max=640):
        model.eval()
        ls = []
        for s in range(0, min(len(dataset), n_max), a.batch):
            idx = list(range(s, min(s + a.batch, len(dataset))))
            x, y = make_batch(dataset, idx, mask_obs=True, max_seq_len=cfg.max_seq_len)
            ls.append(F.cross_entropy(model(x.to(device)).reshape(-1, cfg.vocab_size),
                                      y.to(device).reshape(-1), ignore_index=-100).item())
        model.train()
        return sum(ls) / max(1, len(ls))

    warmup = min(150, max(10, a.steps // 15))
    t0 = time.time()
    best = float("inf")
    seen_tokens = 0
    history = {"train": [], "val": [], "meta": {"steps": a.steps, "batch": a.batch, "lr": a.lr,
                                                 "n_train": a.n_train, "n_prose": a.n_prose,
                                                 "init": "scratch" if a.scratch else a.base,
                                                 "loss_mask": "policy_only" if mask_obs else "full_stream",
                                                 "compact_exec": compact_exec}}
    model.train()
    for step in range(a.steps):
        if step < warmup:
            lr = a.lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, a.steps - warmup)
            lr = a.lr * 0.05 + 0.95 * a.lr * 0.5 * (1 + math.cos(math.pi * prog))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        idx = torch.randint(len(tr), (a.batch,), generator=gen).tolist()
        x, y = make_batch(tr, idx, mask_obs=mask_obs, max_seq_len=cfg.max_seq_len)
        seen_tokens += int(x.numel())
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 250 == 0 or step == a.steps - 1:
            tps = seen_tokens / max(1e-9, time.time() - t0)
            history["train"].append({"step": step, "lr": round(lr, 7), "train_loss": round(float(loss.item()), 4)})
            print(f"step {step:5d}  lr {lr:.2e}  train_loss {loss.item():.4f}  ({tps:,.0f} tok/s)", flush=True)
        if (step + 1) % 500 == 0 or step == a.steps - 1:
            vl = eval_loss(va_all)
            pl = eval_loss(va_prose, n_max=256) if va_prose else float("nan")
            history["val"].append({"step": step + 1, "policy_loss": round(vl, 4),
                                   "prose_loss": None if math.isnan(pl) else round(pl, 4)})
            print(f"   val policy_loss {vl:.4f}  |  val prose_loss {pl:.4f}", flush=True)
            if vl < best:
                best = vl
                torch.save({
                    "model": model.state_dict(),
                    "config": cfg.__dict__,
                    "step": step,
                    "val_loss": vl,
                    "val_prose_loss": pl,
                    "action_names": ACTION_NAMES,
                    "base_vocab": BASE,
                    "init": "scratch" if a.scratch else a.base,
                    "loss_mask": "policy_only" if mask_obs else "full_stream",
                    "compact_exec": compact_exec,
                    "n_prose": a.n_prose,
                }, a.out)
                print(f"   saved {a.out}", flush=True)
    if a.log:
        with open(a.log, "w") as f:
            json.dump(history, f, indent=2)
        print(f"saved metrics log to {a.log}")
    print(f"done in {time.time() - t0:.1f}s, best val policy_loss {best:.4f}")


if __name__ == "__main__":
    main()
