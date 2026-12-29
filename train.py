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
import os
import random
import time

import torch
import torch.nn.functional as F

from tinyserve.algos import ALGO_FAMILIES, make_algo_task
from tinyserve.isa import ACTION_ID, ACTION_NAMES, BASE, VOCAB_SIZE
from tinyserve.model import MODEL_PRESETS, Config, Transformer, apply_rope
from tinyserve.deepstack import make_deep_task, make_vault_task
from tinyserve.wordproblems import make_word_problem
from tinyserve.tasks import EOS_ID, make_dataset
from tinyserve.tokenizer import BPETokenizer


def build_model(base_path: str | None, device: str, scratch: bool = False,
                preset: str | None = None, max_seq_len: int | None = None):
    """Build a model from scratch or warm-start from a checkpoint (shape-safe, preset overrides)."""
    arch = dict(MODEL_PRESETS[preset]) if preset else {}
    if scratch or base_path is None:
        cfg = Config(vocab_size=VOCAB_SIZE, **arch)
        if max_seq_len is not None:
            cfg.max_seq_len = max_seq_len
        model = Transformer(cfg).to(device)
        return model, cfg
    ck = torch.load(base_path, map_location="cpu", weights_only=False)
    old = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    cfg = Config(**{**old.__dict__, "vocab_size": VOCAB_SIZE, **arch})
    if max_seq_len is not None:
        cfg.max_seq_len = max_seq_len
    model = Transformer(cfg).to(device)
    sd = model.state_dict()
    for k, v in ck["model"].items():
        if k in ("model.embed_tokens.weight", "lm_head.weight"):
            r = min(sd[k].shape[0], v.shape[0])
            c = min(sd[k].shape[1], v.shape[1])
            sd[k][:r, :c] = v[:r, :c].to(device)
        elif k in sd and sd[k].shape == v.shape:
            sd[k] = v.to(device)
    model.load_state_dict(sd)
    return model, cfg


@torch.no_grad()
def sample_base_prose(base_path: str, tok: BPETokenizer, n_examples: int, device: str = "cpu",
                      seed: int = 42, n_unique: int = 3072, seq_len: int = 96,
                      cache_path: str | None = None) -> list[dict]:
    """Generate zero-download prose replay examples directly from frozen weights/base.pt.

    Uses batched KV-cached sampling at temp=0.95 (top_k=80) to draw stories from p_base,
    then constructs both full-story starts and random word-boundary slices so lowercase
    free-text prompts (e.g. 'the quick fox jumped over') stay in TEXT mode.
    When cache_path is set, caches generated slices on disk so subsequent runs skip rollout.
    """
    if n_examples <= 0:
        return []
    st_base = os.stat(base_path)
    cache_key = (os.path.basename(base_path), st_base.st_size, int(st_base.st_mtime), n_examples, seed, n_unique, seq_len)
    cache_store: dict = {}
    if cache_path and os.path.exists(cache_path):
        try:
            loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict):
                cache_store = loaded
                if cache_key in cache_store:
                    return cache_store[cache_key]
        except Exception:
            cache_store = {}

    # Autoregressive 1-token rollout is much faster on CPU than launching 96 tiny MPS kernels
    rollout_dev = "cpu" if str(device).startswith("mps") else device
    ck = torch.load(base_path, map_location=rollout_dev, weights_only=False)
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in Config.__dataclass_fields__})
    base = Transformer(cfg).to(rollout_dev)
    base.load_state_dict(ck["model"])
    base.eval()

    g = torch.Generator(device=rollout_dev).manual_seed(seed)
    mm = base.model
    H, D, C = cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.d_model
    batch_sz = 256
    n_unique = min(n_unique, max(batch_sz, n_examples))
    stories: list[list[int]] = []

    while len(stories) < n_unique:
        B = min(batch_sz, n_unique - len(stories))
        ks = [torch.empty(B, H, seq_len, D, device=rollout_dev) for _ in range(cfg.n_layers)]
        vs = [torch.empty(B, H, seq_len, D, device=rollout_dev) for _ in range(cfg.n_layers)]
        cur = torch.full((B, 1), tok.special_id, dtype=torch.long, device=rollout_dev)
        out = torch.empty(B, seq_len, dtype=torch.long, device=rollout_dev)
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
    if cache_path:
        try:
            cache_store[cache_key] = examples
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            torch.save(cache_store, cache_path)
        except Exception:
            pass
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


def masked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact cross-entropy with ignore_index=-100 that also works cleanly on PyTorch 2.0.x MPS
    (avoids a Metal nll_loss SIGBUS on ignore_index=-100 while matching F.cross_entropy to ~1e-7)."""
    if logits.device.type == "mps":
        valid = targets.ne(-100)
        safe_t = targets.clamp_min(0)
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
        return (nll * valid).sum() / valid.sum().clamp_min(1)
    return F.cross_entropy(logits, targets, ignore_index=-100)


LENGTH_BUCKETS = (32, 64, 96, 128, 192, 256, 384, 512, 768, 1024)


def _quantize_len(max_len: int, max_seq_len: int = 256) -> int:
    """Round batch sequence length up to a small fixed bucket (avoids MPSGraph / CUDA recompilation)."""
    for b in LENGTH_BUCKETS:
        if max_len <= b:
            return min(b, max_seq_len)
    return max_seq_len


class LengthBucketSampler:
    """Group examples into fixed length buckets to eliminate padding waste AND avoid
    per-shape Metal/MPSGraph shader recompilation (bounded set of bucket tensor shapes)."""

    def __init__(self, examples: list[dict], batch_size: int, seed: int = 0, max_seq_len: int = 256):
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self._groups: dict[int, list[int]] = {}
        for i, ex in enumerate(examples):
            L = min(len(ex["ids"]), max_seq_len)
            b = _quantize_len(L, max_seq_len)
            self._groups.setdefault(b, []).append(i)
        self._batches: list[list[int]] = []
        self._pos = 0
        self._refill()

    def _refill(self):
        B = self.batch_size
        batches: list[list[int]] = []
        for idxs in self._groups.values():
            pool = list(idxs)
            self.rng.shuffle(pool)
            n_full = (len(pool) // B) * B
            for i in range(0, n_full, B):
                batches.append(pool[i:i + B])
        self.rng.shuffle(batches)
        self._batches = batches
        self._pos = 0

    def next_batch(self) -> list[int]:
        if self._pos >= len(self._batches):
            self._refill()
        b = self._batches[self._pos]
        self._pos += 1
        return b


def make_batch(examples: list[dict], indices: list[int], mask_obs: bool = True, max_seq_len: int = 256,
               quantize_len: bool = False):
    """Build an example-aligned padded (x, y) batch with -100 on prompt/observation/pad targets."""
    seqs = [examples[i]["ids"][:max_seq_len] for i in indices]
    masks = [examples[i]["loss_mask"][:max_seq_len] for i in indices]
    max_len = max(len(s) for s in seqs)
    if quantize_len:
        max_len = _quantize_len(max_len, max_seq_len)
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
    ap.add_argument("--preset", choices=sorted(MODEL_PRESETS), default=None,
                    help="override architecture preset (default: architecture stored in --base, or tiny if --scratch)")
    ap.add_argument("--max_seq_len", type=int, default=None,
                    help="override model context length (RoPE table + training max_seq_len)")
    ap.add_argument("--prose-base", default="weights/base.pt", help="frozen base checkpoint for prose replay")
    ap.add_argument("--out", default="weights/fc.pt")
    ap.add_argument("--log", default="weights/train_log.json", help="JSON metrics log path")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3.0e-3)
    ap.add_argument("--n_train", type=int, default=75000)
    ap.add_argument("--n_algos", type=int, default=25000, help="modular stack algorithms (gcd, quad, sort3, collatz)")
    ap.add_argument("--n_deep", type=int, default=0, help="deep-stack SFT examples (tinyserve/deepstack.py)")
    ap.add_argument("--n_vault", type=int, default=0, help="long-context vault retrieval SFT examples (make_vault_task)")
    ap.add_argument("--n_wpm", type=int, default=0, help="diverse zero-shot word-problem curriculum SFT examples (wordproblems.py)")
    ap.add_argument("--gsm8k_train", default="", help="path to GSM8K *train* jsonl (compiles calculator traces; fine-tuned runs only)")
    ap.add_argument("--gsm8k_aug", type=int, default=2, help="numeric augmentations per clean GSM8K train problem")
    ap.add_argument("--prose_seq_len", type=int, default=96, help="max token length of generative prose replay sequences")
    ap.add_argument("--n_val", type=int, default=2500)
    ap.add_argument("--n_prose", type=int, default=35000, help="generative prose replay samples from base.pt")
    ap.add_argument("--prose-cache", default="weights/prose_cache.pt", help="disk cache for base.pt prose replay ('' to disable)")
    ap.add_argument("--no-bucket", action="store_true", help="disable length-bucketed batching (random padding)")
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
    model, cfg = build_model(a.base, device, scratch=a.scratch, preset=a.preset, max_seq_len=a.max_seq_len)
    mask_obs = not a.no_obs_mask
    compact_exec = not a.no_compact_exec
    print(f"device {device} | vocab {cfg.vocab_size} | params {sum(p.numel() for p in model.parameters()):,} | "
          f"init={'scratch' if a.scratch else a.base} | loss_mask={'policy_only' if mask_obs else 'full_stream'} | "
          f"compact_exec={compact_exec} | prose_replay={a.n_prose:,}")

    t0 = time.time()
    tr_compute = make_dataset(tok, a.n_train, seed=1, split="train")
    algo_rng = random.Random(11)
    tr_algos = [make_algo_task(tok, algo_rng, algo_rng.choice(ALGO_FAMILIES), split="train") for _ in range(a.n_algos)]
    deep_rng = random.Random(77)
    tr_deep = [make_deep_task(tok, deep_rng) for _ in range(a.n_deep)] if a.n_deep > 0 else []
    vault_rng = random.Random(88)
    tr_vault = [make_vault_task(tok, vault_rng) for _ in range(a.n_vault)] if a.n_vault > 0 else []
    wpm_rng = random.Random(99)
    tr_wpm_raw = [make_word_problem(tok, wpm_rng, split="train") for _ in range(a.n_wpm)] if a.n_wpm > 0 else []
    tr_wpm = tr_wpm_raw
    tr_gsm: list[dict] = []
    tr_gsm_raw = []
    if a.gsm8k_train:
        from tinyserve.gsm8k_sft import build_gsm8k_sft_examples
        tr_gsm_raw = build_gsm8k_sft_examples(tok, a.gsm8k_train, n_aug=a.gsm8k_aug, expand_fn=expand_compacted_examples if compact_exec else None, original_repeats=3)
        print(f"gsm8k train compiled examples (incl. numeric aug): {len(tr_gsm_raw):,}", flush=True)
    va_compute = make_dataset(tok, min(a.n_val, 480), seed=2, split="train")
    va_algos = [make_algo_task(tok, random.Random(22 + i), ALGO_FAMILIES[i % len(ALGO_FAMILIES)], split="train") for i in range(160)] if a.n_algos > 0 else []
    va_all = va_algos + va_compute
    tr_nc = []
    if compact_exec:
        # keep ~25% non-compacted copies so the model also behaves in compact_exec=False mode
        # (non-compacted decoding / --no-compact-exec runs use uncompressed sequences)
        rng_nc = random.Random(5)
        tr_nc = ([ex for ex in tr_compute if rng_nc.random() < 0.25]
                 + [ex for ex in tr_algos if rng_nc.random() < 0.25]
                 + [ex for ex in tr_deep if rng_nc.random() < 0.25]
                 + [ex for ex in tr_vault if rng_nc.random() < 0.25]
                 + [ex for ex in tr_wpm_raw if rng_nc.random() < 0.25]
                 + [ex for ex in tr_gsm_raw if rng_nc.random() < 0.25])
        tr_compute = expand_compacted_examples(tr_compute)
        tr_algos = expand_compacted_examples(tr_algos)
        tr_deep = expand_compacted_examples(tr_deep)
        tr_vault = expand_compacted_examples(tr_vault)
        tr_wpm = expand_compacted_examples(tr_wpm)
        tr_gsm = expand_compacted_examples(tr_gsm_raw) if tr_gsm_raw else []
        va_all = expand_compacted_examples(va_all)
    prose_cache = a.prose_cache or None
    tr_prose = sample_base_prose(a.prose_base, tok, a.n_prose, device=device, seed=42,
                                seq_len=a.prose_seq_len, cache_path=prose_cache) if a.n_prose > 0 else []
    va_prose = sample_base_prose(a.prose_base, tok, 256, device=device, seed=999, n_unique=256,
                                seq_len=a.prose_seq_len, cache_path=prose_cache) if a.n_prose > 0 else []
    if tr_gsm_raw and not compact_exec:
        tr_gsm = tr_gsm_raw
    tr = tr_compute + tr_algos + tr_deep + tr_vault + tr_wpm + tr_gsm + tr_nc + tr_prose
    tr_toks = sum(len(ex["ids"]) for ex in tr)
    tr_act = sum(sum(ex["loss_mask"]) for ex in tr)
    print(f"data: {len(tr_compute):,} compute + {len(tr_algos):,} algos + {len(tr_deep):,} deep + {len(tr_vault):,} vault + {len(tr_wpm):,} wpm + {len(tr_gsm):,} gsm + {len(tr_nc):,} non-compacted + {len(tr_prose):,} prose = {len(tr):,} train "
          f"({tr_toks:,} tok, {tr_act:,} supervised) | {len(va_all):,} val | bucketed={not a.no_bucket}  ({time.time() - t0:.1f}s)")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    gen = torch.Generator().manual_seed(a.seed)
    sampler = None if a.no_bucket else LengthBucketSampler(tr, a.batch, seed=a.seed, max_seq_len=cfg.max_seq_len)

    quantize_len = (device == "mps") and (not a.no_bucket)

    @torch.no_grad()
    def eval_loss(dataset, n_max=640):
        model.eval()
        ls = []
        n = min(len(dataset), n_max)
        order = sorted(range(n), key=lambda i: len(dataset[i]["ids"]))
        for s in range(0, n, a.batch):
            idx = order[s:min(s + a.batch, n)]
            x, y = make_batch(dataset, idx, mask_obs=True, max_seq_len=cfg.max_seq_len, quantize_len=quantize_len)
            ls.append(masked_cross_entropy(model(x.to(device)).reshape(-1, cfg.vocab_size),
                                           y.to(device).reshape(-1)).item())
        model.train()
        return sum(ls) / max(1, len(ls))

    warmup = min(150, max(10, a.steps // 15))
    t0 = time.time()
    best = float("inf")
    seen_tokens = 0
    history = {"train": [], "val": [], "meta": {"steps": a.steps, "batch": a.batch, "lr": a.lr,
                                                 "n_train": a.n_train, "n_prose": a.n_prose, "n_deep": a.n_deep, "n_vault": a.n_vault, "n_wpm": a.n_wpm, "gsm8k_train": bool(a.gsm8k_train), "gsm8k_aug": a.gsm8k_aug,
                                                  "max_seq_len": cfg.max_seq_len,
                                                 "init": "scratch" if a.scratch else a.base,
                                                 "loss_mask": "policy_only" if mask_obs else "full_stream",
                                                 "compact_exec": compact_exec,
                                                 "bucketed": not a.no_bucket, "device": device}}
    model.train()
    for step in range(a.steps):
        if step < warmup:
            lr = a.lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, a.steps - warmup)
            lr = a.lr * 0.05 + 0.95 * a.lr * 0.5 * (1 + math.cos(math.pi * prog))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        idx = sampler.next_batch() if sampler is not None else torch.randint(len(tr), (a.batch,), generator=gen).tolist()
        x, y = make_batch(tr, idx, mask_obs=mask_obs, max_seq_len=cfg.max_seq_len, quantize_len=quantize_len)
        seen_tokens += int(x.numel())
        x, y = x.to(device), y.to(device)
        loss = masked_cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1))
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
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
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
