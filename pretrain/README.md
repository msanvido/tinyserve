# pretrain — how `weights/base.pt` was made (reproducible from scratch)

`weights/base.pt` is the **984,192-parameter TinyStories pretrain** that the 1M tinyllmvm model starts
from (`train.py` copies its rows 0..1023 and adds the 31 VM action-token rows to reach 988,160).

When the project began, this pretraining was done in a local `tiny-llm` folder (the "tiny-llm"
phase: BPE tokenizer, model, training loop, explainers). That folder was never part of this GitHub
repo — only `weights/base.pt` was shipped. This folder closes that gap: it recreates the base model
from a fresh checkout, with no downloads except the TinyStories text file itself.

```bash
# full run: download TinyStories -> tokenize -> train 3000 steps -> weights/base.pt  (~3-4 min on MPS)
python pretrain/train_base.py

# smoke test (5 steps, tiny batches)
python pretrain/train_base.py --steps 5 --batch 4 --block 64 --eval_every 2 --eval_iters 2 --log_every 1 --out /tmp/base_test.pt

# retrain the BPE tokenizer too, from scratch (see "Tokenizer provenance" below)
python pretrain/train_base.py --retrain_tokenizer --tokenizer /tmp/tok_new.json --out /tmp/base_new.pt

# use a local corpus instead of downloading
python pretrain/train_base.py --raw pretrain/data/tinystories.txt
```

`pretrain/data/tinystories.txt` is a download cache (gitignored, 12 MB) — created automatically on first run.

## The original recipe (numbers from the shipped base.pt)

| stage | what was done | numbers |
|---|---|---|
| **1. data** | `TinyStoriesV2-GPT4-valid.txt` from HuggingFace (22.5 MB). Skip to the first `<|endoftext|>`, keep the next 12,000,000 chars, cut back to the last `<|endoftext|>` | 11,999,567 chars, 14,789 story separators → **14,788 stories** |
| **2. tokenizer** | byte-level BPE, vocab **1024** = 256 bytes + 767 merges + `<|endoftext|>` = 1023 (`pretrain/bpe_train.py`; same code as the original `tiny_llm/bpe.py`) | 767 merges, ~2 s; **2.357 chars/token** on TinyStories |
| **3. bins** | encode every story, put id 1023 between stories, split 90/10 at a story boundary | **4,995,258** tokens: train **4,495,881** / val **499,377** |
| **4. model** | Llama-style transformer: vocab 1024, d_model 128, 4 layers, 4 heads, d_ff 384, ctx 256, RoPE (theta 10000), RMSNorm, SwiGLU, tied embeddings | **984,192 params** |
| **5. train** | next-token cross-entropy; AdamW lr **3e-3** cosine → 3e-4, 100-step warmup, wd 0.1 (2-D only), grad clip 1.0; batch **32 × 256 = 8192 tokens/step**, **3000 steps** = 24.6M tokens; seed 1337; eval every 250 steps × 20 batches | step 0 loss 6.96 (= ln 1024) → **val 1.4476 (ppl 4.25)** at step 2999; ~12.6 min on M1 Pro MPS |
| **6. save** | `weights/base.pt` = `{"model", "config", "step", "val_loss"}` | 3.9 MB fp32 |

**Sketch of the curve** (val loss, from the original run): 2.198 @ 250 → 1.917 @ 500 → 1.708 @ 1000 →
1.598 @ 1500 → 1.527 @ 2000 → 1.471 @ 2500 → **1.448 @ 2999** (ppl 4.25).
The first project run on TinyShakespeare (1.1 MB, 414k tokens) overfit — best val 3.56 @ step 500,
then 5.60 while train fell to 1.05 — which is why the corpus was switched to TinyStories.

## Reproduced on 2026-12-26

`python pretrain/train_base.py` (defaults, Apple M1 Pro MPS):
identical data counts (14,788 stories, 4,995,258 tokens, train 4,495,881 / val 499,377, 2.357 chars/token),
**3000 steps in 196 s**, val loss **1.4484 (ppl 4.26)** — the original run gave 1.4476, the 0.0008
difference is device/numeric nondeterminism (same seed, same batch stream).

## Tokenizer provenance (worth knowing)

The shipped `weights/tokenizer.json` (767 merges, vocab 1024) is **exactly the BPE trained on
TinyShakespeare** — the project's very first corpus (1.1 MB) — not a BPE retrained on TinyStories.
`pretrain/bpe_train.py` on the original TinyShakespeare corpus (`tinyshakespeare.txt`, not bundled in this repo) reproduces the shipped merges **exactly**
(`[' t', 'he', ' a', 'ou', ' s', ' m', ... ]`). It was then used consistently for everything:
encoding the TinyStories slice with it gives the 4,995,258 tokens / 2.357 chars/token recorded in the
original `meta.json`, and `base.pt`, `fc.pt` and the in-browser `docs/` weights were all tokenized
with it. So the pipeline is self-consistent; the merges were simply learned from a different (smaller)
text than the pretraining corpus.

The default of `train_base.py` therefore **reuses `weights/tokenizer.json`** so that a rebuilt
`base.pt` has ids compatible with every other checkpoint. `--retrain_tokenizer` instead trains a
fresh BPE on the TinyStories documents (767 merges like `' t', 'he', ' a', ' s', ' w', ' the', ...`);
those ids are *different* — use it only if you also retrain `fc.pt` on top of the new base.

## Files

```text
pretrain/bpe_train.py    byte-level BPE trainer from scratch (CLI: corpus -> tokenizer.json)
pretrain/train_base.py   download/slice TinyStories, encode+split, train 3000 steps, save weights/base.pt
pretrain/data/           gitignored download cache (tinystories.txt, 12 MB)
```

After this, `python train.py` (repo root) takes `weights/base.pt`, extends the vocab by 31 VM action
tokens (tied embeddings, new rows ~N(0,0.02), 988,160 params) and fine-tunes on the task families
(see `REPORT.md`).


## Large 10.5M preset (`--preset large`)

`train_base.py` also supports a larger architecture preset to recreate the 10.5M base checkpoint
(not committed to git to save ~42 MB; `weights_10m/fc.pt` is shipped directly):

```bash
# 10,492,160 params at vocab 1024 (d_model=256, 12 layers, 8 heads, d_ff=768), RoPE max_seq_len=1024:
python pretrain/train_base.py --preset large --max_seq_len 1024 --block 256 --batch 32 \
  --steps 4000 --lr 0.002 --min_lr 0.0002 --warmup 150 --eval_every 500 --device cpu \
  --out weights_10m/base.pt

# SFT into weights_10m/fc.pt (ctx 1024, vault + RAM/bitwise VM):
python train.py --base weights_10m/base.pt --prose-base weights_10m/base.pt \
  --out weights_10m/fc.pt --log weights_10m/train_log.json \
  --steps 6000 --batch 16 --lr 0.0007 --n_train 50000 --n_algos 12000 --n_vault 12000 \
  --n_ram 50000 --dyn_extra 12000 --n_prose 35000 --prose-cache weights_10m/prose_cache.pt --device cpu
```

Export the 10M model for the browser model switcher:

```bash
python scripts/export_web.py --weights weights_10m --suffix _10m   # docs/model_10m.json + docs/model_10m.bin
```
