# Model Card — `tiny-serve` Large (`weights_10m/fc.pt`)

The **10.5M-parameter, 1k-context** sibling of the original 1M model (`weights/fc.pt`). Both checkpoints
are trained locally and shipped side by side in this repository.

## Architecture

- **Parameters**: **10,498,560** (with vocab 1049; base pretrain has 10,492,160 params at vocab 1024).
- **Shape**: Llama-style decoder (`d_model=256`, `n_layers=12`, `n_heads=8`, `d_ff=768`, RoPE,
  RMSNorm, SwiGLU, tied embeddings), `max_seq_len=1024`.
- **Vocabulary**: 1024 byte-level BPE text tokens (same `tokenizer.json` as the 1M model) plus **25 action
  tokens** (`1024..1048`) — identical ISA semantics to the small model, including `<observe>`, `<print>`,
  `<call>` and `<ref>`.
- **Stack & runtime limits**: `MAX_STACK = 256` (vs 16 in earlier revisions), `MAX_STEPS = 2048`,
  `MAX_CALLS = 32`, `MAX_DEPTH = 3` nested `<if>`, 8 persistent `i32` locals. Both limits live in the
  shared interpreter (`tinyserve/isa.py` and `docs/tinyserve.js`).

## Training

1. **TinyStories pretraining** (`weights_10m/base.pt`):
   `pretrain/train_base.py --preset large --max_seq_len 1024 --block 256` on CPU — 4,000-step cosine
   schedule (lr `2e-3 → 2e-4`), batch 32 × block 256. Saved best-val checkpoint at **step 3000**,
   **val loss `1.2868`** (perplexity 3.62), compared with `1.448` for the 1M TinyStories base.
2. **Supervised fine-tuning** (`weights_10m/fc.pt`):
   `train.py` on CPU (`batch=32`, cosine LR `2e-3`, 5,000 steps, `max_seq_len=1024`) from
   `weights_10m/base.pt`, using the core 13 task families (`75,000`), modular stack algorithms
   (`25,000`), deep/long-context tasks, and `35,000` generative prose replay examples sampled from
   `weights_10m/base.pt` (policy-only loss masking and compaction-aligned `expand_compacted_examples`).
   Final validation policy loss **`0.0009`**, prose loss **`1.7165`** (`weights_10m/train_log.json`).

## Training stage 3 — Long-context vault replay fine-tune

The initial 5,000-step SFT produced a model with **260/260** core ID accuracy but weak free-form
long-list copying (see Limitations). From a backup of that exact checkpoint we ran a **2,200-step**
replay fine-tune on CPU (`batch=12`, lr `4e-4` cosine, `max_seq_len=1024`) with:
- `55,000` long-context vault retrieval examples (`make_vault_task`, secret token positions ~40–760),
- `50,000` core task replay examples + `12,000` stack-algorithm replay examples,
- `35,000` cached prose replay examples from the 10M base.

Logged in `weights_10m/train_log_vault.json` (initial 5,000-step SFT log kept in
`weights_10m/train_log.json`): final validation policy loss **`0.0010`**, prose loss **`1.7535`**.

## Evaluation (`weights_10m/fc.pt`)

Snapshots: [`EVALUATION_10M.md`](EVALUATION_10M.md) (generated via `eval_summary.py --weights
weights_10m`), [`PUBLIC_BENCH_10M.md`](PUBLIC_BENCH_10M.md), and full benchmark + deep output below.

### Core benchmark (`python bench.py --weights weights_10m`)

| benchmark | Large 10.5M | Tiny 1M (`weights/fc.pt`) |
|---|---:|---:|
| Core ID greedy (260 tasks, 13 families) | **260/260 (100.0%)** | **260/260 (100.0%)** |
| Core ID `temp=0.8` constrained | 258/260 (99.2%) | 259/260 (99.6%) |
| Core ID `temp=1.5` constrained (grammar errors) | **232/260 (89.2%, 0 err)** | 209/260 (80.4%, 0 err) |
| Core ID `temp=1.5` unconstrained (grammar errors) | **199/260 (76.5%, 42 err)** | 174/260 (66.9%, 59 err) |
| Compositional OOD expressions (60) | **60/60** | **60/60** |
| Verbal OOD (`twice` + `week`, 5) / dynamic `<call>` (5) | **5/5 · 5/5** | **5/5 · 5/5** |
| Stack algorithms ID (80) / length-gen (12) | 79/80 · 11/12 | 79/80 · 12/12 |
| Held-out binary search (16) | **16/16** | **16/16** |
| Real Iris (150) / prose retention (10) | **144/150 · 10/10** | **144/150 · 10/10** |

### Long-context vault retrieval (`python bench.py --weights weights_10m --deep`)

Each prompt buries `The vault combination is X` among ~150–800 tokens of numeric distractor sentences
and ends with `Q: What is the vault combination plus b? A:`. The model emits a short `<exec>` program
computing `X + b` (`X` copied from the long context).

| band by token position of secret `X` | Large 10.5M (ctx 1024) | Tiny 1M (ctx 256) |
|---|---:|---:|
| Position ≤256 (57..256) | **20/20** | 0/20 |
| Position 256–450 (257..450) | **20/20** | 0/20 |
| Position >450 (472..685) | **20/20** | 0/20 |
| **Total (60 prompts)** | **60/60 (100%)** | **0/60** |

Notes on interpretation:
- The 1M model fails partly from **context truncation** — `engine.py` slices prompts to `max_seq_len=256`
  before prefill, so secrets past token 256 are physically never fed into its KV cache — and partly from
  unfamiliarity with narrative-prefixed prompts (it also scores 0/30 on short vault prompts whose whole
  prompt is ≤245 tokens). The 10M model was specifically trained on this task format; the 1M model was not.
- **Cross-runtime parity**: on `weights_10m`, `tests/test_parity.py --weights weights_10m --suffix _10m --deep`
  passes **28/28** exact Python(fp32) ↔ JS(fp16) cases (22 core/CLI + 6 vault, with active context positions
  up to **705 tokens**) plus **3/3** `<ref>` interpreter parity. `MODEL_SUFFIX=_10m node tests/test_js.mjs`
  passes **15/15** JS checks against `docs/model_10m.bin`.
- The shared ISA stack capacity is **256** (`MAX_STACK=256`), verified by interpreter tests that push 256
  items, fold them in 512 instructions, and verify `valid_ids()` masks pushes at depth 256.

## Limitations

- **Long free-generation copying**: although the interpreter stack now holds 256 items, prompting the
  model to copy 40–100 arbitrary random integers from a long prompt and emit an exact count of matching
  `<i32.add>` tokens remains unreliable (~15–20% on early `sumlist` probes). At per-token accuracy `p`,
  whole-trace exact success scales as `p^T`; short programs and retrieval-into-short-program tasks are
  where this model family excels.
- Stack capacity (`MAX_STACK=256`) is a runtime limit shared by both checkpoints; it does not by itself
  guarantee that a small transformer will spontaneously emit a 200-item stack program.

## Intended use

Research and educational proof of concept for dual-size inline action-token execution, long-context
retrieval into short deterministic programs, and deep stack-machine execution. Like the 1M model, it is
a narrow format specialist rather than a general conversational LLM.
