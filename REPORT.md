# tinyllmvm — Technical Report & Model Cards

*Architecture, 31-opcode VM specification, training recipe, model cards, evaluation, and ablations.*
*Repo: https://github.com/msanvido/tinyserve · Literature review: [`RELATED.md`](RELATED.md)*

## Abstract

We pair a compact Llama-style transformer (**988K** or **10.5M** parameters) with a **31-opcode**
WebAssembly-flavoured stack & RAM VM (`vocab = 1055`: 1024 byte-level BPE tokens + 31 action
tokens). A lightweight PyTorch and pure-JS **inference engine** (`tinyllmvm`) executes every action
token **the moment it is generated**, injecting observations (`=v;` or runtime faults `=ERR:div0;`
/ `=ERR:ovf;` / `=ERR:neg;`) directly back into the KV cache so subsequent tokens condition on what
was just computed.

Four principles drive the design:
1. **Mode-switched execution (`<exec> ... <end>`)**: free English outside `<exec>`, strictly
   grammar-constrained VM execution inside `<exec>`.
2. **Ephemeral `<exec>` context compaction**: on top-level `<end>`, transient ISA opcodes and
   internal `<observe>` values are evicted from the KV cache, leaving only `<print>` and fault
   observations (`=v;`, `=ERR:...;`) while persistent locals and 256-word RAM survive across blocks.
3. **Static grammar constraints + observable runtime faults**: `valid_ids()` checks syntax, stack
   arity, and dynamic `<call>` tool names purely statically (**0 speculative tool calls**) and
   intentionally allows runtime faults (`div0`, `ovf`, `neg`) to trap into `=ERR:...;` so the model
   reacts honestly instead of silently mutating operators.
4. **Policy-only loss masking + generative prose replay**: example-aligned batches with
   `ignore_index = -100` on prompts and injected observations, mixed with stories sampled from
   `base.pt` so the model preserves English fluency and learns *when not to emit `<exec>`*.

---

## 1. Architecture

![tinyllmvm Decoder LLM + Inline VM architecture](assets/vm_architecture.svg)

**Core thesis:** keep exact arithmetic, scratchpad state, and external tools *outside* the neural
weights in an inspectable discrete VM, and let a tiny transformer focus exclusively on **writing
programs, reading observations, and speaking**.

---

## 2. The 31-Opcode VM (`tinyllmvm/isa.py` & `docs/tinyllmvm.js`)

| Group | Tokens (ids 1024..1054) | Semantics |
|---|---|---|
| Mode switch | `<exec>`, `<end>` | Enter ISA mode; top-level `<end>` exits back to text (nested `<end>` closes `<if>`) |
| Constants & stack | `<i32.const> <0..99999>`, `<i32.neg>`, `<i32.abs>`, `<dup>`, `<drop>`, `<swap>` | Push non-negative decimal int (`0..99999`), negate, abs, duplicate, pop, or swap top two items |
| Exact `i32` ALU | `<i32.add>`, `<i32.sub>`, `<i32.mul>`, `<i32.div>`, `<i32.rem>`, `<i32.sqrt>`, `<i32.pow>` | Signed 32-bit `[-2^31, 2^31-1]`, exact truncating div/rem, `isqrt`, O(1)-guarded `pow`; traps `=ERR:div0;` / `=ERR:ovf;` / `=ERR:neg;` |
| Bitwise ALU | `<i32.and>`, `<i32.or>`, `<i32.xor>`, `<i32.popcnt>` | Signed two's-complement 32-bit bitwise ops + 32-bit popcount (`0..32`) |
| Comparisons | `<i32.eqz>`, `<i32.lt>` | Push `1` or `0` |
| Persistent state | `<local.get> <0..7>`, `<local.set> <0..7>`, `<ref> <0..7>`, `<load>`, `<store>` | 8 `i32` locals + 256-word `i32` RAM (`<load>`: `[addr] -> [ram[addr]]`; `<store>`: `[addr, val] -> []`, bounds-checked `0..255`). Both persist across `<exec>` blocks and `<end>` compaction. `<ref>` injects `=locals[idx];` into context directly (TEXT or EXEC, no stack touch) |
| Unified tools | `<call> <name>` | Invokes any registered tool (auto 0-arg or 1-arg; prefix-trie validated with 0 speculative calls). Built-ins (`double`, `inc`, `sq`, `mix`, `probe`) live in `DEFAULT_TOOLS`; custom tools are passed via `tools={...}` |
| Control flow | `<if>`, `<else>`, `<end>` | Structured conditionals (max nesting depth `3`, enforced even in skipped branches) |
| Observations | `<observe>`, `<print>` | `<observe>` pops `x` → ephemeral internal `=x;` (evicted on `<end>`, not in `output`); `<print>` pops `x` → user `output` and kept `=x;` |

Enforced runtime limits: `MAX_STACK=256`, `RAM_SIZE=256`, `N_LOCALS=8`, `MAX_CALLS=32`,
`MAX_STEPS=2048` (counted even in skipped branches), `MAX_DEPTH=3`, `MAX_DIGITS=5`.

### Key Runtime Design Lessons
1. **Static validation + observable faults**: Earlier prototypes cloned the interpreter and
   executed candidate tokens inside `valid_ids()`, causing speculative tool side effects and silent
   operator corruption (masking `<i32.div>` on `10 / 0` forced `<i32.lt>` → `output=[0]`). Keeping
   `valid_ids()` 100% static and trapping runtime faults to `=ERR:...;` solves both cleanly.
2. **RAM vs. context compaction**: RAM alone does *not* prevent context overflow if an entire
   algorithm runs inside one `<exec>` block (an un-chunked 64-cell Sieve emits 1,569 tokens before
   `<end>`). Splitting that program into 8 compacting `<exec>` stages keeps active context to **39
   positions** (`-1,569` evicted) while preserving all 64 RAM flags — **RAM holds mutable state;
   `<end>` compaction reclaims program text between stages.**
3. **Frozen ISA note**: Having locals + RAM + `<ref>` reflects the iterative PoC progression (a
   clean-slate redesign could collapse locals into RAM and keep `<ref>` inside `<exec>`). The ISA
   is intentionally frozen at 31 opcodes so Python, JS, grammar masks, and checkpoints stay simple
   and in exact parity.

---

## 3. Model Cards (Two Shipped Checkpoints)

Both models share the Llama-style decoder (`RoPE`, `RMSNorm`, `SwiGLU`, tied embeddings) and the
same byte-level BPE tokenizer (`weights/tokenizer.json`, 1024 text tokens, trained on
TinyShakespeare and used consistently across pretraining, SFT, and browser inference).

| Property | **Tiny 1M** (`weights/fc.pt`) | **Large 10.5M** (`weights_10m/fc.pt`) |
|---|---|---|
| Parameters | **988,160** (`3.96 MB` fp32 · `1.9 MB` fp16) | **10,500,096** (`42.0 MB` fp32 · `20.0 MB` fp16) |
| Shape (`layers / d_model / heads / d_ff`) | 4 / 128 / 4 / 384 | 12 / 256 / 8 / 768 |
| Context length (`max_seq_len`) | **256** | **1024** |
| Vocab | `1055` (`1024` BPE + `31` VM opcodes) | `1055` (`1024` BPE + `31` VM opcodes) |
| Base pretrain (TinyStories, vocab 1024) | 3k steps → val loss `1.448` (`weights/base.pt`) | 4k steps → val loss `1.287` (`pretrain/train_base.py --preset large`) |
| Final SFT log (`train_log.json`) | 10k steps, lr `8e-4`, `45k` RAM + `70k` core + `20k` algos + `35k` prose → val policy **`0.0028`**, prose `1.9036` | 6k steps, lr `7e-4`, `50k` RAM + `50k` core + `12k` algos + `12k` vault + `12k` `--dyn_extra` + `35k` prose → val policy **`0.0007`**, prose `1.7806` |
| Browser export | `docs/model.{bin,json}` | `docs/model_10m.{bin,json}` |

### Intended Use & Limitations
- **Research/educational PoC only** — narrow format specialist, not a general conversational LLM.
- **No ISA loop/jump opcodes**: multi-step loops either use autoregression via `<observe>` (`gcd`,
  `collatz`, `search`) or unroll steps in tokens (`ramtasks.py`). Unrolling decays as $p^T$ on long
  arbitrary lists, so short programs and retrieval-into-short-program tasks are where these models
  excel.
- Inherits TinyStories pretraining biases. Code is MIT (`LICENSE`); weights are released for
  research/educational use.

---

## 4. Training Data & Objective (`train.py`)

- **Core 13 families (`tinyllmvm/tasks.py`)**: `expr` (recursive depth 1–3 with 3 held-out combos:
  `mix(a)*b`, `sq(a-b)`, `(a+b)*(c-d)`), `div_err` (`div0`/`ovf`/`neg`), `sort2`, `clamp`, `iris`,
  `adapt`, `search` (16 held-out secrets `s % 4 == 1`), `word`, `verbal` (`("twice", "week")` held
  out), `chain_exec` (2 `<exec>` blocks sharing `locals[0]`), `imperative`, `dyn_tool` (`test`,
  `gizmo`, `zork`, `magic` held out), `peek` (`<ref>`).
- **Modular stack algorithms (`tinyllmvm/algos.py`)**: `gcd` (trained 1–4 steps; OOD tests 5–10
  step Fibonacci pairs), `quad` (incl. `=ERR:neg;` recovery), `sort3`, `collatz` (trained 1–8
  steps; OOD tests 9–10 steps).
- **RAM/bitwise tasks (`tinyllmvm/ramtasks.py`)**: 8 single-block families (`ramsum`, `ramrev`,
  `ramprefix`, `ramhist`, `ramsieve`, `ramset`, `ramrotate`, `ramdot`), 15–16 prompt phrasings per
  family with the last 1/3 strictly held out; full RAM contents verified via `expect_ram`.
- **Long-context vault retrieval (`tinyllmvm/vault.py`)**: buries `The vault combination is X.` at
  positions ~40–760 among distractor sentences so the 10.5M (`ctx 1024`) model copies `X` into
  `<exec>` arithmetic.
- **Objective**: example-aligned length-bucketed batches starting at position 0; cross-entropy with
  `ignore_index = -100` on prompts, padding, and injected observations; `expand_compacted_examples()`
  splits traces into post-compaction segments so inference KV eviction has zero train/test skew;
  zero-download generative prose replay sampled from `base.pt` prevents catastrophic forgetting.

![SFT training curves](assets/sft_loss.svg)

---

## 5. Evaluation

### 5.1 Tiny 1M vs Large 10.5M Side-by-Side

| Benchmark | Tiny 1M (`weights/`) | Large 10.5M (`weights_10m/`) |
|---|---:|---:|
| Core ID greedy (260 tasks, 13 families) | **260/260 (100%)** | **260/260 (100%)** |
| Core ID `temp=0.8` / `temp=1.5` constrained | 259/260 · 218/260 (0 err) | **260/260** · 232/260 (0 err) |
| Compositional OOD expressions (60) | **60/60** | 59/60 |
| Interactive binary search (16 held-out secrets) | **16/16** | **16/16** |
| Real Iris (150 flowers) · Prose retention (10) | **144/150 · 10/10** | **144/150 · 10/10** |
| RAM trained phrasings strict (500, output + RAM) | **460/500 (92.0%)** | 448/500 (89.6%) |
| RAM held-out phrasings strict (500, output + RAM) | 241/500 (48.2%) | **310/500 (62.0%)** |
| RAM held-out output-only (500) | 59.0% | **66.8%** |
| 1k-context vault retrieval (60 tasks, pos ≤256 / 256–450 / >450) | — *(ctx 256)* | **60/60 (20/20 each band)** |
| Cross-runtime parity (PyTorch fp32 ↔ JS fp16) | **23/23** + 3/3 `<ref>` | **29/29** (incl. 6 vault) + 3/3 `<ref>` |

### 5.2 Public Benchmark Probes (`python scripts/eval_public.py`)

**Methodology note:** these test **unseen items** from public test sets, with **matching synthetic
prompt formats included in SFT** (`word` uses lm-eval's Q/A layout and 4–5 digit operands; `expr`
includes BBH-shaped `multistep4`; `dyn_tool` includes BFCL-shaped compound tool names). No model
was trained on any split of these datasets.

| Public probe | Tiny 1M (`weights/`) | Large 10.5M (`weights_10m/`) |
|---|---:|---:|
| lm-eval `arithmetic` 2-digit `+`/`−`/`×` (`2da`/`2ds`/`2dm`) | **50/50 each** | **50/50 each** |
| lm-eval `arithmetic` 3-digit `+`/`−` (`3da`/`3ds`) | 49/50 · 50/50 | **50/50 · 50/50** |
| lm-eval `arithmetic` 4-digit `+`/`−` (`4da`/`4ds`) | 48/50 · 48/50 | **50/50 · 46/50** |
| lm-eval `arithmetic` 5-digit `−` (`5ds`) | 40/50 | **44/50** |
| BBH `multistep_arithmetic_two` (100) | 67/100 | **77/100** |
| BFCL v3 simple — correct tool named via `<call>` (30) | 16/30 *(tool replay diluted)* | **30/30 (100%)** |
| GSM8K (50) · SVAMP (50) *(free-form word problems)* | 0/50 · 0/50 | 2/50 · 1/50 *(unsolved)* |

Free-form math riddles (`python scripts/eval_riddles.py`) and GSM8K/SVAMP confirm the boundary:
exact inside trained formats, while open-domain word problems simply fall back to prose.

### 5.3 Controlled 3-Way Ablation (600 steps, ~65s CPU each, 8-family core suite)

![Controlled 3-way ablation](assets/ablation.svg)

| Setting | Val policy loss | In-Dist (80) | Word (10) | OOD Expr (30) | **OOD Search (16 held-out)** |
|---|---:|---:|---:|---:|---:|
| **`base.pt` + policy loss mask** | **0.0022** | **78/80 (97.5%)** | **10/10** | **27/30** | **13/16 (81.2%)** |
| `scratch` + policy loss mask | 0.0148 | 75/80 (93.8%) | 9/10 | 24/30 | **5/16 (31.2%)** |
| `base.pt` + unmasked stream | 0.0031 | 78/80 (97.5%) | 9/10 | 27/30 | **1/16 (6.2%)** |

1. **Policy-only loss masking is critical for interactive generalization**: without masking
   observations, gradients force the model to predict oracle responses, memorizing which secrets
   return `=1;` (`1/16` held-out vs. `13/16` masked).
2. **Pretraining (`base.pt`) gives a strong head start**: 6.7× lower policy loss and 2.6× higher
   held-out binary-search accuracy at 600 steps.

---

## 6. Reproducibility

```bash
pip install -r requirements.txt
python train.py --n_ram 45000 --steps 10000 --batch 24 --lr 8e-4   # train 1M VM checkpoint
python scripts/export_web.py                                        # export docs/model.{bin,json}
python scripts/export_embeddings.py                                 # export TSV/CSV/NPZ to out/embeddings/
python scripts/plot_curves.py                                       # regenerate assets/{sft_loss,ablation}.svg
python tests/test_quick.py && python tests/test_vm_ext.py           # Python & VM tests
node tests/test_js.mjs && python tests/test_parity.py               # JS & cross-runtime parity
python bench.py --weights weights_10m --deep                        # benchmark + 1k vault
```
