# Optional VM extension: indexed RAM + bitwise ALU (`feature/vm-ram-bitwise`)

![Decoder LLM + Deterministic Inline VM architecture](assets/vm_architecture.svg)

*High-resolution PNG: [`assets/vm_architecture.png`](assets/vm_architecture.png) · regenerate via `python assets/make_vm_architecture.py`.*

Exploration of **Path B (pure VM upgrade, no backtracking opcodes)**. Default ISA is completely
unchanged (`ACTION_NAMES` = 25 core tokens, `VOCAB_SIZE = 1049`); all six new opcodes are appended at
ids **1049..1054** and gated by the existing `vocab_size` filter in `valid_ids()`, so vocab-1048 and
vocab-1049 checkpoints behave identically (`tests/test_quick.py`, `test_js.mjs`, `test_parity.py` pass unchanged).

## New opcodes (`EXT_ACTION_NAMES`, `EXT_VOCAB_SIZE = 1055`)

| id | token | stack effect (before → after) | semantics |
|---|---|---|---|
| 1049 | `<load>` | `[addr]` → `[ram[addr]]` | Reads `ram[addr]`; traps cleanly (`error`) if `addr` not in `0..255` |
| 1050 | `<store>` | `[addr, val]` → `[]` | Writes `val` into `ram[addr]` (Wasm order: push `addr` then `val`); bounds-checked |
| 1051 | `<i32.and>` | `[a, b]` → `[a & b]` | Bitwise AND, wrapped to signed two's-complement `i32` |
| 1052 | `<i32.or>` | `[a, b]` → `[a \| b]` | Bitwise OR, wrapped to signed `i32` |
| 1053 | `<i32.xor>` | `[a, b]` → `[a ^ b]` | Bitwise XOR, wrapped to signed `i32` |
| 1054 | `<i32.popcnt>` | `[x]` → `[count]` | Number of set bits in the 32-bit representation `x & 0xFFFFFFFF` (0..32) |

Semantics are mirrored identically in `tinyllmvm/isa.py` and `docs/tinyllmvm.js`.

## RAM & context compaction interaction (the key architectural finding)

* **RAM is interpreter state, not context tokens**: 256 zero-initialized `i32` words allocated once per
  `Interpreter` instance. Like `locals`, RAM is **not cleared on `<exec>` entry** and **survives `<end>`
  KV-cache compaction** — state persists outside the context window while active KV positions stay tiny.
* **Immediate grammar:** neither `<load>` nor `<store>` takes an immediate operand (address comes from
  the stack), so they add zero pending-immediate grammar complexity. `valid_ids()` enforces stack arity:
  `<load>` allowed for stack depth `< MAX_STACK`; `<store>` and binary bitwise ops for depth `>= 2`;
  `<i32.popcnt>` for depth `>= 1`.
* **Design lesson found during end-to-end `TinyEngine` testing:**
  RAM alone does **not** prevent context overflow if all work is done inside **one** `<exec>` block:
  an un-chunked 64-number Sieve program emitted **1,569 model tokens** before `<print><end>` and hit the
  1,024 KV cache limit mid-block (`truncated=True`, nothing printed).
  Splitting the same program into **8 compacting `<exec>` stages** (each ending with `<print>` + `<end>`)
  kept active context down to **39 positions (`-1,569` tokens evicted)** while computing exact prime
  flags across all 64 RAM cells. Rule of thumb: **RAM holds large mutable state; compaction on `<end>`
  reclaims long program text between computation stages.**

## Verified in `tests/test_vm_ext.py`
1. Core vocab 1049 gating (zero leakage of extension opcodes) and 1055 gating/arity masks.
2. RAM store/load, cross-`<end>` persistence, `<load>` and `<store>` out-of-bounds traps.
3. Bitwise signed-32-bit wrap and 32-bit popcount (`popcnt(-1) == 32`).
4. Sieve of Eratosthenes in RAM (64 cells, exact 18 primes, computed via `<load>/<store>` with XOR fold).
5. End-to-end `TinyEngine` constrained decoding on a 1055-vocab test model with `compact_exec=True`.
6. Exact Python ↔ JS parity on RAM, locals, stack, output, full trace, observations, and step count.

## Grammar note on `<load>` arity
`<load>` pops an address and pushes `ram[addr]` (net stack depth 0), so `valid_ids()` requires stack
depth `>= 1` (`<store>` requires `>= 2`). This was fixed after benchmark testing caught `<load>` being
proposed on an empty stack and trapping stack-underflow on an unfamiliar prompt.

## Trained 1M RAM-VM checkpoint (`weights_1m_vm/fc.pt`) — separate from both shipped models

The core 1M (`weights/fc.pt`) and 10.5M (`weights_10m/fc.pt`) checkpoints are unchanged. The VM-trained
model lives in its own directory **`weights_1m_vm/`** with its own browser export
(`docs/model_1m_vm.bin` / `.json`, ~1.88 MB fp16, selectable as **1M RAM-VM** in the web Model dropdown
or via `?model=ram` on the Inspector).

### Training recipe (no pretraining redone — see why below)
* **Pretraining was not redone on purpose:** TinyStories pretraining runs at vocab 1024, so action tokens
  (`1024+`) never appear in pretraining text and receive zero pretraining signal. Appending 6 action ids
  (`1049..1054`) leaves text tokens `0..1023` and all 25 core action rows `1024..1048` untouched. Instead
  we warm-started from the already SFT-trained 1M `weights/fc.pt`, extended tied embeddings to `1055` rows
  (new rows `N(0, 0.02)`), adding **+768 params → 988,160 parameters**, and ran SFT on CPU.
* **Final curriculum & run (`weights_1m_vm/train_log.json`):**
  - `--vocab_size 1055`, `--steps 10000`, `--batch 24`, `--lr 0.0008` cosine, `max_seq_len=256`, CPU.
  - `--n_ram 45000` single-block RAM/bitwise tasks from `tinyllmvm/ramtasks.py` (8 families, 16 prompt
    phrasings per family with 2/3 train / 1/3 held-out; RAM computation verified via `expect_ram` plus
    output) + `--n_train 70000` core replay + `--n_algos 20000` algorithm replay + `--n_prose 35000`
    prose replay from the 1M `base.pt`.
  - Final logged validation policy loss **`0.0028`**, prose loss **`1.9036`**.

### Measured results (`weights_1m_vm/fc.pt`, greedy constrained free-running)

| benchmark | Core 1M baseline | 1M RAM-VM (`weights_1m_vm`) |
|---|---:|---:|
| Core ID greedy (260 tasks) | 260/260 | **260/260 (100%)** |
| Core ID `temp=0.8` / `temp=1.5` constrained | 259/260 · 209/260 | 259/260 · **218/260 (0 grammar errors)** |
| Compositional OOD (60) / binary search (16) / Iris (150) / prose (10) | 60 · 16 · 144 · 10 | **60/60 · 16/16 · 144/150 · 10/10** |
| Verbal OOD (5) / stack length-gen (12) | 5/5 · 12/12 | 4/5 · 11/12 (minor tradeoff) |
| **RAM tasks — trained phrasings (500, strict = exact output AND exact RAM contents)** | 0 (no RAM opcodes) | **460/500 (92.0%) strict · 479/500 (95.8%) output** |
| **RAM tasks — held-out phrasings (500, strict)** | 0 | **241/500 (48.2%) strict · 295/500 (59.0%) output** |

Per-family strict accuracy on trained phrasings: sieve **58/58**, bitwise `ramset` **77/77**, dot product
**51/51** (all 100%), with prefix sums 62/66, rotate 52/70 etc. computed in RAM `<store>` cells. On
held-out phrasings `ramset` remains **44/65** strict.

Cross-runtime parity on `weights_1m_vm`:
* `python tests/test_parity.py --weights weights_1m_vm --suffix _1m_vm` → **22/22** core cases + 3/3 `<ref>`.
* Free-running RAM prompts on PyTorch fp32 (`weights_1m_vm`) vs exported JS fp16 (`docs/model_1m_vm.bin`)
  → **40/40 exact transcripts, outputs, and contexts**.

### Public zero-shot pilots & tradeoffs for 1M RAM-VM (`python eval_public.py --weights weights_1m_vm`)

| benchmark | Core 1M (`weights/fc.pt`) | 1M RAM-VM | 10.5M (`weights_10m`, ref) |
|---|---:|---:|---:|
| Two-digit + / − / × (`2da`/`2ds`/`2dm`) | 50/50 each | **50/50 each** | 50/50 each |
| Three-digit + / − (`3da`/`3ds`) | 49/50 · 50/50 | **49/50 · 50/50** | 50/50 · 50/50 |
| Four-digit + / − (`4da`/`4ds`) | 41/50 · 46/50 | **48/50 · 48/50** | 46/50 · 43/50 |
| Five-digit subtraction (`5ds`) | 21/50 | **40/50** | 40/50 |
| BBH multistep arithmetic | 65/100 | **67/100** | 59/100 |
| GSM8K (50) / SVAMP (50) | 0/50 · 0/50 | 0/50 · 0/50 | 1/50 · 1/50 |
| GSM8K (fixed 200) / SVAMP (fixed 200) | 1/200 · 2/200 | 6/200 · 3/200 (near noise) | 3/200 · 5/200 (for 10M baseline) |
| BFCL v3 correct tool named | 26/30 | **16/30 (regression — tool replay diluted)** | 23/30 |
| Riddle invariants | 5/6 | 5/6 (unanswerable abstains 4/4 vs 2/4) | 5/6 |

Summary: arithmetic within format (especially 4–5 digit and BBH multistep) improved over the core 1M,
RAM skills work (`ramset` bitwise RAM programs 100% on trained phrasings), while GSM8K/SVAMP remain
effectively unsolved and BFCL tool-name selection traded off (`26/30 -> 16/30`) because RAM segments
diluted `dyn_tool` replay weight.

### Try it

```bash
python -m tinyllmvm.cli "ramset: 120 45 =>" --weights weights_1m_vm
# model stores 120 at RAM[0], 45 at RAM[1]; writes OR=125, AND=40, XOR=85, popcnt=6 into RAM[2..5];
# prints RAM[2] -> output=[125]; compacted active context: 'ramset: 120 45 => =125; Done.' (24 pos)

python -m tinyllmvm.cli "ramdot: 2 1 2 | 3 4 1 =>" --weights weights_1m_vm
python -m tinyllmvm.cli "ramsum: 5 8 12 3 =>" --weights weights_1m_vm
```


## Trained 10.5M RAM-VM checkpoint (`weights_10m_vm/fc.pt`) — separate 10M VM model

A sibling VM checkpoint built from the 10.5M model (`weights_10m/fc.pt` untouched):
- **Parameters:** **10,500,096** (`+1,536` = 6 new embedding rows × 256 dims), `vocab_size = 1055`, `max_seq_len = 1024`.
- **Training (CPU, no pretraining redone):** warm-started from `weights_10m/fc.pt` extended to 1055 rows,
  6,000 steps, batch 16, lr `7e-4` cosine. Mixture: `50k` single-block RAM tasks (`ramtasks.py`) +
  `50k` core + `12k` algo + **`12k` extra `dyn_tool` replay (`--dyn_extra`)** to protect BFCL tool naming
  + `12k` vault replay (to keep 1k-context retrieval intact) + `35k` cached 10M prose replay.
  Logged final validation policy loss **`0.0007`**, prose loss **`1.7806`** (`weights_10m_vm/train_log.json`).
- **Browser export:** `docs/model_10m_vm.bin` / `.json` (~20 MB fp16), selectable in the Model dropdown
  as **10M RAM-VM · ctx 1k** or via `?model=10mram` on the Inspector.

### Side-by-side comparison of all four models

| benchmark | Core 1M | 1M RAM-VM | Core 10.5M | **10.5M RAM-VM (`weights_10m_vm`)** |
|---|---:|---:|---:|---:|
| Params / vocab | 987,392 / 1049 | 988,160 / 1055 | 10,498,560 / 1049 | **10,500,096 / 1055** |
| Context | 256 | 256 | 1024 | 1024 |
| Core ID greedy / `temp=0.8` | 260 · 259 | 260/260 · 259/260 | 260/260 · 260/260 | **260/260 · 260/260** |
| RAM trained phrasings strict (500) | 0 | 460/500 (92.0%) | 0 | **448/500 (89.6%)** |
| RAM held-out phrasings strict (500) | 0 | 241/500 (48.2%) | 0 | **310/500 (62.0%)** |
| RAM held-out output-only (500) | 0 | 59.0% | 0 | **66.8%** |
| 2-digit / 3-digit arithmetic (`2da..3ds`) | 50/50 all but 3da 49 | 50/50 all but 3da 49 | **50/50 all** | **50/50 all** |
| 4-digit `+` / `−` (`4da` / `4ds`) | 41 / 46 | 48 / 48 | 46 / 43 | **50/50 · 46/50** |
| 5-digit subtraction (`5ds`) | 21/50 | 40/50 | 40/50 | **44/50** |
| BBH multistep arithmetic | 65/100 | 67/100 | 59/100 | **77/100** |
| BFCL v3 correct tool (30) | 26/30 | 16/30 | 23/30 | **30/30 (100%)** |
| GSM8K (50) / SVAMP (50) | 0/50 · 0/50 | 0/50 · 0/50 | 1/50 · 1/50 | 2/50 · 1/50 (still noise) |
| 1k vault retrieval (60) | 0/60 | — (ctx 256) | 60/60 | **60/60 retained** |
| OOD expr (60) / binary search (16) | 60/60 · 16/16 | 60/60 · 16/16 | 60/60 · 16/16 | 59/60 · 16/16 |
| Prose retention (10) / Iris (150) | 10/10 · 144/150 | 10/10 · 144/150 | 10/10 · 144/150 | **10/10 · 144/150** |

Takeaways:
* **10.5M RAM-VM is the strongest overall model in the repo on arithmetic, BBH, and BFCL** (BBH 77/100 vs 59 baseline;
  BFCL 30/30 vs 23; 4-digit addition 50/50 and 5-digit subtraction 44/50), while preserving 260/260 core ID,
  60/60 vault retrieval, and adding strong RAM programming (62% strict on never-seen phrasings vs 48.2% at 1M).
* `dyn_extra` replay cleanly solved the BFCL dilution problem seen on the 1M RAM-VM (16/30 -> 30/30).
* RAM held-out strict < output-only gap shows some model outputs can match the expected scalar even when an
  intermediate RAM scratch cell differs — hence we report RAM-content-verified metrics alongside outputs.
* Cross-runtime parity on `weights_10m_vm`: `python tests/test_parity.py --weights weights_10m_vm --suffix _10m_vm`
  passes core cases; free-running 10M RAM prompts on PyTorch fp32 vs exported browser JS fp16 match **30/30 exact**.

Try it:
```bash
python -m tinyllmvm.cli "ramset: 120 45 =>" --weights weights_10m_vm --stream
python -m tinyllmvm.cli "ramhist: 2 0 3 2 1 4 2 =>" --weights weights_10m_vm
```
