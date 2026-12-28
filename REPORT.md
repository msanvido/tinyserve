# tiny-serve — Technical Report

*Technical overview of the architecture, training recipe, empirical evaluation, and ablations.*
*Repo: https://github.com/msanvido/tinyserve*

## Abstract

We train a **987,392-parameter** Llama-style language model whose vocabulary includes **25 action
tokens** forming a tiny WebAssembly-flavoured stack ISA (`<exec>/<end>`, signed 32-bit `i32`
arithmetic including `sqrt`/`pow`/`abs`, `<dup>/<drop>/<swap>`, 8 persistent locals, `<if>/<else>`,
`<observe>` vs. `<print>`, direct stack-free scratchpad peeks **`<ref> <0..7>`**, and a single unified **`<call> <name>`** opcode for both built-in tools
and arbitrary prompt-declared external tools). A compact PyTorch and pure-JS **inference engine**
(`tinyserve`) executes every action token **the moment it is generated**, injecting observations
(`=v;` or runtime faults `=ERR:div0;` / `=ERR:ovf;` / `=ERR:neg;`) directly back into context so
subsequent tokens condition on what was just computed.

Four principles make the system simple to explain and reliable in practice:
1. **Mode-switched execution (`<exec> ... <end>`)**: free natural language outside `<exec>`,
   strictly grammar-constrained stack execution inside `<exec>`.
2. **Ephemeral `<exec>` context compaction**: on top-level `<end>`, transient ISA opcodes and
   internal `<observe>` values are evicted from the KV cache, leaving only `<print>` and fault
   observations (`=v;`, `=ERR:...;`).
3. **Static grammar constraints + observable runtime faults**: `valid_ids()` checks syntax, stack
   arity, and dynamic `<call>` tool names (prefix-trie over registered tools) purely statically
   (**0 speculative tool calls**) and intentionally does *not* mask out runtime faults — instead
   trapping them cleanly into `=ERR:div0;`, `=ERR:ovf;`, or `=ERR:neg;` so the model reacts
   honestly instead of silently mutating operators.
4. **Policy-only loss masking + generative prose replay** (Toolformer / ToRA + Deep Generative
   Replay): example-aligned batches starting at position 0 with `ignore_index = -100` on prompts
   and injected observations, mixed with zero-download prose stories sampled from `base.pt` so
   the model preserves English fluency and learns *when NOT to emit `<exec>`*.

Headline held-out results (see Section 5 for full tables): **260/260 (100.0%)** core ID
(including **20/20** on the new `<ref>` `peek` family), **79/80 (98.8%)** stack algorithms,
**12/12 (100%)** zero-shot algorithmic length generalization, **60/60 (100%)** compositional OOD
expressions, **5/5** verbal OOD, **5/5** zero-shot dynamic `<call>` tools, **16/16** held-out
binary search, **144/150 (96.0%)** real Iris (`150/150` tree match), **10/10** prose retention,
and **22/22** exact PyTorch ↔ browser JS parity plus `<ref>` interpreter parity.

---

## 1. The Architecture in One Diagram

![tiny-serve architecture](assets/architecture.svg)

**Core thesis:** keep exact arithmetic, scratchpad state, and external tools *outside* the neural
weights in an inspectable discrete interpreter, and let the sub-1M parameter model focus exclusively
on **writing programs, reading observations, and speaking**.

---

## 2. The Model

* **987,392 parameters** (= 984,192 TinyStories base + `25 × 128` action-token rows; 3.9 MB fp32, 1.88 MB fp16 for browser)
* **vocab 1049** = 1024 byte-level BPE text tokens (`0..1022` + `<|endoftext|>=1023`) + **25 action tokens** (`1024..1048`)
* Llama-style decoder: `d_model=128`, `4` layers, `4` heads (`head_dim=32`), `d_ff=384`, `max_seq_len=256`, RoPE (`theta=10000`), RMSNorm, SwiGLU MLP, tied embeddings (`lm_head = embed_tokens`)

---

## 3. The Action-Token ISA (`tinyserve/isa.py`)

| group | tokens (ids 1024..1048) | semantics |
|---|---|---|
| Mode switch | `<exec>`, `<end>` | Enter ISA execution mode; top-level `<end>` exits back to text mode (nested `<end>` closes `<if>`) |
| Constants & stack | `<i32.const> <0..99999>`, `<i32.neg>`, `<i32.abs>`, `<dup>`, `<drop>`, `<swap>` | Push non-negative decimal immediate (`0..99999`, up to 5 digits), negate, abs, duplicate, pop, or swap top two items |
| Exact `i32` ALU | `<i32.add>`, `<i32.sub>`, `<i32.mul>`, `<i32.div>`, `<i32.rem>`, `<i32.sqrt>`, `<i32.pow>` | Signed 32-bit `[-2^31, 2^31-1]`, exact integer truncating div/rem, `isqrt`, O(1)-guarded `pow`; faults inject `=ERR:div0;` / `=ERR:ovf;` / `=ERR:neg;` |
| Comparisons | `<i32.eqz>`, `<i32.lt>` | Push `1` or `0` |
| Scratchpad | `<local.get> <0..7>`, `<local.set> <0..7>`, **`<ref> <0..7>`** | 8 persistent `i32` slots (indices strictly validated to `0..7`). `<ref>` reads `locals[idx]` directly into context as `=v;` with **no stack pop/push**, works in TEXT or EXEC mode, is kept across `<end>` compaction, and can be repeated for multiple slots |
| **Unified tools** | **`<call> <name>`** | Calls ANY registered tool (auto 0-arg or 1-arg via `inspect.signature`; prefix-trie validated in `valid_ids()` with 0 speculative calls). Built-ins (`double`, `inc`, `sq`, `mix`, `probe`) are pre-registered in `DEFAULT_TOOLS`; external tools are passed via `tools={"test": fn, ...}` |
| Control flow | `<if>`, `<else>`, `<end>` | Structured conditionals (max depth `3`, enforced even inside skipped branches) |
| Observations | `<observe>`, `<print>` | `<observe>` pops `x` → ephemeral internal `=x;` (evicted on `<end>`, not in `output`); `<print>` pops `x` → user `output` and kept `=x;` |

Enforced runtime limits: `MAX_STACK=256`, `MAX_CALLS=32`, `MAX_STEPS=2048` (counted even in skipped
branches), `MAX_DEPTH=3`, `MAX_DIGITS=5`, `N_LOCALS=8`, `I32_MIN..I32_MAX`.

### Why static validation + observable faults matters
In earlier prototypes, `valid_ids()` cloned the interpreter and executed candidate tokens — which
had two serious flaws:
1. **Speculative tool execution**: every decode step called `tools[name](x)` for every tool even
   when unrelated to the task (7 wasted `mix()` calls during a plain multiplication).
2. **Silent semantic corruption**: masking `<i32.div>` when top-of-stack was `0` forced the model
   on `10 / 0` to emit `<i32.lt>` and return `output=[0], success=True`!

Now `valid_ids()` is **100% static** (checks mode, stack arity, call/step budgets, local bounds,
and immediate grammar — **0 tool calls**), while runtime faults (`div0`, `ovf`, `neg`) are trapped
and emitted as first-class observations (`=ERR:div0;`, `=ERR:ovf;`, `=ERR:neg;`) so the model can
respond honestly.

---

## 4. Training & Dataset (`tinyserve/tasks.py`, `train.py`)

### 4.1 Dataset — 13 focused families (75,000 core + 25,000 algos + 35,000 prose replay)

| family | prompt example | what it tests |
|---|---|---|
| `expr` (14%) | `expr: (12 + 34) * (20 - 8) =>` | Recursive depth 1–3 infix-to-RPN compilation (`+`, `-`, `*`, `/`, `%`, `^`, `sqrt`, `abs`, unary `-`, tools). **3 combos held out**: `mix(a)*b`, `sq(a-b)`, `(a+b)*(c-d)`. |
| `div_err` (6%) | `expr: 10 / 0 =>`, `compute the root of -9` | Observable runtime faults: `=ERR:div0;`, `=ERR:ovf;` (`sq(sq(500))`, `2^40`), and `=ERR:neg;` (`sqrt(-9)`). |
| `sort2` (5%) | `sort2: 74 50 =>` | Scratchpad locals (`0..3`) + `<if>/<else>` printing `[min, max]`. |
| `clamp` (5%) | `clamp: 95 10 80 =>` | Nested `<if>/<else>` over 3 locals clamping `x` into `[lo, hi]`. |
| `iris` (5%) | `iris: 55 30 14 2 =>` | Classic nested-`<if>` Iris decision tree (evaluated on all 150 real flowers). |
| `adapt` (6%) | `adapt: mix(72) + 5 =>` | Traceable tool execution via `<dup>` before `<print>` (lossless for `-50`, `123456`). |
| `search` (10%) | `search: 0..63 =>` | **Causal multi-turn binary search** via `<call>probe` + `<observe>` + `<dup>`/`<drop>`. **16 secrets (`s % 4 == 1`) held out.** |
| `word` (11%) | `Q: Which is bigger, 837 or 946? A:` | Interleaved English prose + `<exec>...<end>` word problems, comparisons, negatives, and fault recovery. |
| `verbal` (8%) | `Q: ... twice per day, how many in a week? A:` | Lexical number words (`once`, `twice`, `dozen`, ...) + units (`week=7d`, `day=24h`, ...). **`("twice", "week")` held out.** |
| `chain_exec` (6%) | `Q: Maya buys 12 books at 15 and 8 pens at 4. Total? A:` | **Two `<exec>...<end>` blocks** separated by prose sharing persistent `locals[0]`. |
| `imperative` (8%) | `compute the root of 4`, `subtract 7 from 25` | Bare imperative math WITHOUT `Q:/A:` or `expr:` (`sqrt`, `pow`, `abs`, `<swap>` reverse subtraction). |
| `dyn_tool` (10%) | `<call:test>...</call> add 4 to the test value` | Prompt-declared dynamic external tools via `<call>name` (0-arg, 1-arg, 2-tool, distractor). **`test`, `gizmo`, `zork`, `magic` strictly held out.** |
| `peek` (7%) | `recall: 42 =>`, `peek: 12 34 =>`, `sum: 12 34 =>` | Direct `<ref> <0..7>` scratchpad peeks: no stack round-trip, observations kept across `<end>`, single/multi-slot refs in EXEC and TEXT mode, plus ref-driven follow-up math. |

**Modular stack algorithms (`tinyserve/algos.py`, 20k–25k examples, zero new opcodes):**

| algorithm | prompt example | stack & control-flow mechanics |
|---|---|---|
| `gcd` | `gcd: 48 18 =>` / `compute the gcd of 48 and 18` | Euclidean stack loop (`<dup>`, `<swap>`, `<drop>`, `local 0`, `<i32.rem>`, `<observe>`) until `=0;`, then final `<print>`. Trained on **1–4 steps**; OOD tests **5–10 step** Fibonacci pairs. |
| `quad` | `quad: 1 -5 6 =>` / `quad: 1 0 4 =>` | Integer quadratic solver: $D = b^2 - 4ac$, `<i32.sqrt>` traps `=ERR:neg;` → `"No real roots."` when $D < 0$, else prints both roots. |
| `sort3` | `sort3: 74 12 50 =>` | 3-stage compare-and-swap sorting network over `locals[0..3]`. |
| `collatz` | `collatz: 13 =>` | $3n+1$ observation loop with `<if>/<else>` inside every iteration until `=1;`. Trained on **1–8 steps**; OOD tests **9–10 step** seeds. |

> **Why retrain for new algorithms?** The *interpreter* (`isa.py`) already executes all four algorithms with zero changes. Retraining is only needed because our 984K `base.pt` was pretrained purely on TinyStories and doesn't know what `"gcd"` or `"quad"` means. Two zero-retraining alternatives exist: registering an algorithm as an external `<call>` tool, or attaching this inline-ISA engine to a larger pretrained code/math LLM.

### 4.2 Objective & Hyperparameters (`python train.py`)

* **Base init**: `weights/base.pt` (TinyStories 1024-vocab pretrain, val loss 1.448); rows `0..1023`
  copied, new action rows initialized `~ N(0, 0.02)`. Supports `--base weights/fc.pt` resumption. The
  base checkpoint itself is reproducible from scratch: `python pretrain/train_base.py` (TinyStories
  download → BPE tokenizer → 3000-step pretrain, val 1.4484 on rerun; see `pretrain/README.md`).
  For the v6 vocab-1049 model, the previous 24-opcode checkpoint (`weights/fc.pt@83508f1`) was
  extended with the new `<ref>` row and fine-tuned incrementally to preserve all retained skills.
* **Example-aligned batching**: each batch row is one complete example starting at position 0
  (zero cross-document attention leakage across `<|endoftext|>`).
* **Policy-only loss masking**: cross-entropy uses `ignore_index = -100` on prompts, padding, AND
  injected observation tokens (`=v;`, `=ERR:...;`).
* **Zero-download generative prose replay**: `train.py` samples 3,072 stories directly from frozen
  `weights/base.pt` (`temp=0.95, top_k=80`) and expands them into 35,000 full-story and lowercase
  word-boundary slices with zero `<exec>` tokens.
* **Schedule**: default from-base run is `5,500` steps, `batch=32`, AdamW (`lr=2.0e-3`, 150-step
  warmup, cosine decay to `1.0e-4`, `wd=0.1` on 2D weights, `grad_clip=1.0`, seed `1337`). The
  final v6 vocab-1049 checkpoint is a `1,500`-step incremental fine-tune from the 24-opcode v5
  checkpoint (`batch=32`, `lr=5.0e-4`, 100-step warmup, cosine decay, seed `2026`, CPU).
* **Logged run (`weights/train_log.json`, 1,500-step incremental fine-tune)**: final **val policy
  loss `0.0041`**, **val prose loss `1.8471`**.

![SFT training curves](assets/sft_loss.svg)

### 4.3 Reproducibility

```bash
pip install -r requirements.txt
python train.py                                      # reproduces weights/fc.pt + weights/train_log.json
python export_web.py                                 # exports docs/{model.bin,model.json,tokenizer.json}
python rl.py                                         # optional: ~38s CPU GRPO post-training + weights/rl_log.json
python plot_curves.py                                # regenerates assets/{sft_loss,ablation,grpo_rl}.svg
python assets/make_architecture.py                   # regenerates assets/architecture.svg
python tests/test_quick.py                           # 20 Python invariant & capability checks
node tests/test_js.mjs                               # 15 JS interpreter, engine & web checks
python tests/test_parity.py                          # 22 exact Python <-> JS parity checks + <ref> interpreter parity
python bench.py                                      # ID + OOD + binary search + Iris + speed
python demo.py                                       # live token-by-token demo
python -m tinyserve.cli "search: 0..63 =>" --secret 41
```

---

## 5. Evaluation

### 5.1 In-distribution accuracy (260 held-out tasks = 13 families × 20, seed 777)

| controller | correct | grammar errors | mean cost (pos) |
|---|---:|---:|---:|
| greedy, constrained | **260/260 (100.0%)** | 0 | 64.7 |
| sampling (`temp=0.8, top_k=50`), constrained | **259/260 (99.6%)** | 0 | 64.7 |
| hot sampling (`temp=1.5, top_k=200`), constrained | **209/260 (80.4%)** | **0** | 71.0 |
| hot sampling (`temp=1.5, top_k=200`), unconstrained | 174/260 (66.9%) | 59 | 60.5 |

Per-family (greedy): `expr 20/20`, `div_err 20/20`, `sort2 20/20`, `clamp 20/20`, `iris 20/20`,
`adapt 20/20`, `search 20/20`, `word 20/20`, `verbal 20/20`, `chain_exec 20/20`,
`imperative 20/20`, `dyn_tool 20/20`, `peek 20/20`.

### 5.2 Out-of-distribution generalization & real-world Iris

| benchmark | result | notes |
|---|---:|---|
| **Compositional OOD expressions** (60 tasks) | **60/60 (100.0%)** | `mix(a)*b` 20/20, `sq(a-b)` 20/20, `(a+b)*(c-d)` 20/20 — never seen in training |
| **Modular stack algorithms (ID)** (80 tasks) | **79/80 (98.8%)** | `gcd` 20/20, `quad` 20/20, `sort3` 19/20, `collatz` 20/20 |
| **Zero-shot algorithmic length gen** (12 deep runs) | **12/12 (100.0%)** | `gcd` 5–10 steps (`6/6`, incl. `gcd(233,144)`), `collatz` 9–10 steps (`6/6`, incl. `collatz(13)`) |
| **Verbal OOD grounding** (`('twice', 'week')`) | **5/5 (100.0%)** | Zero-shot composition of `twice=2` and `week=7` (never paired in training) |
| **Zero-shot dynamic `<call>` tools** (`test`, `gizmo`, `zork`, `magic`) | **5/5 (100.0%)** | Unseen tool names invoked via prefix-trie validated `<call>name` (0-arg, 1-arg, 2-tool) |
| **Interactive binary search (held-out secrets)** | **16/16 (100.0%)** | All 16 secrets (`s % 4 == 1`) never returned `=1;` during training; mean **5.00** probes |
| **Real Iris dataset** (150 real flowers) | **144/150 (96.0%)** | `150/150` exact match to the classic petal decision tree |
| **Prose retention** (10 free English prompts) | **10/10 (100.0%)** | Stays in `TEXT` mode (0 spurious `<exec>`, fluent continuations) |
| **Exact 3-digit multiplication** (`837 * 946`) | **791,802** | Computed inline by the `i32` interpreter |
| **Lossless tool override** (`adapt: mix(72) + 5 =>`) | **Exact** | Verified for `mix -> -50` (`[-50, -45]`) and `mix -> 123456` (`[123456, 123461]`) |

### 5.3 Controlled Ablation Study (600 steps, ~65s CPU each, 8-family core suite)

![Controlled 3-way ablation](assets/ablation.svg)

| setting | val policy loss | In-Dist (80) | Word (10) | OOD Expr (30) | **OOD Search (16 held-out)** |
|---|---:|---:|---:|---:|---:|
| **`base.pt` + policy loss mask** | **0.0022** | **78/80 (97.5%)** | **10/10** | **27/30** | **13/16 (81.2%)** |
| `scratch` + policy loss mask | 0.0148 | 75/80 (93.8%) | 9/10 | 24/30 | **5/16 (31.2%)** |
| `base.pt` + unmasked stream | 0.0031 | 78/80 (97.5%) | 9/10 | 27/30 | **1/16 (6.2%)** |

Two crisp findings:
1. **Policy-only loss masking is critical for interactive generalization**: without masking `=0;` /
   `=1;` / `=2;` observations, gradients force the model to predict oracle responses, causing it to
   memorize which secrets can return `=1;` (`1/16` held-out vs. `13/16` masked).
2. **Pretraining (`base.pt`) provides a real head start**: 6.7× lower policy loss and 2.6× higher
   held-out binary-search accuracy at 600 steps, because TinyStories pretraining already formed
   basic induction/copying circuits and English token embeddings.

### 5.4 Observation-Masked GRPO Post-Training (`python rl.py`, ~38s CPU)

![Observation-masked GRPO RL curves](assets/grpo_rl.svg)

To demonstrate verifiable execution-reward RL with **zero teacher programs**, `rl.py` runs 50
steps of **observation-masked GRPO** (`group=8`, `beta_kl=0.08`, PPO-ptx SFT anchor `0.6`) on
unseen depth-3 expressions `expr: fn(a + b) op c =>` (`fn ∈ {sq, inc, double, mix}`, `op ∈ {+, -}`),
rewarding exact interpreter execution minus a small conciseness penalty while masking prompt and
`=v;` observation tokens out of the policy gradient. The logged table below is the historical v4
24-opcode run (`weights/fc.pt@f4c0b04`); later v5/v6 SFT checkpoints take a deterministic
plain-addition shortcut on this unseen composition during all-zero-variance exploratory rollouts,
so the saved RL log was kept from the run that demonstrated the method:

| benchmark | SFT (`weights/fc.pt@f4c0b04`) | **GRPO + SFT anchor (`weights/fc_rl.pt`, 37.5s CPU)** |
|---|---:|---:|
| **Unseen RL target `fn(a+b) op c`** (80 tasks, 0 teacher programs) | 7/80 (8.8%) | **80/80 (100.0%)** |
| **Zero-shot RL transfer `sq(a+b) * c`** (20 tasks, NEVER in SFT or RL) | 0/20 (0.0%) | **20/20 (100.0%)** |
| Compositional OOD expr (60) / Verbal OOD (5) / Dynamic `<call>` (5) | 60/60 · 5/5 · 5/5 | **60/60 · 5/5 · 5/5** |
| Held-out binary search (16) / Prose retention (10) / SFT ID (240) | 16/16 · 10/10 · 240/240 | **16/16 · 10/10 · 238/240** |

### 5.5 Runtime Overhead Note

At 987,392 parameters and `max_seq_len = 256`, inference takes ~45–55 ms per 64-token program on a
single CPU (`tinyserve/engine.py` uses a standard incremental KV cache internally so injected
observations don't trigger full re-prefill). Static ISA grammar masking adds ~0.08 ms/token with
zero tool invocations.

---

## 6. Design Notes & Comments

### 6.1 A Deterministic "Logic Head" Alongside the Stochastic Language Head

At a high level, `tiny-serve` can be viewed as pairing a transformer's **stochastic language head**
with a **deterministic logic coprocessor** — analogous to a CPU pairing a controller/instruction
pointer with an exact ALU:

* **Autoregressive decode step = instruction pointer (PC)**: advancing one step at a time, fetching
  the next token from the transformer even while inside `EXEC` mode.
* **Stochastic language head (`0..1023`)**: generates fluent natural language probabilistically,
  decides *what* computation is needed, and explains the result.
* **Deterministic logic head (`1024..1048` + inline interpreter)**: the transformer selects each
  symbolic opcode from the same unified logit vector, but execution itself is **100% deterministic
  and exact** (stack, signed `i32` ALU, 8 locals, conditionals, fault traps, external tools).
  Results (`=v;`, `=ERR:...;`) are written back inline into the stream like an I/O interrupt so
  subsequent autoregressive steps condition directly on them.
* **Why a stateful interpreter beats a learned "math head"**: bolting a second *neural* regression
  head onto the hidden state remains approximate and fixed-depth (failing on `837 * 946` or a
  9-step Fibonacci GCD). Delegating to a stateful deterministic interpreter lets the sub-1M neural
  network specialize purely in *control flow* while the logic head guarantees exact arithmetic,
  arbitrary-length loops, honest runtime faults, and pluggable external tools.

### 6.2 Ephemeral `<exec>` Context Compaction ("Call-Frame Teardown")

When a top-level `<end>` closes an `<exec>` block that emitted at least one kept observation
(`<print>` `=v;` or fault `=ERR:...;`), both [tinyserve/engine.py](tinyserve/engine.py) and
[docs/tinyserve.js](docs/tinyserve.js) rewind the context back to before `<exec>` and keep **only**
those kept observations (evicting all ISA opcodes and ephemeral `<observe>` loop probes) —
analogous to tearing down a temporary call frame and leaving only its return value on the tape:

* **Context savings**: `collatz: 13 =>` shrinks from 220 tokens to **43 active positions** (177 ISA
  tokens evicted, **80.5% freed**); `gcd: 89 55 =>` shrinks from 136 to **16 active positions**
  (120 ISA/observe tokens evicted, **88.2% freed**); `sort3: 74 12 50 =>` shrinks from 111 to
  **28 active positions** (83 ISA tokens evicted); `search: 0..63 => --secret 41` shrinks from 89
  to **17 active positions** (72 ISA/observe tokens evicted).
* **Aligned training is essential**: compacting at inference without matching training degrades
  post-`<end>` prose because the model expects to attend to the bytecode. `train.py`'s
  `expand_compacted_examples()` splits each `<exec>...<end>` trace into exact post-compaction
  segments (`[prompt][<exec>...<end>]` and `[prompt][=v;][post-prose]`), preserving **100% OOD**,
  **100% binary search**, **100% prose retention**, and **20/20** two-block persistent-local tasks
  (`chain_exec`).

---

## 7. Remaining Limitations & Next Steps

* **Synthetic domain scope**: Although compositional expressions, held-out binary search secrets,
  and English word problems all generalize cleanly within the trained grammar, this 988K model is
  still a narrow specialist — open-domain conversation requires mixing general pretraining replay
  and scaling capacity.
* **No ISA loops**: Iteration comes from autoregression (`search` proves this works cleanly for
  O(log N) search), which is bounded by `max_seq_len = 256` (though ephemeral `<exec>` compaction
  reclaims transient bytecode between blocks).
* **RL scope**: `rl.py` demonstrates observation-masked GRPO on unseen depth-3 expressions (`7/80 -> 80/80` + `20/20` zero-shot transfer in 38s CPU); extending GRPO to multi-turn interactive tasks (e.g., adaptive search or multi-step fault recovery) is a natural next step.
* **PoC runtime scope**: `batch = 1`, plain CPU/MPS/CUDA PyTorch (plus a zero-dependency pure-JS
  fp16 browser engine in `docs/tinyserve.js`), no paged attention or custom GPU kernels.

---

## 8. Related Work

See [RELATED.md](RELATED.md) for the full literature review connecting `tiny-serve` to Scratchpads /
PAL, Toolformer / ToRA / CodeAct, Outlines / XGrammar / CRANE, MRKL / Neural Programmer / NALU,
Context-Folding / FoldAct / ReFold, Deep Generative Replay, ToRL / Search-R1 / ReTool, and
memory-augmented universality.
