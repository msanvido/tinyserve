# tinyllmvm

**A proof-of-concept LLM whose action tokens execute inline on a deterministic stack + RAM VM.**

**[▶ Live Chat](https://msanvido.github.io/tinyserve/chat.html)** ·
**[⏭ Token-by-Token Inspector](https://msanvido.github.io/tinyserve/)** ·
**[🧭 Embeddings](https://msanvido.github.io/tinyserve/embeddings.html)** — runs locally in your
browser in pure JS (`1.9 MB` fp16 for the 1M model, zero backend).

A tiny Llama-style transformer (**988K** or **10.5M** params) switches freely between English prose
and a **31-opcode** WebAssembly-flavoured stack & RAM ISA (`<exec> ... <end>`, vocab `1055`). Every
action token executes **the moment it is generated**, and observations (`=v;`, `=ERR:div0;`,
`=ERR:ovf;`, `=ERR:neg;`) are injected directly back into the KV cache so subsequent tokens
condition on what was just computed.

![tinyllmvm Decoder LLM + Inline VM architecture](assets/vm_architecture.svg)

*[Vector SVG](assets/vm_architecture.svg) · [2× PNG](assets/vm_architecture.png) ·
[Overview diagram](assets/architecture.svg)*

> **Scope:** `tinyllmvm` is a research/educational prototype — a narrow **format specialist**
> demonstrating the inline-VM runtime (exact arithmetic, observable faults, persistent locals/RAM,
> stack algorithms, and tool loops inside its trained prompt formats), not a general conversational
> LLM.

## Four Simple Ideas

1. **Mode-switched execution (`<exec> ... <end>`)**: Free English outside `<exec>`; static ISA
   grammar masking and inline VM execution inside `<exec>`. Top-level `<end>` returns to prose.
2. **Ephemeral `<exec>` context compaction**: On top-level `<end>`, the engine rewinds the KV cache
   to before `<exec>` and keeps **only** printed/fault observations (`=v;`, `=ERR:...;`), evicting
   transient opcodes and `<observe>` probes (e.g. `collatz: 13 =>` shrinks from 220 tokens to 43
   active positions) while locals and 256-word RAM persist across blocks. `train.py` aligns
   training to these post-compaction prefixes.
3. **Static grammar constraints + observable faults**: `valid_ids()` checks syntax, stack arity,
   and tool names purely statically (**0 speculative tool calls**) and lets runtime faults trap
   cleanly to `=ERR:div0;` / `=ERR:ovf;` / `=ERR:neg;` instead of masking them into wrong operators.
4. **Policy-only loss masking + generative prose replay**: `train.py` masks prompts and injected
   observations (`ignore_index = -100`) and mixes in stories sampled from `base.pt` so the model
   keeps English fluency and knows *when not to emit `<exec>`*.

## Two Shipped Models

Both checkpoints are included (no downloads needed), share the same **31-opcode VM** (`vocab 1055`,
`MAX_STACK=256`, `256`-word `i32` RAM), and are selectable in the browser **Model** dropdown:

| | **Tiny 1M** *(default)* | **Large 10.5M** |
|---|---|---|
| Checkpoint / Web export | `weights/fc.pt` · `docs/model.bin` (`1.9 MB`) | `weights_10m/fc.pt` · `docs/model_10m.bin` (`20 MB`) |
| Parameters | **988,160** | **10,500,096** |
| Shape (`layers / d_model / heads / d_ff`) | 4 / 128 / 4 / 384 | 12 / 256 / 8 / 768 |
| Context length (`max_seq_len`) | **256** | **1024** |
| Core ID (260 tasks, greedy) | **260/260 (100%)** | **260/260 (100%)** |
| RAM tasks — trained / held-out phrasings (500, strict) | **92.0%** / 48.2% | 89.6% / **62.0%** |
| 1k-context vault retrieval (60 tasks) | — *(ctx 256)* | **60/60 (100%)** |
| Public probes*: 4d add / 5d sub / BBH / BFCL | 48/50 · 40/50 · 67/100 · 16/30 | **50/50 · 44/50 · 77/100 · 30/30** |

*\*Public probes test unseen items from lm-eval arithmetic, BBH, and BFCL; matching synthetic prompt
formats were included in SFT (no training on any public dataset split). Full architecture, training
recipe, ablations, and model cards live in [`REPORT.md`](REPORT.md).*

Base pretraining (`weights/base.pt`, and reproducing the 10.5M base) is documented in
[`pretrain/README.md`](pretrain/README.md).

## Quickstart

```bash
pip install -r requirements.txt           # torch only
python demo.py                            # live token-by-token showcase
python -m tinyllmvm.cli "gcd: 89 55 =>"   # run any prompt (--stream, --inspect, --weights weights_10m)
python -m tinyllmvm.cli "ramset: 120 45 =>" --stream
python -m tinyllmvm.cli "<call:test>returns the test value</call> add 4 to the test value" --tool test=10

# Benchmarks & tests
python bench.py                           # ID + OOD + binary search + Iris + speed (--weights weights_10m --deep)
python scripts/eval_riddles.py            # 55 hand-written riddles + stress tests + 6 invariants
python scripts/eval_public.py             # public benchmark probes (lm-eval, BBH, BFCL, GSM8K, SVAMP)
python tests/test_quick.py                # 20 Python checks
python tests/test_vm_ext.py               # RAM/bitwise VM + multi-block Sieve + Py<->JS parity
node tests/test_js.mjs                    # 15 browser-engine JS checks
python tests/test_parity.py               # 23 exact PyTorch <-> JS transcript & compaction checks
```

## Live Examples

```text
# 1. Zero-shot dynamic external tool ('test' was NEVER seen in training)
$ python -m tinyllmvm.cli "<call:test>this function is called when a test value is requested</call> add 4 to the test value" --tool test=10
transcript  :  <exec><call>test<i32.const>4<i32.add><print>=14;<end> The answer is 14.
output      : [14]   trace=['<call:test>() -> 10', 'print 14']   success=True

# 2. Held-out compositional expression (pattern never seen in training)
$ python -m tinyllmvm.cli "expr: (12 + 34) * (20 - 8) =>"
transcript  : <exec><i32.const>12<i32.const>34<i32.add><i32.const>20<i32.const>8<i32.sub><i32.mul><print>=552;<end>
output      : [552]   success=True

# 3. Persistent 256-word RAM + bitwise ALU (<store>, <load>, <i32.or/and/xor/popcnt>)
$ python -m tinyllmvm.cli "ramset: 120 45 =>"
output      : [125]   # RAM[2..5] = [125 (OR), 40 (AND), 85 (XOR), 6 (popcnt)]

# 4. Causal observation-driven loop: binary search on a held-out secret (41)
$ python -m tinyllmvm.cli "search: 0..63 =>" --secret 41
context     : 'search: 0..63 =>=41;'  (active 17 pos, evicted 72 ISA/observe tok)
output      : [41]   success=True

# 5. Algorithmic length generalization: 9-step Fibonacci GCD (trained ONLY on <= 4 steps)
$ python -m tinyllmvm.cli "gcd: 89 55 =>"
context     : 'gcd: 89 55 =>=1;'  (active 16 pos, evicted 120 ISA/observe tok)
output      : [1]   success=True

# 6. Observable fault recovery (x^2 + 4 = 0) & free English staying in TEXT mode
$ python -m tinyllmvm.cli "quad: 1 0 4 =>"
transcript  : <exec>...<i32.sqrt>=ERR:neg;<end> No real roots.   (faults=['neg'])

$ python -m tinyllmvm.cli "the quick fox jumped over" --max_new 24
transcript  :  the tree. He was very happy to see the tree and the tree.   (0 <exec>)
```

## Instruction Set (31 action tokens, ids 1024..1054)

| Group | Tokens | Semantics |
|---|---|---|
| Mode switch | `<exec>`, `<end>` | Enter ISA mode; close `<if>` or exit `<exec>` back to text |
| Constants & stack | `<i32.const> <0..99999>`, `<i32.neg>`, `<i32.abs>`, `<dup>`, `<drop>`, `<swap>` | Push non-negative int (up to 5 digits), negate, abs, stack ops (capacity 256) |
| Exact `i32` ALU | `<i32.add>` `<i32.sub>` `<i32.mul>` `<i32.div>` `<i32.rem>` `<i32.sqrt>` `<i32.pow>` | Signed 32-bit math; traps cleanly to `=ERR:div0;` / `=ERR:ovf;` / `=ERR:neg;` |
| Bitwise ALU | `<i32.and>`, `<i32.or>`, `<i32.xor>`, `<i32.popcnt>` | Signed 32-bit bitwise ops + 32-bit popcount (`0..32`) |
| Comparisons | `<i32.eqz>`, `<i32.lt>` | Push `1` or `0` |
| Persistent state | `<local.get> <0..7>`, `<local.set> <0..7>`, `<ref> <0..7>`, `<load>`, `<store>` | 8 locals + 256-word `i32` RAM (both survive `<end>` compaction); `<ref>` peeks a local into context without touching the stack |
| Unified tools | `<call> <name>` | Calls built-ins (`double`, `inc`, `sq`, `mix`, `probe`) or any `tools={"name": fn}` (0- or 1-arg, prefix-trie masked) |
| Control flow | `<if>`, `<else>`, `<end>` | Structured conditionals (max depth `3`) |
| Observations | `<observe>`, `<print>` | `<observe>` injects ephemeral `=x;` (evicted on `<end>`); `<print>` appends to `output` and survives `<end>` |

## Interactive Web Demos (`docs/`)

All three pages are static HTML/JS with zero backend (serve locally via
`python3 -m http.server -d docs 8080`). Chat and Inspector run client-side JS inference on
exported fp16 weights (`docs/model.bin` and `docs/model_10m.bin`, exact PyTorch parity):

- **[Live Chat (`docs/chat.html`)](https://msanvido.github.io/tinyserve/chat.html)** — chat UI with
  collapsible Logic Head execution drawers, context compaction meter, custom `<call>` tool editor,
  and Tiny 1M / Large 10.5M switcher.
- **[Token Inspector (`docs/index.html`)](https://msanvido.github.io/tinyserve/)** — step
  token-by-token (`⏭ Step` or `N`), click any token to inspect stack/locals/top-5 probabilities,
  toggle static masking or compaction, and deep-link `?model=10m`.
- **[Embedding Viewer (`docs/embeddings.html`)](https://msanvido.github.io/tinyserve/embeddings.html)**
  — reads `embed_tokens` live from `docs/model.bin` / `docs/model_10m.bin`, computes 2D PCA in-browser,
  and supports instruction-token focus, search, and live cosine neighbors for both models.

## Repository Map

```text
tinyllmvm/
  model.py        Config + Llama-style Transformer (tiny 1M & large 10.5M presets)
  tokenizer.py    52-line byte-level BPE encode/decode
  isa.py          31-opcode stack & RAM VM, signed i32 Interpreter, static validator
  engine.py       Inline decode loop, KV-cache compaction, observation injection, stream()/generate()
  controllers.py  GreedyController and SamplingController
  tasks.py        13 core task families + OOD splits
  algos.py        4 stack algorithms (gcd, quad, sort3, collatz) + length-gen splits
  vault.py        1k-context vault retrieval task generator (make_vault_task)
  ramtasks.py     8 single-block RAM/bitwise VM task families
  cli.py          CLI (--stream, --inspect, --step, --temp, --secret, --tool, --weights)
train.py          Policy-masked SFT + base.pt prose replay + compaction alignment
demo.py           Live token-by-token CLI showcase
bench.py          Core ID, OOD, binary search, Iris, prose, speed, and --deep vault benchmark
scripts/          eval_riddles.py, eval_public.py, export_web.py, export_embeddings.py, plot_curves.py
pretrain/         TinyStories pretraining from scratch (bpe_train.py, train_base.py, README.md)
weights/          Tiny 1M checkpoint (fc.pt, base.pt, tokenizer.json, train_log.json)
weights_10m/      Large 10.5M checkpoint (fc.pt, tokenizer.json, train_log.json)
docs/             GitHub Pages static web app (chat.html, index.html, embeddings.html, tinyllmvm.js)
assets/           Architecture diagrams & loss SVGs
tests/            test_quick.py (20), test_vm_ext.py (6), test_js.mjs (15), test_parity.py (23)
Docs              README.md · REPORT.md · RELATED.md
```

MIT license.
