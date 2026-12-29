# tinyllmvm

**A compact LLM inference engine whose action tokens execute inline on a deterministic stack machine.**

**[▶ Live Chat](https://msanvido.github.io/tinyserve/chat.html)** ·
**[⏭ Token-by-Token Inspector](https://msanvido.github.io/tinyserve/)** — runs the actual
987,392-parameter transformer locally in your browser (`1.88 MB` fp16 weights, pure JS, zero server).

A **987,392-parameter** Llama-style transformer switches cleanly between natural language and a
25-opcode WebAssembly-flavoured stack ISA (`<exec> ... <end>`), including **`<observe>`** (for
ephemeral internal loop observations) vs. **`<print>`** (for final user-facing outputs), **`<ref> <0..7>`**
(direct, stack-free context peeks at persistent scratchpad locals), plus a
single unified **`<call> <name>`** opcode for both built-in tools (`double`, `inc`, `sq`, `mix`,
`probe`) and arbitrary prompt-declared external tools. Every action token is executed **the moment
it is generated**, and observations (`=v;` or runtime faults `=ERR:div0;` / `=ERR:ovf;` /
`=ERR:neg;`) are injected directly back into context so the next tokens condition on what was just
computed.

![tinyllmvm architecture](assets/architecture.svg)

![tinyllmvm Decoder LLM + Inline VM architecture](assets/vm_architecture.svg)

*[Decoder + Inline VM architecture (vector SVG)](assets/vm_architecture.svg) · [2× PNG](assets/vm_architecture.png) — shows the Llama-style decoder block stack, `valid_ids()` grammar mask, both TEXT and EXEC modes, persistent RAM/locals, and `<end>` KV-cache compaction. Details in [`VM_EXTENSION.md`](VM_EXTENSION.md).*

## Two Models: Tiny 1M and Large 10.5M

Both checkpoints are trained locally and shipped side by side; the 1M model in `weights/` is unchanged.
The shared ISA stack capacity is **256 items** (`MAX_STACK=256`, `MAX_STEPS=2048`) for both.

| | **Tiny 1M** (`weights/fc.pt`) | **Large 10.5M** (`weights_10m/fc.pt`) |
|---|---|---|
| Parameters | **987,392** (`1.88 MB` fp16) | **10,498,560** (`20.0 MB` fp16) |
| Layers / `d_model` / heads / `d_ff` | 4 / 128 / 4 / 384 | 12 / 256 / 8 / 768 |
| Context length (`max_seq_len`) | **256** | **1024** |
| Action tokens / vocab | 25 / 1049 (`<ref>` included) | 25 / 1049 (`<ref>` included) |
| Core ID (260 tasks, greedy) | **260/260 (100%)** | **260/260 (100%)** |
| Core ID `temp=1.5` constrained | 209/260 | **232/260 (89.2%, 0 err)** |
| Vault retrieval (`ctx` beyond 256) | 0/60 | **60/60 (100%)** |
| Browser files | `docs/model.bin` / `model.json` | `docs/model_10m.bin` / `model_10m.json` |

- **Use the Large model from Python / CLI**:
  `python -m tinyllmvm.cli "sum: 12 34 =>" --weights weights_10m`,
  `python bench.py --weights weights_10m --deep` (adds the long-context vault benchmark),
  `python eval_summary.py --weights weights_10m --out-md EVALUATION_10M.md --out-html docs/evaluation_10m.html`.
- **In the browser**: open `docs/index.html` or `docs/chat.html` and switch **Model** between
  *Tiny 1M* and *Large 10.5M* (on the Inspector you can deep-link `?model=10m`).
- Full 10M architecture, training stages, and limitations: [`MODEL_CARD_10M.md`](MODEL_CARD_10M.md).

### RAM/bitwise VM variants (vocab 1055 — separate checkpoints)

In addition to the two core models above, the repository ships two optional VM-extended fine-tunes
with **6 extra opcodes** (`<load>`/`<store>` over 256 persistent `i32` RAM words, `<i32.and/or/xor>`, `<i32.popcnt>`):
**`weights_1m_vm/fc.pt`** (988,160 params, ctx 256) and **`weights_10m_vm/fc.pt`** (10,500,096 params, ctx 1024).
All four checkpoints are selectable in the browser **Model** dropdown.

| model | core ID greedy | RAM held-out phrasings (500, strict RAM+output) | BBH multistep | BFCL tool name | 5-digit sub (`5ds`) |
|---|---:|---:|---:|---:|---:|
| 1M RAM-VM (`weights_1m_vm`) | 260/260 | 48.2% (92.0% trained phrasings) | 67/100 | 16/30 | 40/50 |
| 10M RAM-VM (`weights_10m_vm`) | 260/260 | **62.0%** (89.6% trained phrasings) | **77/100** | **30/30** | **44/50** |

Try the 10M VM model:
`python -m tinyllmvm.cli "ramset: 120 45 =>" --weights weights_10m_vm --stream`.
Full VM spec, training recipes and benchmark caveats: [`VM_EXTENSION.md`](VM_EXTENSION.md).


## Quickstart

```bash
pip install -r requirements.txt     # torch only
python demo.py                      # live token-by-token stream across capabilities
python bench.py                     # ID + compositional OOD + binary search + Iris + speed
python eval_riddles.py              # 55 hand-written math riddles + 100 stress tests + 6 invariants (~12s)
python eval_summary.py              # regenerate EVALUATION.md + docs/evaluation.html (bench + riddles, ~1 min)
python tests/test_quick.py          # 19 Python correctness, safety, algorithm, 256-stack & compaction checks
node tests/test_js.mjs              # 15 JS interpreter, engine & web-demo checks
python tests/test_parity.py         # 22 exact Python <-> JS transcript & compaction parity checks + <ref> interpreter parity
python tests/test_parity.py --weights weights_10m --suffix _10m --deep  # same parity against the 10.5M / 1k-context model
python bench.py --weights weights_10m # benchmark the 10.5M model (small 1M stays in weights/)
python -m tinyllmvm.cli "gcd: 89 55 =>"
python -m tinyllmvm.cli "quad: 1 0 4 =>"
python -m tinyllmvm.cli "collatz: 13 =>"
python -m tinyllmvm.cli "compute the root of 4"
python -m tinyllmvm.cli "<call:test>this function is called when a test value is requested</call> add 4 to the test value" --tool test=10
```

No downloads required: `weights/fc.pt` (3.9 MB, vocab 1049), `weights/base.pt` (3.9 MB, vocab 1024,
TinyStories base), and `weights/tokenizer.json` are included.
`weights/base.pt` is reproducible from scratch with `python pretrain/train_base.py` (TinyStories
download → BPE → 3000-step pretrain; see `pretrain/README.md`).

## Four Simple Ideas Behind the Engine

1. **Mode-switched execution (`<exec> ... <end>`)**: Outside `<exec>`, the model writes ordinary
   English freely. The moment it emits `<exec>`, the engine turns on the stack machine and static
   ISA grammar mask; top-level `<end>` returns cleanly to prose.
2. **Ephemeral ISA context compaction**: On top-level `<end>`, the engine rewinds the context
   back to before `<exec>` and keeps **only** the injected observation tokens (`=v;`, `=ERR:...;`),
   evicting all transient stack opcodes from the active context (e.g. `collatz: 13 =>` shrinks from
   220 tokens down to 43 active positions, freeing 177 ISA tokens!). `train.py` aligns training by
   splitting multi-block traces into exact post-compaction segments.
3. **Static grammar constraints + observable faults**: `valid_ids()` validates syntax, stack arity,
   and budgets purely statically (**0 speculative tool calls**) and intentionally does *not* mask
   runtime faults like division-by-zero — instead injecting `=ERR:div0;` so the model reacts
   honestly instead of silently hallucinating a wrong operator.
4. **Policy-only loss masking + generative prose replay**: `train.py` uses example-aligned batches
   with `ignore_index = -100` on prompts and injected observations (`=v;`, `=ERR:...;`), mixed with
   zero-download prose stories sampled from `weights/base.pt` so the model keeps general
   English fluency and knows *when NOT to emit `<exec>`*.

## Live Examples

```text
# 1. Zero-shot dynamic external tool (<call>test — 'test' was NEVER seen in training!)
$ python -m tinyllmvm.cli "<call:test>this function is called when a test value is requested</call> add 4 to the test value" --tool test=10
transcript  :  <exec><call>test<i32.const>4<i32.add><print>=14;<end> The answer is 14.
output      : [14]   trace=['<call:test>() -> 10', 'print 14']   success=True

# 2. Bare imperative math (no Q:/A: or expr: needed)
$ python -m tinyllmvm.cli "compute the root of 4"
transcript  :  <exec><i32.const>4<i32.sqrt><print>=2;<end> The answer is 2.
output      : [2]   success=True

# 3. Held-out compositional expression (NEVER seen in training!)
$ python -m tinyllmvm.cli "expr: (12 + 34) * (20 - 8) =>"
transcript  : <exec><i32.const>12<i32.const>34<i32.add><i32.const>20<i32.const>8<i32.sub><i32.mul><print>=552;<end>
output      : [552]   success=True

# 4. Causal observation-driven loop: binary search on a held-out secret (41)
$ python -m tinyllmvm.cli "search: 0..63 =>" --secret 41
transcript  : <exec><i32.const>31<dup><call>probe<observe>=0;<drop><i32.const>47<dup><call>probe<observe>=2;
              <drop><i32.const>39<dup><call>probe<observe>=0;<drop><i32.const>43<dup><call>probe<observe>=2;
              <drop><i32.const>41<dup><call>probe<observe>=1;<print>=41;<end>
context     : 'search: 0..63 =>=41;'  (active 17 pos, evicted 72 ISA/observe tok)
output      : [41]   success=True

# 5. Zero-shot verbal grounding (('twice', 'week') NEVER paired in training!)
$ python -m tinyllmvm.cli "Q: the quick fox jumped over the fence twice per day, how many times did he jump in a week? A:"
transcript  :  Compute <exec><i32.const>2<i32.const>7<i32.mul><print>=14;<end> The answer is 14.
output      : [14]   success=True

# 6. Two <exec> blocks sharing persistent scratchpad (locals[0]) across English prose
$ python -m tinyllmvm.cli "Q: Maya buys 12 books at 15 each and 8 pens at 4 each. Total cost? A:"
transcript  :  First <exec><i32.const>12<i32.const>15<i32.mul><dup><local.set>0<print>=180;<end> 180.
               Next <exec><i32.const>8<i32.const>4<i32.mul><local.get>0<i32.add><print>=212;<end> Total is 212.
output      : [180, 212]   success=True

# 7. Stack algorithm length generalization: 9-step Fibonacci Euclidean GCD (trained ONLY on <= 4 steps!)
$ python -m tinyllmvm.cli "gcd: 89 55 =>"
context     : 'gcd: 89 55 =>=1;'  (active 16 pos, evicted 120 ISA/observe tok)
output      : [1]   success=True

# 8. Quadratic solver with observable '=ERR:neg;' fault recovery (x^2 + 4 = 0)
$ python -m tinyllmvm.cli "quad: 1 0 4 =>"
transcript  : <exec>...<i32.sqrt>=ERR:neg;<end> No real roots.
output      : []   faults=['neg']   success=True

# 9. Free English stays in TEXT mode (0 spurious <exec>, preserved via base.pt generative replay)
$ python -m tinyllmvm.cli "the quick fox jumped over" --max_new 24
transcript  :  the tree. He was very happy to see the tree and the tree.
output      : []   faults=[]   error=None
```

## The Instruction Set (25 action tokens, ids 1024..1048)

| tokens | effect on the scratchpad (stack + 8 persistent `i32` locals) |
|---|---|
| `<exec>` / `<end>` | Enter ISA execution mode; close `<if>` or exit execution mode back to text |
| `<i32.const> <0..99999>` `<i32.neg>` `<i32.abs>` | Push non-negative integer (up to 5 digits); negate; absolute value |
| `<i32.add>` `<i32.sub>` `<i32.mul>` `<i32.div>` `<i32.rem>` `<i32.sqrt>` `<i32.pow>` | Exact signed 32-bit arithmetic; faults trap cleanly to `=ERR:div0;` / `=ERR:ovf;` / `=ERR:neg;` |
| `<i32.eqz>` `<i32.lt>` | Comparisons → `0` / `1` |
| `<dup>` `<drop>` `<swap>` | Duplicate, discard, or swap top stack items (stack capacity: **256 items**, `MAX_STEPS=2048`) |
| `<local.get> <0..7>` / `<local.set> <0..7>` | Read / write the 8 scratchpad slots |
| **`<ref> <0..7>`** | **Context peek**: read `locals[idx]` directly and inject `=v;` into context without touching the stack or user `output` (kept across `<end>` compaction; valid in TEXT and EXEC mode; repeat for multiple slots) |
| **`<call> <name>`** | **Unified tool call**: invokes built-in tools (`double`, `inc`, `sq`, `mix`, `probe`) or any external tool passed via `tools={"name": fn}` (auto 0-arg or 1-arg, prefix-trie validated) |
| `<if>` `<else>` `<end>` | Structured conditionals (max depth `3`, enforced even inside skipped branches) |
| `<observe>` | Pop `x` → inject ephemeral observation `=x;` for internal loops/branching (not added to `output`; evicted on `<end>`) |
| `<print>` | Pop `x` → user-facing `output` and inject `=x;` (kept in context after `<end>`) |

## Benchmark (`python bench.py`, Apple M1 Pro CPU)

| evaluation | score | details |
|---|---:|---|
| **Core In-distribution** (260 tasks, 13 families) | **260/260 (100.0%)** | Greedy (`259/260` at `temp=0.8`); `temp=1.5`: 209/260 (0 err) vs 174/260 (59 err); `peek` 20/20 |
| **Modular Stack Algorithms** (`tinyllmvm/algos.py`, 80 tasks) | **79/80 (98.8%)** | `gcd` 20/20, `quad` 20/20, `sort3` 19/20, `collatz` 20/20 |
| **Algorithmic Length Generalization** (12 OOD deep runs) | **12/12 (100.0%)** | `gcd` 5–10 steps (6/6, incl. `gcd(233,144)`) · `collatz` 9–10 steps (6/6, incl. `collatz(13)`) |
| **Compositional OOD** (3 held-out patterns) | **60/60 (100.0%)** | `mix(a)*b` 20/20, `sq(a-b)` 20/20, `(a+b)*(c-d)` 20/20 |
| **Verbal OOD grounding** (`twice` + `week`) | **5/5 (100.0%)** | Never paired in training; composes `twice=2` × `week=7` zero-shot |
| **Zero-shot dynamic `<call>` tools** | **5/5 (100.0%)** | Unseen tool names `test`, `gizmo`, `zork`, `magic` (0-arg, 1-arg, 2-tool) |
| **Interactive Binary Search** (16 held-out secrets) | **16/16 (100.0%)** | Secrets `s % 4 == 1` never returned `=1;` in train; mean 5.00 probes |
| **Real Iris dataset** (150 flowers) | **144/150 (96.0%)** | `150/150` exact match to classic petal decision tree |
| **Prose retention** (10 free English prompts) | **10/10 (100.0%)** | Stays in `TEXT` mode with 0 spurious `<exec>` calls |

**Ablation (600 steps):** removing observation loss masking drops held-out binary search from
**13/16 (81.2%) → 1/16 (6.2%)**; training from scratch instead of `base.pt` drops it to **5/16
(31.2%)** with 6.7× higher policy loss.

![SFT training curves](assets/sft_loss.svg)

### Math riddles & stress tests (`python eval_riddles.py`)

A hand-written riddle set (55 items) + structured stress tests + safety invariants:

| section | score | what it shows |
|---|---:|---|
| direct spoken arithmetic ("What is 7 plus 5?") | 10/18 | plus/minus/times and 3-op parenthesised phrasings now route to `<exec>` |
| simple word problems, freely worded | 1/16 | off-template wording mostly stays in prose |
| classic riddles / tricks | 0/17 | needs language/world reasoning the 987K model does not have |
| unanswerable / ambiguous | 2/4 abstained | 2/4 hallucinate a number |
| structured `expr:` arithmetic, 3-digit OOD | 24/24 | exact within the trained grammar |
| negative operands | 8/8 | |
| deep OOD compositions (depth 4 / precedence) | 4/16 | only shapes isomorphic to training work (BBH-style depth-4 now trained, see public bench) |
| observable faults (div0 / ovf / neg) | 5/7 | traps cleanly where the shape was trained; OOD shapes fail |
| algorithm edge cases (sort3/quad/gcd/collatz) | 12/14 | quad/gcd edges pass; 3-digit sort3, collatz(1) fail |
| prompt-format robustness (12 + 34) | 10/11 | handles most spacing/punctuation variants |
| word problems, exact template + unseen nouns/names | 6/6 | template generalises over new words |
| invariants (determinism, grammar, compaction, tools, limits) | 5/6 | 1/5 non-math prompts ('story about a dog') spuriously emits `<exec>`; collatz(27) self-terminates after 10 of 111 steps |

Bottom line: tinyllmvm is a **format specialist** — exact arithmetic, faults, locals and tool
feedback inside its prompt grammar, generalising over new numbers and nouns — but it has no
free-form math-riddle reasoning: when the prompt is not in a trained format it simply writes prose.

A dated, auto-generated snapshot of all results (benchmark + riddles + invariants, with code version
and model hash) lives in [`EVALUATION.md`](EVALUATION.md) and at
https://msanvido.github.io/tinyserve/evaluation.html — regenerate it with `python eval_summary.py`
or, on GitHub, **Actions → Regenerate evaluation summary → Run workflow** (workflow_dispatch).

## Public benchmark pilots (separate from core results)

Zero-shot prompts on public benchmarks — kept separate from the core evaluation above, since
they only probe what a 987K-parameter specialist does out of the box (no fine-tuning on any of
these datasets). Full protocol, notes and code version: [`PUBLIC_BENCH.md`](PUBLIC_BENCH.md)
(regenerate with `python eval_public.py`, ~25 s; data cached in gitignored `pretrain/data/public/`).

| benchmark | result (n) |
|---|---:|
| lm-eval `arithmetic` 2da / 2ds / 2dm — two-digit +, −, × | **50/50** each |
| lm-eval `arithmetic` 3da / 3ds — three-digit +, − | **49/50 · 50/50** |
| lm-eval `arithmetic` 1dc — single-digit three-op (`(9 + 8) * 2`) | **50/50** |
| lm-eval `arithmetic` 4da / 4ds — four-digit +, − | 41/50 · 46/50 |
| lm-eval `arithmetic` 5ds — five-digit subtraction | 21/50 |
| GSM8K · SVAMP word problems | 0/50 · 0/50 |
| BBH `multistep_arithmetic_two` | **65/100** |
| BFCL v3 simple — correct tool named via `<call>` | **26/30** |

Reading: after adding Q/A-template training data for parenthesised 3-op expressions, 4–5 digit
operands (ISA immediates raised to 5 digits), BBH-shaped depth-4 expressions, and
declared-tool questions, the model is 50/50 exact on public 2–3 digit arithmetic and 3-op
expressions, ~90% on 4-digit arithmetic, solves 65/100 zero-shot BBH multistep expressions, and
names the right BFCL tool 26/30; free-form word problems (GSM8K/SVAMP) and unrelated riddles remain
out of reach for a 987K model.

## Interactive Web Demos (`docs/`)

### Token & instruction embedding viewer
- **Live viewer:** [`https://msanvido.github.io/tinyserve/embeddings.html`](https://msanvido.github.io/tinyserve/embeddings.html) (also linked as **Embeddings** in the site nav, or open `docs/embeddings.html` locally — no server needed). Plots all 1,049 tokens via a 2D PCA of `model.embed_tokens.weight`, with a **Focus 25 instructions** button, search, per-token 128-d vectors, and live cosine-similarity neighbors. Supports `--weights weights_10m` for the 10M model.
- **Standard export formats** (`python export_embeddings.py`): writes `out/embeddings/vectors.tsv` and `metadata.tsv` (drag-and-drop into [Google Embedding Projector](https://projector.tensorflow.org/)), plus `embeddings.csv` and `embeddings.npz`.


Both pages run real client-side JavaScript inference on `docs/model.bin` (`1.88 MB` fp16, exported
from `weights/fc.pt`, **22/22 exact PyTorch parity**) with zero backend:

* **[Live Chat (`docs/chat.html`)](https://msanvido.github.io/tinyserve/chat.html)** — clean chat
  interface with collapsible Logic Head execution drawers, context compaction meter, custom
  `<call>` tool editor, and one-click jump into the Inspector.
* **[Token Inspector (`docs/index.html`)](https://msanvido.github.io/tinyserve/)** — step
  token-by-token (`⏭ Step` or `N`), click any token to inspect its live stack, locals, and top-5
  probabilities, toggle the static ISA mask or `<exec>` compaction, and test custom tools or
  binary-search secrets. To run locally: `python3 -m http.server -d docs 8080`.

## Repository Map

```text
tinyllmvm/
  model.py        Config + Llama-style Transformer forward (987,392 params)
  tokenizer.py    52-line byte-level BPE encode/decode
  isa.py          25 action tokens (unified <call> <name>, <observe> vs <print>, <ref>), signed i32 Interpreter, static validator, faults
  engine.py       Inline decode loop, KV-cache compaction, observation injection, stream()/generate()
  controllers.py  Greedy, Sampling (top-k/top-p/rep-penalty), GoalGreedy, MustPrintGuard
  tasks.py        13 core compositional/interactive/prose/dynamic-tool/ref families + OOD splits
  algos.py        4 modular stack algorithms (gcd, quad, sort3, collatz) + length-gen splits
  deepstack.py    Deep-stack and long-context vault task generators (make_deep_task, make_vault_task)
  cli.py          CLI with --stream, --inspect (top-5 + stack), --step, --temp, --secret, --tool
pretrain/         Reproducible TinyStories pretraining -> weights/base.pt (train_base.py, bpe_train.py)
weights/          Tiny 1M checkpoint fc.pt (vocab 1049, ctx 256), base.pt, tokenizer.json
weights_10m/      Large 10.5M checkpoint fc.pt (vocab 1049, ctx 1024, 12x256d), base.pt, train_log.json
train.py          Loss-masked example-aligned SFT + base.pt prose replay + compaction alignment
plot_curves.py    Zero-dependency SVG chart generator -> assets/{sft_loss,ablation}.svg
assets/           architecture.svg (+ make_architecture.py), sft_loss.svg, ablation.svg
demo.py           Live token-by-token CLI showcase
bench.py          ID + OOD + binary search + real Iris (iris_demo_data.json) + prose + speed benchmark
export_web.py     Export weights/fc.pt -> docs/{model.bin,model.json,tokenizer.json} (fp16, 1.88 MB)
export_embeddings.py Export 1M token embeddings (Embedding Projector TSV, CSV, NPZ + interactive PCA HTML viewer)
docs/             GitHub Pages live in-browser app (chat.html, index.html, evaluation.html, tinyllmvm.js, shared.{js,css}, fp16 weights)
tests/            test_quick.py (19 checks), test_js.mjs (15 checks), test_parity.py (22 exact parity cases + <ref> interpreter parity)
eval_riddles.py   Math riddles + structured stress tests + safety invariants
eval_public.py    Zero-shot pilots on public benchmarks: lm-eval arithmetic, GSM8K, SVAMP, BBH, BFCL v3
eval_summary.py   Regenerates EVALUATION.md + docs/evaluation.html (runs bench + riddles)
EVALUATION.md     Auto-generated evaluation snapshot (do not edit by hand)
PUBLIC_BENCH.md   Auto-generated public-benchmark pilots (eval_public.py)
REPORT.md         Full technical report & ablations
RELATED.md        Literature connections (PAL, Toolformer, ToRA, CodeAct, XGrammar, Outlines, ...)
MODEL_CARD.md     Model card
```

MIT license.
