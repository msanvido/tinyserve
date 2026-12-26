# tiny-serve

**A ~550-line LLM inference engine whose tokens execute inline on a scratchpad.**

**[▶ Live Chat Studio](https://msanvido.github.io/tinyserve/chat.html)** ·
**[⏭ Token-by-Token Inspector](https://msanvido.github.io/tinyserve/)** — runs the actual
987,776-parameter transformer locally in your browser (`1.88 MB` fp16 weights, pure JS, zero server).

A **987,904-parameter** Llama-style transformer switches cleanly between natural language and a
29-opcode WebAssembly-flavoured stack ISA (`<exec> ... <end>`), including **`<observe>`** (for
ephemeral internal loop observations) vs. **`<print>`** (for final user-facing outputs), plus a
generic **`<call> <name>`** opcode for calling arbitrary prompt-declared external tools. Every
action token is executed **the moment it is generated**, and observations (`=v;` or runtime faults
`=ERR:div0;` / `=ERR:ovf;` / `=ERR:neg;`) are injected directly back into the context so the next
tokens condition on what was just computed.

![tiny-serve architecture](assets/architecture.svg)

## Quickstart

```bash
pip install -r requirements.txt     # torch only
python demo.py                      # live token-by-token stream across 6 capabilities
python bench.py                     # ID + compositional OOD + binary search + Iris + speed
python eval_riddles.py              # 55 hand-written math riddles + 100 stress tests + 6 invariants (~12s)
python eval_summary.py              # regenerate EVALUATION.md + docs/evaluation.html (bench + riddles, ~1 min)
python tests/test_quick.py          # 18 Python correctness, safety, algorithm & compaction checks
node tests/test_js.mjs              # 13 JS interpreter, engine & web-demo checks
python tests/test_parity.py         # 22 exact Python <-> JS transcript & compaction parity checks
python rl.py                        # observation-masked GRPO RL (~38s CPU, 7/80 -> 80/80, 0 teacher programs)
python -m tinyserve.cli "gcd: 89 55 =>"
python -m tinyserve.cli "quad: 1 0 4 =>"
python -m tinyserve.cli "collatz: 13 =>"
python -m tinyserve.cli "compute the root of 4"
python -m tinyserve.cli "<call:test>this function is called when a test value is requested</call>ad 4 to the test value" --tool test=10
```

No downloads required: `weights/fc.pt` (3.9 MB, vocab 1053), `weights/base.pt` (3.9 MB, vocab 1024,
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
$ python -m tinyserve.cli "<call:test>this function is called when a test value is requested</call>ad 4 to the test value" --tool test=10
transcript  :  <exec><call>test<i32.const>4<i32.add><print>=14;<end> The answer is 14.
output      : [14]   trace=['<call:test>() -> 10', 'print 14']   success=True

# 2. Bare imperative math (no Q:/A: or expr: needed)
$ python -m tinyserve.cli "compute the root of 4"
transcript  :  <exec><i32.const>4<i32.sqrt><print>=2;<end> The answer is 2.
output      : [2]   success=True

# 3. Held-out compositional expression (NEVER seen in training!)
$ python -m tinyserve.cli "expr: (12 + 34) * (20 - 8) =>"
transcript  : <exec><i32.const>12<i32.const>34<i32.add><i32.const>20<i32.const>8<i32.sub><i32.mul><print>=552;<end>
output      : [552]   success=True

# 4. Causal observation-driven loop: binary search on a held-out secret (41)
$ python -m tinyserve.cli "search: 0..63 =>" --secret 41
transcript  : <exec><i32.const>31<dup><call:probe><observe>=0;<drop><i32.const>47<dup><call:probe><observe>=2;
              <drop><i32.const>39<dup><call:probe><observe>=0;<drop><i32.const>43<dup><call:probe><observe>=2;
              <drop><i32.const>41<dup><call:probe><observe>=1;<print>=41;<end>
context     : 'search: 0..63 =>=41;'  (active 17 pos, evicted 52 ISA/observe tok)
output      : [41]   success=True

# 5. Zero-shot verbal grounding (('twice', 'week') NEVER paired in training!)
$ python -m tinyserve.cli "Q: the quick fox jumped over twice per day, how many times did he jump in a week? A:"
transcript  :  Compute <exec><i32.const>2<i32.const>7<i32.mul><print>=14;<end> The answer is 14.
output      : [14]   success=True

# 6. Two <exec> blocks sharing persistent scratchpad (locals[0]) across English prose
$ python -m tinyserve.cli "Q: Maya buys 12 books at 15 each and 8 pens at 4 each. Total cost? A:"
transcript  :  First <exec><i32.const>12<i32.const>15<i32.mul><dup><local.set>0<print>=180;<end> 180.
               Next <exec><i32.const>8<i32.const>4<i32.mul><local.get>0<i32.add><print>=212;<end> Total is 212.
output      : [180, 212]   success=True

# 7. Stack algorithm length generalization: 9-step Fibonacci Euclidean GCD (trained ONLY on <= 4 steps!)
$ python -m tinyserve.cli "gcd: 89 55 =>"
context     : 'gcd: 89 55 =>=1;'  (active 16 pos, evicted 120 ISA/observe tok)
output      : [1]   success=True

# 8. Quadratic solver with observable '=ERR:neg;' fault recovery (x^2 + 4 = 0)
$ python -m tinyserve.cli "quad: 1 0 4 =>"
transcript  : <exec>...<i32.sqrt>=ERR:neg;<end> No real roots.
output      : []   faults=['neg']   success=True

# 9. Free English stays in TEXT mode (0 spurious <exec>, preserved via base.pt generative replay)
$ python -m tinyserve.cli "the quick fox jumped over" --max_new 24
transcript  :  the tree. He was very happy to see the tree and the tree.
output      : []   faults=[]   error=None
```

## The Instruction Set (29 action tokens, ids 1024..1052)

| tokens | effect on the scratchpad (stack + 8 persistent `i32` locals) |
|---|---|
| `<exec>` / `<end>` | Enter ISA execution mode; close `<if>` or exit execution mode back to text |
| `<i32.const> <0..99999>` `<i32.neg>` `<i32.abs>` | Push non-negative integer (up to 5 digits); negate; absolute value |
| `<i32.add>` `<i32.sub>` `<i32.mul>` `<i32.div>` `<i32.rem>` `<i32.sqrt>` `<i32.pow>` | Exact signed 32-bit arithmetic; faults trap cleanly to `=ERR:div0;` / `=ERR:ovf;` / `=ERR:neg;` |
| `<i32.eqz>` `<i32.lt>` | Comparisons → `0` / `1` |
| `<dup>` `<drop>` `<swap>` | Duplicate, discard, or swap top stack items |
| `<local.get> <0..7>` / `<local.set> <0..7>` | Read / write the 8 scratchpad slots |
| `<call:double>` `<call:inc>` `<call:sq>` `<call:mix>` `<call:probe>` | Built-in 1-arg tools |
| **`<call> <name>`** | **Dynamic external tool call**: invokes any tool passed via `tools={"name": fn}` (auto 0-arg or 1-arg, prefix-trie validated) |
| `<if>` `<else>` `<end>` | Structured conditionals (max depth `3`, enforced even inside skipped branches) |
| `<observe>` | Pop `x` → inject ephemeral observation `=x;` for internal loops/branching (not added to `output`; evicted on `<end>`) |
| `<print>` | Pop `x` → user-facing `output` and inject `=x;` (kept in context after `<end>`) |

## Benchmark (`python bench.py`, Apple M1 Pro CPU)

| evaluation | score | details |
|---|---:|---|
| **Core In-distribution** (240 tasks, 12 families) | **240/240 (100.0%)** | Greedy (`239/240` at `temp=0.8`); `temp=1.5`: 205/240 (0 err) vs 187/240 (31 err) |
| **Modular Stack Algorithms** (`tinyserve/algos.py`, 80 tasks) | **80/80 (100.0%)** | `gcd` 20/20, `quad` 20/20, `sort3` 20/20, `collatz` 20/20 |
| **Algorithmic Length Generalization** (12 OOD deep runs) | **12/12 (100.0%)** | `gcd` 5–10 steps (6/6, incl. `gcd(233,144)`) · `collatz` 9–10 steps (6/6, incl. `collatz(13)`) |
| **Compositional OOD** (3 held-out patterns) | **60/60 (100.0%)** | `mix(a)*b` 20/20, `sq(a-b)` 20/20, `(a+b)*(c-d)` 20/20 |
| **Verbal OOD grounding** (`twice` + `week`) | **5/5 (100.0%)** | Never paired in training; composes `twice=2` × `week=7` zero-shot |
| **Zero-shot dynamic `<call>` tools** | **5/5 (100.0%)** | Unseen tool names `test`, `gizmo`, `zork`, `magic` (0-arg, 1-arg, 2-tool) |
| **Interactive Binary Search** (16 held-out secrets) | **16/16 (100.0%)** | Secrets `s % 4 == 1` never returned `=1;` in train; mean 5.00 probes |
| **Real Iris dataset** (150 flowers) | **144/150 (96.0%)** | `150/150` exact match to classic petal decision tree |
| **Prose retention** (10 free English prompts) | **10/10 (100.0%)** | Stays in `TEXT` mode with 0 spurious `<exec>` calls |
| **GRPO RL post-training** (`python rl.py`, 38s CPU) | **80/80 (100.0%)** | Unseen `fn(a+b) op c` (`7/80 -> 80/80`, 0 teacher programs) + **20/20** zero-shot transfer on `sq(a+b)*c` |

**Ablation (600 steps):** removing observation loss masking drops held-out binary search from
**13/16 (81.2%) → 1/16 (6.2%)**; training from scratch instead of `base.pt` drops it to **5/16
(31.2%)** with 6.7× higher policy loss.

![SFT training curves](assets/sft_loss.svg)

![Observation-masked GRPO RL curves](assets/grpo_rl.svg)

### Math riddles & stress tests (`python eval_riddles.py`)

A hand-written riddle set (55 items) + structured stress tests + safety invariants:

| section | score | what it shows |
|---|---:|---|
| direct spoken arithmetic ("What is 7 plus 5?") | 9/18 | plus/minus/times and 3-op parenthesised phrasings now route to `<exec>` |
| simple word problems, freely worded | 0/16 | off-template wording still stays in prose |
| classic riddles / tricks | 0/17 | needs language/world reasoning the 988K model does not have |
| unanswerable / ambiguous | 1/4 abstained | 3/4 now hallucinate a number (more eager to compute after the data addition) |
| structured `expr:` arithmetic, 3-digit OOD | 24/24 | exact within the trained grammar |
| negative operands | 8/8 | |
| deep OOD compositions (depth 4 / precedence) | 4/16 | only shapes isomorphic to training work (BBH-style depth-4 now trained, see public bench) |
| observable faults (div0 / ovf / neg) | 5/7 | traps cleanly where the shape was trained; OOD shapes fail |
| algorithm edge cases (sort3/quad/gcd/collatz) | 11/14 | quad/gcd edges pass; 3-digit sort3, collatz(1) fail |
| prompt-format robustness (12 + 34) | 8/11 | breaks on no-space, uppercase, leading space |
| word problems, exact template + unseen nouns/names | 6/6 | template generalises over new words |
| invariants (determinism, grammar, compaction, tools, limits) | 5/6 | 1/5 non-math prompts ('story about a dog') spuriously emits `<exec>`; collatz(27) self-terminates after 5 of 111 steps |

Bottom line: tiny-serve is a **format specialist** — exact arithmetic, faults, locals and tool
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
| lm-eval `arithmetic` 3da / 3ds — three-digit +, − | **50/50** each |
| lm-eval `arithmetic` 1dc — single-digit three-op (`(9 + 8) * 2`) | **50/50** |
| lm-eval `arithmetic` 4da / 4ds — four-digit +, − | **50/50** · 45/50 |
| lm-eval `arithmetic` 5ds — five-digit subtraction | 13/50 |
| GSM8K · SVAMP word problems | 2/50 · 0/50 |
| BBH `multistep_arithmetic_two` | **64/100** |
| BFCL v3 simple — correct tool named via `<call>` | **29/30** |

Reading: after adding Q/A-template training data for parenthesised 3-op expressions, 4–5 digit
operands (ISA immediates raised to 5 digits), BBH-shaped depth-4 expressions, and
declared-tool questions, the model is exact on public arithmetic through 4 digits (5-digit
subtraction still digit-copy limited), solves 64/100 zero-shot BBH multistep expressions and names
the right BFCL tool 29/30; free-form word problems (GSM8K/SVAMP) and unrelated riddles remain out
of reach for a 988K model.

## Interactive Web Demos

* **[Live Chat Studio (`docs/chat.html` · GitHub Pages)](https://msanvido.github.io/tinyserve/chat.html)** —
  AI Studio–style 3-pane chat workbench with collapsible Logic Head execution drawers, live context
  compaction meter, tool declarations prefix, sampling/tool settings rail, and one-click jump into
  the token-by-token inspector.
* **[Live Token Inspector (`docs/index.html` · GitHub Pages)](https://msanvido.github.io/tinyserve/)** —
  real client-side JavaScript inference on the exported `1.88 MB` fp16 weights (`docs/model.bin`)
  with exact PyTorch parity (`15/15` verified). Type any prompt, step token-by-token (`⏭ Step`),
  toggle the static ISA grammar mask or `<exec>` compaction, adjust temperature, change the binary
  search secret, define custom `<call>` external tools, and inspect the live stack, locals, and
  top-5 next-token probabilities. To run locally: `python3 -m http.server -d docs 8080`.
* `demos/lab.html` — static explorer of pre-recorded model traces across 4 tabs (Compositional OOD,
  Binary Search, Division-by-Zero Fault Recovery, Prose + Inline `<exec>`).
* `demos/iris.html` — static live-slider explorer over the 150 real Iris flowers and the model's
  nested-`<if>` decision regions.

## Repository Map

```text
tinyserve/
  model.py        Config + Llama-style Transformer forward
  tokenizer.py    51-line byte-level BPE encode/decode
  isa.py          29 action tokens (incl. <observe> vs <print>), signed i32 Interpreter, static validator, faults
  engine.py       Inline decode loop, observation injection, mode-switched stream()/generate()
  controllers.py  Greedy, Sampling (top-k/top-p/rep-penalty), GoalGreedy, MustPrintGuard
  tasks.py        12 core compositional/interactive/prose/dynamic-tool families + OOD splits
  algos.py        4 modular stack algorithms (gcd, quad, sort3, collatz) + length-gen splits
  cli.py          CLI with --stream, --inspect (top-5 + stack), --temp, --secret, --tool
pretrain/         how weights/base.pt is made: TinyStories download + BPE trainer + 3000-step pretrain
weights/          fc.pt (v4, vocab 1052), base.pt (TinyStories, vocab 1024), tokenizer.json, *_log.json
train.py          Loss-masked example-aligned SFT + base.pt prose replay (+ ablations)
rl.py             Observation-masked GRPO RL post-training (verifiable interpreter reward + SFT anchor)
plot_curves.py    Zero-dependency SVG chart generator -> assets/{sft_loss,ablation,grpo_rl}.svg
assets/           Training loss, ablation, and GRPO RL SVG charts
demo.py           Live token-by-token CLI showcase
bench.py          ID + OOD + binary search + real Iris + prose retention benchmark
export_web.py     Export weights/fc.pt -> docs/{model.bin,model.json,tokenizer.json} (fp16, 1.88 MB)
docs/             GitHub Pages live in-browser inference app (chat.html, index.html, tinyserve.js, fp16 weights)
tests/{test_quick.py, test_js.mjs, test_parity.py}
eval_riddles.py   Math riddles + structured stress tests + safety invariants (see table above)
eval_public.py    Zero-shot pilots on public benchmarks: GSM8K, SVAMP, BBH multistep_arithmetic_two, BFCL v3 simple
eval_summary.py   Regenerates EVALUATION.md + docs/evaluation.html (runs bench + riddles)
EVALUATION.md     auto-generated evaluation snapshot (do not edit by hand)
PUBLIC_BENCH.md   auto-generated public-benchmark pilots (eval_public.py)
demos/{lab.html, iris.html}
REPORT.md         Full technical report & ablations
RELATED.md        Literature connections (PAL, Toolformer, ToRA, CodeAct, XGrammar, Outlines, ...)
MODEL_CARD.md     Model card
```

MIT license.
