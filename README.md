# tiny-serve

**The smallest inference engine whose tokens can be commands.**

A 986,496-parameter Llama-style transformer (pretrained on TinyStories, fine-tuned for function
calling) writes tiny WebAssembly-flavoured programs onto a scratchpad, and `tinyserve` — a ~550-line
PyTorch inference engine — **executes every action token the moment it is generated**.

```text
   "echo: mix(72) =>"
        │
        ▼
   prefill (KV cache) ──► logits ──► controller picks next token (masked to ISA-valid tokens)
        ▲                                            │ token id >= 1024 ?  ACTION token
        │                                            ▼
        └── decode_one(t), O(T) with the cache ◄── Interpreter.feed(t): <call:mix> runs the tool,
                                                     <local.set> writes the scratchpad,
                                                     <print> injects the observation "=22;" into
                                                     the context (feedback), <end> stops
```

## Quickstart

```bash
pip install -r requirements.txt     # torch only
python demo.py                      # live demo: token -> engine reaction (incl. feedback)
python bench.py                     # accuracy + speed
python -m tinyserve.cli "calc: 3 + 4 =>"
python tests/test_quick.py          # KV cache == full forward, tasks, feedback, validator, tools
```

No downloads: `weights/fc.pt` (3.9 MB, vocab 1042), `weights/base.pt` (3.9 MB, vocab 1024,
TinyStories pretrain) and `weights/tokenizer.json` are in the repo.

## Example

```text
$ python -m tinyserve.cli "calc: 3 + 4 =>"
prompt : 'calc: 3 + 4 =>'
program: <i32.const>3<i32.const>4<i32.add><print><end>
output : [7]   success=True  error=None
trace  : ['print 7']
observations: ['=7;']        <- injected into the context right after <print>
```

Two more, from `demo.py`:

```text
echo: mix(72) =>        <i32.const>72<call:mix><print> .. "=22;" .. <i32.const>22<print><end>
                        output [22, 22]  - mix() is a hash-like tool the model cannot compute,
                        so the second 22 can only come from reading the injected observation.

bigger: 17 13 =>        <i32.const>17<local.set>0<i32.const>13<local.set>1<local.get>0<local.get>1
                        <i32.lt><if><local.get>1<local.set>2<else><local.get>0<local.set>2<end>
                        <local.get>2<print><end>        output [17]   (if/else + locals -> max)
```

## How it works

1. **Prefill** the prompt into a KV cache, then one `decode_one` (O(T)) per generated token.
2. **Constrained decoding**: the interpreter simulates candidate tokens on a copy of its state and
   `valid_mask()` masks the logits to tokens that cannot error right now (wrong stack depth, print
   on empty stack, division by zero with the actual values, mismatched else, bad immediate...).
   Pass `constrained=False` to turn it off.
3. **Action tokens are executed immediately**: a committed token with id >= 1024 is fed to the
   `Interpreter` inside the decode loop — `<call:*>` runs the tool, `<local.set>` writes the
   scratchpad, `<end>` terminates.
4. **Feedback**: when `<print>` runs, the engine appends the observation text `=v;` to the context
   (and its KV cache) so the model continues from what it just computed.
5. **Controllers** only implement `next_token(logits, new, mask)` — greedy, sampling (temp/top-k/
   top-p/repetition penalty), `GoalGreedyController` (H=1 goal-aware grab, the MPC hook), and
   `MustPrintGuard` (goal enforced via masking). `engine.stream()` yields token / observation events.

## The instruction set (18 action tokens, ids 1024..1041 on top of the 1024 BPE vocab)

| token | effect on the scratchpad (stack + 8 locals) |
|---|---|
| `<i32.const> <imm>` | push the decimal integer that follows (0..999) |
| `<i32.add>` `<i32.sub>` `<i32.mul>` `<i32.div>` | pop b, pop a, push a op b (div truncates, div-by-0 errors) |
| `<i32.eqz>` `<i32.lt>` | comparisons -> 0/1 |
| `<local.get> <imm>` / `<local.set> <imm>` | scratchpad read / write |
| `<drop>` | pop and forget |
| `<call:double>` `<call:inc>` `<call:sq>` `<call:mix>` | tool calls: pop x, push f(x) (pluggable via `TinyEngine(tools=...)`) |
| `<if>` `<else>` `<end>` | structured conditional; `<end>` closes `<if>` or ends the program |
| `<print>` | pop x -> output; the engine injects the observation `=x;` into the context |

Resource limits enforced by the interpreter: stack 16, calls 32, steps 400, if-nesting 3,
immediates 3 digits, 8 locals.

## Benchmark (`python bench.py`, this Mac, CPU)

280 held-out synthetic tasks (20 per family, 14 families, seed 777):

| controller | correct | interpreter errors | mean cost |
|---|---:|---:|---:|
| greedy, constrained | **280/280** | 0 | 32.6 pos |
| sample (temp 0.8, top-k 50), constrained | **280/280** | 0 | 32.6 pos |
| hot sample (temp 1.5), constrained | 269/280 | **0** | 32.5 pos |
| hot sample (temp 1.5), unconstrained | 260/280 | 9 | 32.3 pos |

per family (greedy): calc 20/20, div 20/20, unary 20/20, chain 20/20, mem 20/20, sum 20/20,
lt 20/20, zero 20/20, bigger 20/20, junk 20/20, echo 20/20, iris 20/20, sort2 20/20, plan 20/20.

Speed, 64 greedy tokens (KV-cached engine vs a cacheless loop that recomputes the prefix each token):

| prompt | naive | engine | speedup | forward positions |
|---|---:|---:|---:|---:|
| 5 tokens | 92.5 ms (692 tok/s) | 53.9 ms (1188 tok/s) | 1.7x | 2848 -> 80 |
| 64 tokens | 167.2 ms (383 tok/s) | 52.5 ms (1220 tok/s) | 3.2x | 6112 -> 128 |

## The model and training

* 986,496 params · vocab 1042 · d_model 128 · 4 layers · 4 heads (head_dim 32) · d_ff 384 · context
  256 · RoPE · RMSNorm · SwiGLU · tied embeddings (3.9 MB fp32)
* `weights/base.pt`: TinyStories pretrain, vocab 1024, 984,192 params (val loss 1.448)
* `train.py` (≈2.5 min on this Mac): copies rows 0..1023 of the embedding, adds 18 action-token rows
  ~N(0,0.02), fine-tunes on 80,000 synthetic tasks from 14 families — 3200 steps × 2048 tokens,
  AdamW, cosine lr 1.5e-3 -> 1.5e-4 — final val loss **0.3511** -> `weights/fc.pt`
* see `MODEL_CARD.md`

Task families (`tinyserve/tasks.py`): `calc`, `div`, `unary`, `chain`, `mem`, `sum`, `lt`, `zero`,
`bigger`, `junk`, `echo`, and `iris` (the classic Iris decision tree over petal length/width in mm:
if petal length < 25 -> setosa (0), elif petal width < 17 -> versicolor (1), else virginica (2); the
model writes the nested-if program, the interpreter computes the class - 144/150 on the real iris
dataset, the same as the classic tree), `sort2` (if/else + scratchpad: prints min(a,b), max(a,b)),
and `plan: mix(a) + b` (tool call -> prints mix(a) -> the injected observation is read back ->
prints v + b). `calc` now uses 3-digit numbers (exact 6-digit results). Prompts end with `=>` so a
digit-ending prompt cannot be continued as a number (the v1 failure mode).

`demos/iris.html` is an interactive visual demo of the iris family: sliders for petal length/width,
the model's 35-token program with a token-by-token interpreter animation, and a map of the 150 real
iris flowers over the decision regions produced by executing the model's programs.

`demos/lab.html` is the interactive "action-token lab": (1) an exact 3-digit calculator the 986k
model cannot do (it emits <i32.add>/<i32.mul>, the interpreter computes 837 x 946 = 792,102),
(2) a scratchpad + if/else demo sorting two numbers with locals, (3) the tool feedback loop
mix(a) + b where the model must read the injected observation back.

## Layout

```text
tinyserve/
  model.py        Config + Transformer forward (also the naive speed baseline)
  tokenizer.py    byte-level BPE encode / decode
  isa.py          action tokens, Interpreter (stack machine), validator, limits, tools
  engine.py       KVCache, prefill/decode_one, stream()/generate(): decode loop + action runtime
  controllers.py  Greedy, Sampling (top-k/top-p/repetition), GoalGreedy, MustPrintGuard
  tasks.py        synthetic task generator, 14 families
  cli.py          python -m tinyserve.cli "calc: 3 + 4 =>"
weights/          fc.pt (fine-tuned), base.pt (TinyStories base), tokenizer.json
train.py          rebuilds weights/fc.pt from weights/base.pt
demo.py           live stream demo (tokens, actions, observations, controllers)
demos/iris.html   interactive visual demo: iris classification by action-token program
demos/lab.html    interactive action-token lab: calculator, scratchpad sort, tool feedback
bench.py          accuracy + speed benchmark
tests/test_quick.py
MODEL_CARD.md
REPORT.md         technical report for an external reviewer: what is built + how it is trained + evaluation
RELATED.md        related work: zero-gradient circuit grafting, executing arithmetic, looped transformers, universal LMs
```

## Scope of this proof of concept

**In scope (the point):** action tokens interpreted by the engine at generation time, constrained
decoding from the ISA validator, observation feedback into the context, tool registry, controller
hook, a tiny model trained for it.

**Deliberately out of scope (not needed for the PoC):**

* KV caching optimizations, batching / paged attention / continuous batching, quantization, GPU
  kernels — the engine is batch = 1 on CPU. (A KV cache *is* used and correct — see bench — it is
  just not optimised further.)
* **HF export** (HuggingFace `transformers` format: `config.json` + `model.safetensors` +
  tokenizer files, loadable by `AutoModelForCausalLM.from_pretrained`, vLLM, llama.cpp). It would
  export the weights only — a standard server does not know the action-token runtime (the
  interpreter), which is where the semantics live. Easy to add later; not needed here.
* **Loops in the ISA** — iteration is the autoregressive / outer loop: the harness can run another
  program or re-prompt with the interpreter state (observations, scratchpad) in the context,
  instead of `<loop>/<br>` opcodes. Inside one program only `<if>/<else>` is needed.
* semantic self-correction retry (feedback is the printed observation; there is no "got X want Y"
  retry loop); ISA has integers only, non-negative immediates, 8 locals; 11 task templates.

MIT license.
