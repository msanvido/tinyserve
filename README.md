# tiny-serve

**The smallest inference engine whose tokens can be commands.**

A 985,600-parameter Llama-style transformer (pretrained on TinyStories, fine-tuned for function
calling) writes tiny WebAssembly-flavoured programs onto a scratchpad, and `tinyserve` — a ~450-line
PyTorch inference engine — **executes every action token the moment it is generated**.

```text
   "mem: sq(17) + 11"
        │
        ▼
   prefill (KV cache) ──► logits ──► controller picks next token ──► token id >= 1024 ?
        ▲                                                                    │ yes: ACTION token
        │                                                                    ▼
        └──── decode_one(t), O(T) with the cache ◄── Interpreter.feed(t):  <call:sq> runs the tool,
                                                         <local.set> writes the scratchpad,
                                                         <print> records the observation, <end> stops
```

## Quickstart

```bash
pip install -r requirements.txt     # torch only
python demo.py                      # live demo: token -> engine reaction, step by step
python bench.py                     # accuracy + speed benchmark
python -m tinyserve.cli "calc: 3 + 4"
python tests/test_quick.py          # KV cache == full forward, known tasks, determinism
```

No downloads: `weights/fc.pt` (3.9 MB) and `weights/tokenizer.json` are in the repo.

## Example

```text
$ python -m tinyserve.cli "mem: sq(17) + 11"
prompt : 'mem: sq(17) + 11'
program: <i32.const>17<call:sq><local.set>0<i32.const>11<local.get>0<i32.add><print><end>
output : [300]   success=True  error=None
trace  : ['<call:sq>(17) -> 289', 'print 300']
```

`demo.py` prints every committed token together with the scratchpad state right after it ran:

```text
>> 'calc: 3 + 4'   (live stream: token -> engine reaction)
   <i32.const>  stack=[]
   3            stack=[]
   <i32.const>  stack=[3]
   4            stack=[3]
   <i32.add>    stack=[7]
   <print>      ACTION -> print 7
   <end>        ACTION -> print 7
```

## The instruction set (ids 1024..1034 on top of the 1024-token BPE vocab)

| token | effect on the scratchpad (stack + 8 locals) |
|---|---|
| `<i32.const> <imm>` | push the decimal integer that follows |
| `<i32.add>` `<i32.sub>` `<i32.mul>` | pop b, pop a, push a op b |
| `<local.get> <imm>` / `<local.set> <imm>` | scratchpad read / write |
| `<call:double>` `<call:inc>` `<call:sq>` | tool call: pop x, push f(x) |
| `<print>` | pop x, record the observation (the value the harness reads) |
| `<end>` | terminate the program |

## Benchmark (`python bench.py`, this Mac, CPU)

100 held-out synthetic tasks, 20 per family (seed 777):

| controller | overall | calc | unary | chain | mem | sum | mean forward positions |
|---|---:|---:|---:|---:|---:|---:|---:|
| greedy | **98/100** | 18/20 | 20/20 | 20/20 | 20/20 | 20/20 | 19.5 |
| sample (temp 0.8, top-k 50) | **98/100** | 18/20 | 20/20 | 20/20 | 20/20 | 20/20 | 19.5 |

The 2 failures are the same ambiguity: the prompt ends in a digit and the model continues it
("2" → "20") before `<i32.const>`.

Speed, 64 greedy tokens (KV-cached engine vs a cacheless loop that recomputes the prefix every step):

| prompt | naive | engine | speedup | forward positions |
|---|---:|---:|---:|---:|
| 5 tokens | 90.9 ms (704 tok/s) | 51.7 ms (1237 tok/s) | 1.8x | 2656 → 74 |
| 64 tokens | 149.9 ms (427 tok/s) | 54.7 ms (1170 tok/s) | 2.7x | 6112 → 128 |

## The model

* 985,600 params · vocab 1035 · d_model 128 · 4 layers · 4 heads (head_dim 32) · d_ff 384 ·
  context 256 · RoPE · RMSNorm · SwiGLU MLP · tied embeddings (3.9 MB fp32)
* pretrained on TinyStories (vocab 1024, 984,192 params, val loss 1.448)
* then the vocab was extended by the 11 action tokens (new embedding rows ~ N(0, 0.02)) and the
  model was fine-tuned on 30,000 synthetic tasks from 5 families — 636,663 tokens, 2500 steps ×
  2048 tokens, AdamW, cosine lr 1.5e-3 → 1.5e-4 — final val loss **0.3926** (`weights/fc.pt`)

Task families: `calc: a op b`, `do: fn(a)`, `chain: fn1 fn2(a)`, `mem: fn(a) + b` (uses
`<local.set>` / `<local.get>`), `sum: a + b then fn`; a,b ∈ 0..20, fn ∈ {double, inc, sq}.

## Layout

```text
tinyserve/
  model.py        Config + Transformer forward (also used by the naive speed baseline)
  tokenizer.py    byte-level BPE encode / decode
  isa.py          action tokens + Interpreter (stack machine on the scratchpad)
  engine.py       KVCache, prefill/decode_one, generate(): decode loop with the action runtime
  controllers.py  GreedyController, SamplingController (any object with next_token(logits, new))
  tasks.py        synthetic task generator (5 families)
  cli.py          python -m tinyserve.cli "calc: 3 + 4"
weights/          fc.pt, tokenizer.json
demo.py           live stream demo
bench.py          accuracy + speed benchmark
tests/test_quick.py
```

## Limitations / next steps

* toy task distribution (small ints, 5 templates); 2% digit-continuation errors
* ISA: no control flow (no branches/loops/if), 8 locals, integers only, no type validation
* interpreter errors and `<print>` observations are recorded but not fed back into the context
  for self-correction
* engine: batch = 1, one contiguous KV cache (no paging/continuous batching), plain PyTorch,
  greedy + sampling only; goal-aware / MPC controllers are a natural plug-in (they only need
  `next_token` or the engine's logits)
* no real external tools yet — `<call:*>` runs the 3 built-in Python functions

MIT license.
