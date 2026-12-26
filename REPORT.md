# tiny-serve — technical report

*External-reviewer write-up of what has been built and how it is trained.*
*Repo: https://github.com/msanvido/tinyserve*

## Abstract

We train a 986,496-parameter Llama-style language model whose vocabulary contains **18 action tokens**
forming a tiny WebAssembly-flavoured instruction set (stack machine + 8 locals + tools + `<if>/<else>` +
`<print>`). A ~550-line PyTorch **inference engine** (`tinyserve`) executes every action token **the
moment it is generated**: a tool is called, the scratchpad is written, the interpreter branches, and the
value printed by `<print>` is injected back into the context as text (observation feedback). A
validator simulates the interpreter state and masks invalid logits (constrained decoding over the ISA
grammar). The model is fine-tuned by ordinary next-token cross-entropy on 80,000 synthetic
prompt-to-program tasks (14 families, 2.76M tokens): prompt + program tokens + injected observation text.
Results on 280 held-out tasks: **280/280** exact for greedy and sampling with constrained decoding,
**0** interpreter errors at temperature 1.5 (vs 9 errors / 260/280 unconstrained); exact 3-digit
multiplication (uncomputable for the LM itself), a 96% Iris decision tree written as a nested-if
program (same accuracy as the classic rule on the real 150-flower dataset), tool feedback that the
model can only satisfy by reading the injected observation. Two interactive demos, a benchmark, a
7-check test suite and CI are in the repo.

## 1. What the system is

```text
 prompt "plan: mix(72) + 5 =>"
        | tokenize (BPE 1024)
        v
 prefill -> KV cache --> next-token logits --> controller picks a token (masked by validator)
        ^                                             |  id >= 1024  ->  ACTION token
        |                                             v
        +-- decode_one(t)  O(T) with the cache <-- Interpreter.feed(t):  <call:mix> runs the tool,
              (feedback text appended)              <local.set> writes scratchpad, <if> branches,
                                                    <print>  -> output + observation "=22;" appended
                                                    <end>    -> stop
   model: <i32.const>72<call:mix><print> | [engine: =22;] | <i32.const>22<i32.const>5<i32.add><print><end>
   output: [22, 27]
```

The design bet: **keep exact computation outside the weights**, in a discrete interpreter, and let the
small model be the *program writer*. The model never has to learn arithmetic - it must learn to emit the
right instruction sequence (and read back the observations), which our training data teaches.

Three things are unusual for an "LLM inference engine":
1. **Action tokens are first-class**: token ids >= 1024 are commands the engine executes inline, not text.
2. **Observation feedback**: `<print>` makes the engine append the observation string `=v;` to the
   context *and its KV cache*, so the next tokens are conditioned on what was just computed.
3. **The ISA validator** masks the logits to tokens that cannot put the interpreter into an error state
   (simulated on a copy of the interpreter: stack under/overflow, division by zero with the actual
   values, mismatched `<else>`, bad immediates, premature end...).

## 2. The model

* 986,496 parameters (= 984,192 + 18 x 128 new embedding rows)
* vocab **1042** = 1024 byte-level BPE text tokens (256 bytes + 767 merges + `<|endoftext|>` = 1023)
  + 18 action tokens (ids 1024..1041)
* d_model 128, 4 layers, 4 heads (head_dim 32), d_ff 384, context 256, RoPE (theta 10000),
  RMSNorm, SwiGLU MLP, tied embeddings (lm_head = token embedding), fp32, 3.9 MB
* parameter names identical to HuggingFace `LlamaForCausalLM` (no HF export; not needed for the PoC)

## 3. The action-token ISA

| token | id | effect on the scratchpad (stack + 8 locals + if-frames) |
|---|---:|---|
| `<i32.const> <imm>` | 1024 | push the decimal integer that follows (0..999; digits are text tokens '0'..'9') |
| `<i32.add>` `<i32.sub>` `<i32.mul>` | 1025-1027 | pop b, pop a, push a op b |
| `<i32.div>` | 1028 | pop b, pop a, push trunc(a/b); **div by zero errors** |
| `<i32.eqz>` `<i32.lt>` | 1029-1030 | comparisons -> 0/1 |
| `<local.get> <imm>` / `<local.set> <imm>` | 1031-1032 | scratchpad read / write |
| `<drop>` | 1033 | pop and forget |
| `<call:double>` `<call:inc>` `<call:sq>` `<call:mix>` | 1034-1037 | tools: pop x, push f(x); double x->2x, inc x->x+1, sq x->x^2, **mix x->(7x+3) mod 97** (hash-like) |
| `<if>` `<else>` `<end>` | 1038, 1039, 1041 | structured conditional (nesting <= 3); `<end>` closes `<if>` or ends the program |
| `<print>` | 1040 | pop x -> output; the engine injects the observation text `=x;` into the context |

Enforced limits: stack 16, tool calls 32, steps 400, if-depth 3, immediates <= 3 digits, 8 locals.
Tools are pluggable: `TinyEngine(tools={"mix": fn})` overrides/extends them.

**Validator / constrained decoding.** `Interpreter.valid_ids()` simulates every candidate action
token on a *copy* of the state (with the actual stack values, so division by zero is caught, as are
stack under/overflow, `<else>` without an `<if>`, digits where no immediate is expected, etc.).
`engine.stream(..., constrained=True)` (default) masks the logits to the valid set at every step.
Inside a skipped branch any action/digit is allowed (it is ignored). This is ISA-grammar constrained
decoding and guarantees error-free programs for *any* sampling temperature.

## 4. The inference engine (`tinyserve/`)

* `model.py` — Config + Transformer forward (also the naive speed baseline).
* `tokenizer.py` — byte-level BPE encode/decode (51 lines).
* `isa.py` — action tokens, `Interpreter` (stack machine), validator (`valid_ids`/`mask`), limits, tools.
* `engine.py` — `KVCache`, `_prefill`, `_decode_one` (O(T) per token), `stream()` (generator of
  `token` / `observation` / `done` events) and `generate()`. Cost accounting: **forward positions**
  processed = sum of batch x seq_len over all calls; exposed on `GenResult.cost`.
  Decode loop: pick token (controller, masked) -> interpreter feeds it -> if `<print>` produced an
  observation, its text tokens are appended to context + KV cache -> next token.
* `controllers.py` — `next_token(logits, new, mask) -> id`: `GreedyController`,
  `SamplingController(temp, top_k, top_p, repetition_penalty)`, `GoalGreedyController(goal, M)`
  (H=1 MPC-style hook: take the next goal token if it is in top-M), `MustPrintGuard(inner)` (goal
  enforced by masking `<end>` until something was printed; reads the live interpreter via
  `engine.interp`). A controller is ~10 lines — the extension point.
* `tasks.py` — synthetic task generator (14 families); `train.py` — reproducible training;
  `cli.py` — one-shot CLI; `demo.py`, `bench.py`, `tests/test_quick.py`;
  `demos/iris.html`, `demos/lab.html` — interactive visual demos (self-contained HTML).
* Scope: proof of concept — batch = 1, one contiguous KV cache, plain CPU PyTorch; no batching /
  paging / quantization / GPU kernels / HF export (deliberately out of scope; see README).

## 5. Training

### 5.1 Base checkpoint (`weights/base.pt`)

984,192-parameter model, same architecture with vocab 1024, pretrained on **TinyStories** with a
1024-token byte-level BPE (2.36 chars/token): 4,495,881 train tokens / 499,377 val tokens, context
256, 3000 steps x 8192 tokens (24.6M tokens), AdamW, lr 3e-3 cosine -> final **val loss 1.448**
(ppl 4.25). (This was the "tiny-llm" phase of the project; the checkpoint is in the repo.)

### 5.2 Vocabulary extension (`train.py: build_model`)

Vocab 1024 -> 1042. A new `Transformer` is built with `vocab_size=1042`; the old weights are copied
for everything, except the embedding / lm_head rows 0..1023 which are copied from the base while the
**18 new rows keep the standard N(0, 0.02) initialisation** (tied embeddings: one matrix).
Nothing else is re-initialised.

### 5.3 Data — 14 synthetic task families (`tinyserve/tasks.py`)

Each example is a prompt (ending with `=>`) followed by a reference program in action tokens, with the
**observation text `=v;` inserted right after each `<print>`** (the same text the engine injects at
inference), then `<|endoftext|>` (1023):

| family | prompt example | program (action tokens shown as <names>) | target |
|---|---|---|---|
| calc | `calc: 837 * 946 =>` | `<i32.const>837<i32.const>946<i32.mul><print><end>` | 792,102 (exact, 3-digit operands) |
| div | `div: 25 / 3 =>` | const 25, const 3, `<i32.div>`, print | 8 (truncating) |
| unary | `do: sq(7) =>` | const 7, `<call:sq>`, print | 49 |
| chain | `chain: inc double(15) =>` | const 15, `<call:inc><call:double>`, print | 32 |
| mem | `mem: sq(17) + 11 =>` | const 17, call:sq, `<local.set>`0, const 11, `<local.get>`0, add, print | 300 |
| sum | `sum: 12 + 13 then sq =>` | const 12, const 13, add, call:sq, print | 625 |
| lt | `lt: 13 2 =>` | const 13, const 2, `<i32.lt>`, print | 0 |
| zero | `zero: 0 =>` | const 0, `<i32.eqz>`, print | 1 |
| bigger | `bigger: 17 13 =>` | locals + `<i32.lt>` + `<if>/<else>` -> max(a,b) | 17 |
| junk | `junk: 5 =>` | const 5, const 7, `<drop>`, print | 5 |
| echo | `echo: mix(72) =>` | const 72, call:mix, print -> obs `=22;` -> const 22, print | 22, 22 |
| iris | `iris: 55 30 14 2 =>` | nested `<if>/<else>` tree over petal length/width (mm): <25 -> 0, elif <17 -> 1, else 2 | class 0/1/2 |
| sort2 | `sort2: 74 50 =>` | if/else writes min/max into locals 2/3 -> print min, print max | 50, 74 |
| plan | `plan: mix(72) + 5 =>` | const 72, call:mix, print -> obs `=22;` -> const 22, const 5, add, print | 22, 27 |

Sizes: **80,000 training tasks** (2,755,664 tokens, 34.4 tokens/example, seed 1), 3,500 validation
tasks (120,346 tokens, seed 2). Prompts end with `=>` so a digit-ending prompt cannot be continued
as a number (a bug found in v1 when prompts ended in digits).

### 5.4 Objective and hyper-parameters

Plain **next-token cross-entropy on the whole stream** (prompt + program + observation text + eos),
teacher forcing, no loss masking:

```text
L(theta) = -(1/N) sum_i log p_theta(tok_i | tok_<i)        (standard causal LM loss)
```

AdamW beta=(0.9, 0.95), eps 1e-8, weight decay 0.1 on 2-D matrices only, grad clip 1.0,
lr 1.5e-3 with 100-step linear warmup then cosine to 1.5e-4, **3200 steps** of batch 16 x block 128
= 2048 tokens/step (6.55M tokens, ~2.4 epochs over the stream), seed 1337, MPS: **~60 s**.
Final validation loss **0.3511** (initial ~ ln 1042 ~ 6.95).

Why plain backprop suffices here: the action tokens are ordinary vocabulary rows, so gradients flow
into them and the transformer exactly as for text tokens. The interpreter is **non-differentiable
but sits outside the loss** — it is the data generator / environment: it supplies the reference
programs, the observation strings in the stream, and (at inference) the validator mask. Learning
alternatives (not needed yet, natural next steps): DAgger / execution-feedback training (train on
the model's own wrong programs + observation/error), interpreter-reward RL (REINFORCE, best-of-N +
SFT), rejection-sampling self-training.

### 5.5 How to reproduce

```bash
pip install -r requirements.txt              # torch>=2.1
python train.py                               # weights/base.pt -> weights/fc.pt  (~60 s MPS)
python tests/test_quick.py                    # 7 sanity checks
python bench.py                               # accuracy + speed
python demo.py                                # live token stream demo
python -m tinyserve.cli "calc: 837 * 946 =>"
```
Seeds: train stream seed 1, val stream seed 2, torch seed 1337, eval task seed 777, sampling seed =
task index. CI (GitHub Actions) runs tests + demo + bench on every push.

## 6. Evaluation

Protocol: 280 held-out tasks = 14 families x 20 (seed 777, same generator as training, not seen).
**Success** = program terminates with `<end>`, no interpreter error, printed outputs == target list.

| controller | correct | interpreter errors | mean cost (forward positions) |
|---|---:|---:|---:|
| greedy, constrained | **280/280** | 0 | 32.6 |
| sampling temp 0.8 top-k 50, constrained | **280/280** | 0 | 32.6 |
| sampling temp 1.5 top-k 200, constrained | 269/280 | **0** | 32.5 |
| sampling temp 1.5 top-k 200, **unconstrained** | 260/280 | 9 | 32.3 |

Per family (greedy): calc 20/20, div 20/20, unary 20/20, chain 20/20, mem 20/20, sum 20/20,
lt 20/20, zero 20/20, bigger 20/20, junk 20/20, echo 20/20, iris 20/20, sort2 20/20, plan 20/20.

Additional checks:
* **Template equality** — 120 random samples (calc / sort2 / plan): the emitted token ids equal the
  expected template exactly, 0 mismatches. Iris grid: 1,716/1,716 cells (petal length 5-70 mm x
  width 1-26 mm) emit the exact expected program and the rule's class.
* **Real Iris dataset** (150 flowers): the executed program agrees with the true species on
  **144/150 (96%)** — identical to the classic rule's accuracy (the 6 errors are the known
  versicolor/virginica overlap).
* **Feedback is causal** — in `echo`/`plan` the tool result `mix(a) = (7a+3) mod 97` is hash-like;
  the model cannot compute it from weights. It prints it, the engine injects `=v;`, and the model
  re-emits the digits from the observation (verified by exact template equality and by the
  tool-override test: overriding `mix -> 0` makes the model read and print 0).
* **Speed** (CPU, 64 greedy tokens, KV cache vs a cacheless loop that recomputes the prefix):
  5-token prompt 52.2 ms vs 92.5 ms (**1.8x**, positions 2848 -> 80); 64-token prompt 53.7 ms vs
  146.6 ms (**2.7x**, 6112 -> 131). Timings on a shared CPU vary +-30%; the position counts are exact.
* **Unit tests** (`tests/test_quick.py`): KV-cache logits == full forward (max diff ~6e-06);
  calc 3+4 -> [7]; div 25/3 -> [8]; bigger -> [17] via if/else; echo mix(72) -> [22, 22] with injected
  observations; validator mask (print invalid on empty stack, digits only after `<i32.const>`);
  determinism; external tool override; guarded goal controller.

## 7. Demos

* `python demo.py` — live stream: every committed token with interpreter state, injected
  observation tokens, plus a batch of tasks under greedy / sampling / guarded-goal controllers.
* `demos/iris.html` (interactive): sliders for petal length/width -> model's 35-token nested-if
  program animated token by token with a JS twin of the interpreter, map of the 150 real iris
  flowers over the decision regions produced by executing the model's programs, classic-tree boundary.
* `demos/lab.html` (interactive, 3 tabs): (1) exact 3-digit calculator (837 x 946 -> 792,102 computed
  by the interpreter from a program the model wrote), (2) scratchpad sort2 (if/else + locals, memory
  cells updating), (3) tool feedback (mix(a)+b: the model must read the injected observation).
  Both HTML files are self-contained; the JS interpreter was verified against the Python one on all
  1,716 iris grid cells and 600 random lab cases.

## 8. Limitations / threats to validity

* **Toy distribution**: 14 fixed templates, small integer domains, single turn per program; the
  model mimics templates rather than synthesising novel algorithms. Generalisation is demonstrated
  only to unseen random instances of the same families and to the real Iris dataset.
* **The programs are mostly template copies** — the model copies the operand digits and emits the
  fixed skeleton. What is genuinely demonstrated: action-token emission in the right order, correct
  branching/state in the interpreter, reading observations back, and error-free constrained decoding.
  It is *not* a demonstration of program synthesis.
* **Constrained decoding does heavy lifting**: the validator removes all syntax/stack errors. The
  unconstrained comparison (260/280 with 9 errors at temp 1.5) is the honest reference.
* **No loops in the ISA** — iteration is meant to come from autoregressive rounds (not yet trained).
* **Feedback is one-way** (observations injected; no retry on semantically wrong results).
* **Evaluation is small**: 20 tasks per family, one seed; no ablations of data size.
* **Not in scope (PoC)**: batching, paged KV, quantization, GPU kernels, HF export, real external
  tools/sandboxes (only 4 built-in Python functions + pluggable override).

## 9. Related work (see RELATED.md)

Zero-gradient circuit compilation into pretrained weights (Sah, arXiv:2611.26450); executing
arithmetic as Turing machines (Lai et al., arXiv:2410.07896); looped transformers / LoopRes
(Zhao et al., arXiv:2611.31094); memory-augmented and autoregressive universality (Schuurmans,
arXiv:2301.04589; 2410.03170; Lewandowski et al., 2601.08061). tiny-serve's niche: compute outside
the weights, in an inspectable interpreter written by a 986k model, with observation feedback.

## 10. File map

```text
tinyserve/{model,tokenizer,isa,engine,controllers,tasks,cli}.py
train.py  bench.py  demo.py  tests/test_quick.py
weights/{base.pt, fc.pt, tokenizer.json}     demos/{iris.html, lab.html}
README.md  MODEL_CARD.md  REPORT.md  RELATED.md  LICENSE (MIT)  pyproject.toml  .github/workflows/test.yml
```
