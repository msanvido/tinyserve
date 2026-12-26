# Related work — where should the computation live?

tiny-serve's bet: keep the 986k model as a **program writer** and put exact computation in a tiny
external interpreter (the action-token ISA: stack, 8 locals, if/else, tools, observation feedback).
Four lines of work from 2023-2026 bracket that bet:

| line of work | where compute happens | training | what they show |
|---|---|---|---|
| **Zero-gradient circuit compilation** (Sah 2026) | **inside the weights** (closed-form grafting, no gradient) | none | exact 4-8 digit arithmetic / Boolean circuits grafted into 3-4B models: 99-100% on 6-digit arithmetic vs 42-62% for a 12.8K-sample LoRA |
| **Executing arithmetic as Turing machines** (Lai et al. 2024) | **in the weights, as a learned step-by-step executor** | fine-tune (+LoRA) | LLaMA-3.1-8B emulates Turing-machine steps -> ~100% on 7 operations, operands up to 100 digits |
| **Looped transformers / LoopRes** (Zhao et al. 2026) | **in depth** — reuse a shared block for more steps per token | fine-tune into loops | looping a block gives test-time scaling without new parameters (2x compute -> +29.1% on Qwen3-1.7B-Base over SFT) |
| **Memory / autoregressive universality** (Schuurmans 2023; Schuurmans et al. 2024; Lewandowski et al. 2026) | **outside the weights**: prompt + external read-write memory, or chained autoregressive output | none | a frozen LM + read-write memory simulates a universal Turing machine via a stored-instruction prompt; even random-init LMs are computationally universal — training buys *programmability* |
| **tiny-serve (this repo)** | **in an external discrete interpreter**, written by the LM as action tokens | supervised next-token on synthesised programs | 986k model emits ISA programs the engine executes as they are generated; exact 3-digit arithmetic, scratchpad+if/else, tool feedback (mix = (7x+3)%97 read back from the observation) |

## The four papers

* **A CPU Inside an LLM: Zero-Gradient Compilation of Exact Circuits into Pretrained Weights** —
  Tanmay Sah, arXiv:2611.26450 (Nov 2026). Closed-form, zero-training circuit-grafting primitives
  (Mellin-GLU quadrature over SwiGLU/GeGLU, cross-token scale cancellation via signed
  Chebyshev Indefinite-RoPE self-sink attention, width extension d -> d+K with sqrt(d/(d+K)) norm
  compensation, Base-1000 BPE emission, differential tied unembeddings) that compile deterministic
  arithmetic/Boolean circuits into existing weights with no runtime hooks. Also adjacent:
  Marosi, *Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights*
  (arXiv:2612.04520), grafting into dormant MoE experts.
  *Contrast with us:* they put the ALU inside the weights; we put it outside (the interpreter) and
  let the model only write the program. Their result shows "the 986k model cannot multiply" is a
  property of training, not a law of nature.
* **Memory Augmented Large Language Models are Computationally Universal** — Dale Schuurmans,
  arXiv:2301.04589 (2023): Flan-U-PaLM 540B + an associative read-write memory simulates the
  universal Turing machine U_{15,2}, weights untouched (a stored-instruction computer driven by
  prompts). Follow-ups: *Autoregressive LLMs are Computationally Universal* (arXiv:2410.03170) —
  extended autoregressive decoding = Lag system, 2027 production rules in one system prompt for
  gemini-1.5-pro-001; *Universal computation is intrinsic to language model decoding*
  (arXiv:2601.08061) — any LM, even random-init, can simulate arbitrary algorithms by chaining
  autoregressive output; training improves *programmability*.
  *Relation:* our stack/locals/observation feedback is exactly such an external memory, our ISA a
  stored-instruction set, and the learned model the programmable part.
* **Executing Arithmetic: Fine-Tuning LLMs as Turing Machines** — Junyu Lai et al.,
  arXiv:2410.07896 (2024): CAEF trains a model to execute step-by-step computations like a Turing
  machine (composable operators), LLaMA-3.1-8B ~100% on seven operations with up to 100-digit
  operands.
  *Relation:* the middle path — the model *is* the executor. With our autoregression-is-the-loop
  design, a digit-by-digit arithmetic family in the ISA would be the tiny version of this.
* **Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals (LoopRes)** — Xuanlei Zhao
  et al., arXiv:2611.31094 (Nov 2026): loop a shared block of layers for more depth without new
  parameters; each looped layer attends to earlier loops' outputs with loop-aware keys and a
  residual window. At 2x compute, +29.1% on Qwen3-1.7B-Base over SFT, scaling to 30B.
  Related looped-transformer work: DeltaLoop (2612.22671), Loop-muP (2606.18524), ARLoop (2611.05234),
  DeepLoop (2607.13491), Loopback (2611.07226), Loo-P (2611.36567).
  *Relation:* an orthogonal way to add test-time compute inside the forward pass. In tiny-serve
  that would be "run the 4-block stack N times" — a cheap knob to try on harder composed tasks.

## Takeaway

* universality says: with external memory the system can be a general computer — the ISA +
  interpreter is a concrete, inspectable instance;
* zero-gradient compilation and CAEF are the two other ways to get exact arithmetic (graft it in,
  or learn to execute it step by step);
* LoopRes says depth can be spent at runtime without new parameters;
* tiny-serve's niche: exact, traceable computation + observation feedback with a 986k-parameter
  model that never has to learn arithmetic itself.
