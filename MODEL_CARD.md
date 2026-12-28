# Model Card — `tiny-serve` Inline Action-Token Model (`weights/fc.pt`)

## What It Is

A **987,392-parameter** Llama-style transformer (`d_model=128`, `4` layers, `4` heads, `d_ff=384`,
`max_seq_len=256`, RoPE, RMSNorm, SwiGLU, tied embeddings) with a vocabulary of **1049** tokens:
1024 byte-level BPE text tokens (vocab-1024 tokenizer; its 767 merges were trained on TinyShakespeare
and are shared across every checkpoint) plus **25 action tokens** (`1024..1048`) forming a
mode-switched WebAssembly-flavoured stack ISA (`tinyserve/isa.py`), including **`<observe>`** for
ephemeral internal loop observations vs. **`<print>`** for user-facing outputs, **`<ref> <0..7>`**
for direct stack-free scratchpad peeks into context, and a unified
**`<call> <name>`** opcode for both built-in tools (`double`, `inc`, `sq`, `mix`, `probe`) and
arbitrary prompt-declared external tools.

The model alternates freely between prose (`TEXT` mode) and inline bytecode (`<exec> ... <end>`,
`EXEC` mode), executing exact signed 32-bit arithmetic (`+`, `-`, `*`, `/`, `%`, `sqrt`, `pow`,
`abs`), scratchpad locals, conditionals, and dynamic external tools while reading engine-injected
observations (`=v;`, `=ERR:div0;`, `=ERR:ovf;`, `=ERR:neg;`) directly from context. On top-level
`<end>`, ephemeral `<exec>` compaction evicts transient ISA opcodes and keeps only printed/fault
observations in the active KV cache (`compact_exec=True`).

## Training (`python train.py`)

1. **Base checkpoint**: `weights/base.pt` (984,192 params, vocab 1024, pretrained on TinyStories,
   val loss 1.448; reproducible from scratch via `python pretrain/train_base.py` — see `pretrain/README.md`).
2. **Fine-tuning**: Embedding table extended with the new `<ref>` row `~ N(0, 0.02)` and
   initialized from the 24-opcode v5 checkpoint (`weights/fc.pt@83508f1`), then trained on 75,000
   core examples from 13 families (`expr`, `div_err`, `sort2`, `clamp`, `iris`, `adapt`, `search`,
   `word`, `verbal`, `chain_exec`, `imperative`, `dyn_tool`, `peek`) + 25,000 modular stack algorithm
   examples (`gcd`, `quad`, `sort3`, `collatz` in `tinyserve/algos.py`) + 35,000 zero-download
   generative prose replay examples sampled from `weights/base.pt`, using **example-aligned padded
   batches**, **policy-only loss masking** (`ignore_index = -100` on prompts and injected
   observations), and **post-compaction trace alignment** (`expand_compacted_examples()`). Logged
   1,500-step incremental fine-tune (`weights/train_log.json`, CPU, lr `5e-4`, seed 2026): final
   **val policy loss `0.0041`**, **val prose loss `1.8471`**.

## Evaluation (`python bench.py`)

* **Core In-distribution (260 held-out tasks, 13 families, seed 777)**: **260/260 (100.0%)** greedy
  (`259/260` at `temp=0.8`); at `temp=1.5`: **209/260 (80.4%, 0 errors)** constrained vs
  **174/260 (66.9%, 59 errors)** unconstrained. `peek` family: **20/20**.
* **Modular stack algorithms (80 ID + 12 OOD length-gen)**: **79/80 (98.8%)** ID (`gcd`, `quad`,
  `sort3`, `collatz`) and **12/12 (100.0%)** zero-shot length generalization (`gcd` 5–10 steps,
  `collatz` 9–10 steps).
* **Compositional OOD expressions (60 tasks, 3 unseen operator combos)**: **60/60 (100.0%)**
  (`mix(a)*b`, `sq(a-b)`, `(a+b)*(c-d)`).
* **Verbal OOD grounding (`("twice", "week")` never paired in training)**: **5/5 (100.0%)**.
* **Zero-shot dynamic `<call>` tools (`test`, `gizmo`, `zork`, `magic` never in training)**: **5/5 (100.0%)**.
* **Interactive binary search (16 held-out secrets `s % 4 == 1`)**: **16/16 (100.0%)**, mean 5.00
  adaptive probes.
* **Real Iris dataset (150 flowers)**: **144/150 (96.0%)** (`150/150` exact match to classic tree).
* **Prose retention (10 free English prompts)**: **10/10 (100.0%)** stay in `TEXT` mode with 0
  spurious `<exec>` calls.
* **Cross-runtime parity**: **22/22** exact transcript, output, and compaction parity between
  PyTorch fp32 (`weights/fc.pt`) and browser JS fp16 (`docs/model.bin`).

## Intended Use & Limitations

Research and educational proof of concept demonstrating inline action-token execution, static
grammar constraints, observable runtime faults, ephemeral context compaction, and policy-only loss
masking. Not for production use.

* Specialist model trained on 17 synthetic task families (13 core + 4 stack algorithms; signed
  `i32`, immediates `0..99999`, 8 locals); not a general conversational LLM.
* No ISA loop instructions (iteration is autoregressive, bounded by `max_seq_len=256`, with
  ephemeral `<exec>` compaction reclaiming bytecode between blocks).
* Inherits TinyStories pretraining biases.

## License

Code MIT (`LICENSE`). Weights released for research/educational use, derived from TinyStories.
