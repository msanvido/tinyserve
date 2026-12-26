# Model card — tinyserve inline action-token model (`weights/fc.pt`, v4)

## What it is

A **987,776-parameter** Llama-style transformer (`d_model=128`, `4` layers, `4` heads, `d_ff=384`,
`max_seq_len=256`, RoPE, RMSNorm, SwiGLU, tied embeddings) with a vocabulary of **1052** tokens:
1024 byte-level BPE text tokens (vocab-1024 tokenizer; its 767 merges were trained on TinyShakespeare
and are used for every checkpoint) plus **28 action tokens** (`1024..1051`) forming a
mode-switched WebAssembly-flavoured stack ISA (`tinyserve/isa.py`), including `<call> <name>` for
calling arbitrary prompt-declared external tools.

The model alternates freely between prose (`TEXT` mode) and inline bytecode (`<exec> ... <end>`,
`EXEC` mode), executing exact signed 32-bit arithmetic (`+`, `-`, `*`, `/`, `%`, `sqrt`, `pow`,
`abs`), scratchpad locals, conditionals, and dynamic external tools while reading engine-injected
observations (`=v;`, `=ERR:div0;`, `=ERR:ovf;`, `=ERR:neg;`) injected back into context.

## Training (`python train.py`)

1. **Base checkpoint**: `weights/base.pt` (984,192 params, vocab 1024, pretrained on TinyStories,
   val loss 1.448; reproducible from scratch via `python pretrain/train_base.py` — see `pretrain/README.md`).
2. **Fine-tuning (v4)**: Embedding table extended by 28 rows `~ N(0, 0.02)`. Trained on 75,000
   core examples from 12 families (`expr`, `div_err`, `sort2`, `clamp`, `iris`, `adapt`, `search`,
   `word`, `verbal`, `chain_exec`, `imperative`, `dyn_tool`) + 20,000–25,000 modular stack
   algorithms (`gcd`, `quad`, `sort3`, `collatz` in `tinyserve/algos.py`) + 20,000 zero-download
   generative prose replay examples sampled from `weights/base.pt` using **example-aligned padded
   batches** and **policy-only loss masking** (`ignore_index = -100` on prompts and injected
   observations). Final **val policy loss `0.0006`**, **val prose loss `1.79`**.

## Evaluation

* **Core In-distribution (240 held-out tasks, seed 777)**: **240/240 (100.0%)** greedy (`239/240`
  at `temp=0.8`; at `temp=1.5`: **205/240, 0 errors** constrained vs **187/240, 31 errors** unconstrained).
* **Modular stack algorithms (80 ID + 12 OOD length-gen)**: **80/80 (100.0%)** ID (`gcd`, `quad`,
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

## Intended use & Limitations

Research and educational demonstration of inline action-token inference, static grammar constraints,
observable runtime faults, and policy-only loss masking. Not for production use.

* Specialist model trained on 8 synthetic families (signed `i32`, immediates `0..999`, 8 locals);
  not a general conversational LLM.
* No ISA loop instructions (iteration is autoregressive, bounded by `max_seq_len=256`).
* Inherits TinyStories pretraining biases.

## License

Code MIT (`LICENSE`). Weights released for research/educational use, derived from TinyStories.
