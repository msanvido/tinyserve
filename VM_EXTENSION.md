# Optional VM extension: indexed RAM + bitwise ALU (`feature/vm-ram-bitwise`)

Exploration of **Path B (pure VM upgrade, no backtracking opcodes)**. Default ISA is completely
unchanged (`ACTION_NAMES` = 25 core tokens, `VOCAB_SIZE = 1049`); all six new opcodes are appended at
ids **1049..1054** and gated by the existing `vocab_size` filter in `valid_ids()`, so vocab-1048 and
vocab-1049 checkpoints behave identically (`tests/test_quick.py`, `test_js.mjs`, `test_parity.py` pass unchanged).

## New opcodes (`EXT_ACTION_NAMES`, `EXT_VOCAB_SIZE = 1055`)

| id | token | stack effect (before → after) | semantics |
|---|---|---|---|
| 1049 | `<load>` | `[addr]` → `[ram[addr]]` | Reads `ram[addr]`; traps cleanly (`error`) if `addr` not in `0..255` |
| 1050 | `<store>` | `[addr, val]` → `[]` | Writes `val` into `ram[addr]` (Wasm order: push `addr` then `val`); bounds-checked |
| 1051 | `<i32.and>` | `[a, b]` → `[a & b]` | Bitwise AND, wrapped to signed two's-complement `i32` |
| 1052 | `<i32.or>` | `[a, b]` → `[a \| b]` | Bitwise OR, wrapped to signed `i32` |
| 1053 | `<i32.xor>` | `[a, b]` → `[a ^ b]` | Bitwise XOR, wrapped to signed `i32` |
| 1054 | `<i32.popcnt>` | `[x]` → `[count]` | Number of set bits in the 32-bit representation `x & 0xFFFFFFFF` (0..32) |

Semantics are mirrored identically in `tinyserve/isa.py` and `docs/tinyserve.js`.

## RAM & context compaction interaction (the key architectural finding)

* **RAM is interpreter state, not context tokens**: 256 zero-initialized `i32` words allocated once per
  `Interpreter` instance. Like `locals`, RAM is **not cleared on `<exec>` entry** and **survives `<end>`
  KV-cache compaction** — state persists outside the context window while active KV positions stay tiny.
* **Immediate grammar:** neither `<load>` nor `<store>` takes an immediate operand (address comes from
  the stack), so they add zero pending-immediate grammar complexity. `valid_ids()` enforces stack arity:
  `<load>` allowed for stack depth `< MAX_STACK`; `<store>` and binary bitwise ops for depth `>= 2`;
  `<i32.popcnt>` for depth `>= 1`.
* **Design lesson found during end-to-end `TinyEngine` testing:**
  RAM alone does **not** prevent context overflow if all work is done inside **one** `<exec>` block:
  an un-chunked 64-number Sieve program emitted **1,569 model tokens** before `<print><end>` and hit the
  1,024 KV cache limit mid-block (`truncated=True`, nothing printed).
  Splitting the same program into **8 compacting `<exec>` stages** (each ending with `<print>` + `<end>`)
  kept active context down to **39 positions (`-1,569` tokens evicted)** while computing exact prime
  flags across all 64 RAM cells. Rule of thumb: **RAM holds large mutable state; compaction on `<end>`
  reclaims long program text between computation stages.**

## Verified in `tests/test_vm_ext.py`
1. Core vocab 1049 gating (zero leakage of extension opcodes) and 1055 gating/arity masks.
2. RAM store/load, cross-`<end>` persistence, `<load>` and `<store>` out-of-bounds traps.
3. Bitwise signed-32-bit wrap and 32-bit popcount (`popcnt(-1) == 32`).
4. Sieve of Eratosthenes in RAM (64 cells, exact 18 primes, computed via `<load>/<store>` with XOR fold).
5. End-to-end `TinyEngine` constrained decoding on a 1055-vocab test model with `compact_exec=True`.
6. Exact Python ↔ JS parity on RAM, locals, stack, output, full trace, observations, and step count.

## What training a model to use the extension would involve
* Extend a 10M (or 1M) checkpoint's embedding table from 1049 → 1055 rows: `train.py`'s shape-safe
  `build_model` already copies `min` embedding rows and initializes new rows at `N(0, 0.02)`, while
  `export_web.py` exports `ALL_ACTION_NAMES` sliced by `cfg.vocab_size` (25 names for vocab 1049,
  31 names for vocab 1055 — `ALL_ACTION_NAMES` has 25 + 6 = 31 entries and `EXT_VOCAB_SIZE = 1055`).
* SFT on RAM-oriented trace families (array sum/product, prefix sums, histogram/counting, permutation
  state in RAM, bitmask set operations, sieve/mark flags), emitted in **short compacting `<exec>` stages**
  with core + vault + prose replay to preserve existing skills.
