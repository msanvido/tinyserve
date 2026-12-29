"""Pure VM extension tests: indexed RAM + bitwise ALU (no backtracking opcodes).

Run from repo root:
    python tests/test_vm_ext.py

Covers:
  1. Backward compatibility: default vocab 1049 (25 opcodes) never exposes the 6 VM extension ops.
  2. RAM <load>/<store> semantics, stack consumption, bounds traps, and persistence across <end>
     blocks (RAM survives while stack clears on <exec> entry).
  3. Bitwise <i32.and>/<i32.or>/<i32.xor> (signed 32-bit two's complement) and <i32.popcnt> (32-bit popcount).
  4. Sieve of Eratosthenes compiled to pure VM RAM bytecode (no external tools) and split into multiple
     <exec> stages: standalone interpreter checks exact RAM prime flags, and end-to-end TinyEngine
     (with a 1055-vocab test model) proves constrained grammar masking + per-block <end> KV compaction
     keep active context small during a >1,400-token program while RAM state persists across blocks.
  5. Python <-> JS exact interpreter parity on the full multi-block Sieve program.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tinyserve import TinyEngine
from tinyserve.isa import (
    ALL_ACTION_ID, EXT_ACTION_NAMES, EXT_VOCAB_SIZE, RAM_SIZE, VOCAB_SIZE, Interpreter,
)
from tinyserve.tokenizer import BPETokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tok = BPETokenizer.load(os.path.join(ROOT, "weights", "tokenizer.json"))
A = ALL_ACTION_ID


def push(v: int) -> list[int]:
    out = [A["<i32.const>"]] + [ord(ch) for ch in str(abs(v))]
    if v < 0:
        out.append(A["<i32.neg>"])
    return out


def st_addr_val(addr: int, val: int) -> list[int]:
    # <store> pops val (top of stack) then addr -> push addr first, then val
    return push(addr) + push(val) + [A["<store>"]]


def feed_model_tokens(it: Interpreter, tokens: list[int]):
    for tid in tokens:
        v = set(it.valid_ids())
        assert tid in v, f"token {it.piece(tid)} invalid at step {it.steps} (pending={it.pending}, stack={it.stack}, err={it.error})"
        it.feed(tid)
        assert it.error is None, f"interpreter error: {it.error}"


# ------------------------------------------------------------------ 1-3: gating, RAM, bitwise
core_it = Interpreter(tok, start_in_exec=True)  # default vocab_size=1049
for name in EXT_ACTION_NAMES:
    assert A[name] not in core_it.valid_ids(), f"{name} leaked into 1049-vocab valid_ids()"

ext_it = Interpreter(tok, start_in_exec=True, vocab_size=EXT_VOCAB_SIZE)
assert ext_it.vocab_size == EXT_VOCAB_SIZE and EXT_VOCAB_SIZE == 1055
assert A["<load>"] not in set(ext_it.valid_ids()), "<load> pops an address -> invalid on empty stack"
assert A["<store>"] not in set(ext_it.valid_ids()), "<store> should require stack depth >= 2"
feed_model_tokens(ext_it, push(3) + push(7))
vids = set(ext_it.valid_ids())
for name in EXT_ACTION_NAMES:
    assert A[name] in vids, f"{name} missing from extended vocab valid_ids() at stack depth 2"

# RAM persistence across top-level <end> and fresh <exec>
it = Interpreter(tok, vocab_size=EXT_VOCAB_SIZE)
feed_model_tokens(it, [A["<exec>"]] + st_addr_val(10, 37) + push(99) + [A["<print>"], A["<end>"]])
assert not it.in_exec and it.out == [99] and it.ram[10] == 37
assert it.pop_observations_meta() == [("=99;", True)]
prog2 = (
    [A["<exec>"]] + push(20) + push(10) + [A["<load>"]] + push(5) + [A["<i32.add>"]] + [A["<store>"]]
    + push(20) + [A["<load>"], A["<print>"], A["<end>"]]
)
feed_model_tokens(it, prog2)
assert it.ram[20] == 42 and it.out == [99, 42] and not it.in_exec and not it.error, (it.ram[20], it.out, it.error)

# RAM bounds checks (<load> at RAM_SIZE, <store> at RAM_SIZE)
it_oob = Interpreter(tok, start_in_exec=True, vocab_size=EXT_VOCAB_SIZE)
for tid in push(RAM_SIZE) + [A["<load>"]]:
    it_oob.feed(tid)
assert it_oob.error is not None and "out of range" in it_oob.error, it_oob.error

it_oob2 = Interpreter(tok, start_in_exec=True, vocab_size=EXT_VOCAB_SIZE)
for tid in push(RAM_SIZE) + push(7) + [A["<store>"]]:
    it_oob2.feed(tid)
assert it_oob2.error is not None and "out of range" in it_oob2.error, it_oob2.error

# Bitwise semantics (signed 32-bit wrap + popcount)
it_bw = Interpreter(tok, start_in_exec=True, vocab_size=EXT_VOCAB_SIZE)
bw_prog = (
    push(-1) + push(255) + [A["<i32.and>"]]
    + push(-1) + [A["<i32.popcnt>"]]
    + push(12) + push(10) + [A["<i32.xor>"]]
    + push(12) + push(10) + [A["<i32.or>"]]
)
feed_model_tokens(it_bw, bw_prog)
assert it_bw.stack == [255, 32, 6, 14], it_bw.stack
print("1-3. Vocab gating (1049 vs 1055), RAM store/load & cross-block persistence, bounds traps, bitwise ALU  OK")


# ------------------------------------------------------------------ 4: Sieve in multi-block RAM program
LIMIT = 64
chunks: list[list[int]] = []  # each chunk is ONE <exec>...<end> stage with <print> so KV compacts at <end>

def stage_block(body_ops: list[int], stage_idx: int) -> list[int]:
    # local0 = stage_idx stored via push(stage_idx) + <local.set>0, then <local.get>0<print> -> prints marker
    return (
        [A["<exec>"]] + body_ops
        + push(stage_idx) + [A["<local.set>"], ord("0")]
        + [A["<local.get>"], ord("0"), A["<print>"], A["<end>"]]
    )

init_writes = [st_addr_val(i, 1 if i >= 2 else 0) for i in range(LIMIT)]
for s in range(0, len(init_writes), 24):
    body = []
    for w in init_writes[s:s + 24]:
        body += w
    chunks.append(stage_block(body, len(chunks) + 1))

mark_writes = []
for p in range(2, 8):  # all composites < 64 have a prime factor <= 7
    for m in range(2 * p, LIMIT, p):
        mark_writes.append(st_addr_val(m, 0))
for s in range(0, len(mark_writes), 28):
    body = []
    for w in mark_writes[s:s + 28]:
        body += w
    chunks.append(stage_block(body, len(chunks) + 1))

# Final stage: compute prime count -> print; compute even-index XOR into local1 -> print; <end>
sum_ops = []
sum_ops += push(2) + [A["<load>"]]
for i in range(3, LIMIT):
    sum_ops += push(i) + [A["<load>"], A["<i32.add>"]]
sum_ops += [A["<print>"]]
sum_ops += push(0) + [A["<local.set>"], ord("1")]
for i in range(2, LIMIT, 2):
    sum_ops += push(i) + [A["<load>"], A["<local.get>"], ord("1"), A["<i32.xor>"], A["<local.set>"], ord("1")]
sum_ops += [A["<local.get>"], ord("1"), A["<print>"], A["<end>"]]
chunks.append([A["<exec>"]] + sum_ops)

sieve_model_tokens: list[int] = []
for c in chunks:
    sieve_model_tokens += c

expected_primes = [n for n in range(LIMIT) if n >= 2 and all(n % d != 0 for d in range(2, int(n**0.5) + 1))]
expected_flags = [1 if i in expected_primes else 0 for i in range(LIMIT)]
expected_even_xor = 0
for i in range(2, LIMIT, 2):
    expected_even_xor ^= expected_flags[i]

n_blocks = len(chunks)
it_sieve = Interpreter(tok, vocab_size=EXT_VOCAB_SIZE)
feed_model_tokens(it_sieve, sieve_model_tokens)
assert it_sieve.ram[:LIMIT] == expected_flags, "standalone sieve RAM mismatch"
assert it_sieve.out[-2:] == [len(expected_primes), expected_even_xor], it_sieve.out
assert not it_sieve.in_exec and it_sieve.blocks == n_blocks
assert len(sieve_model_tokens) > 1200, "program should exceed 1024 tokens un-compacted to prove compaction value"
print(f"4. Multi-block Sieve of Eratosthenes in RAM: {n_blocks} stages, {len(sieve_model_tokens)} model tokens, exact {len(expected_primes)} primes in RAM  OK")


# ------------------------------------------------------------------ 5: TinyEngine constrained decode + KV compaction
import torch
from tinyserve.model import Config, Transformer

tmp_dir = tempfile.mkdtemp(prefix="vm_ext_engine_")
shutil.copyfile(os.path.join(ROOT, "weights", "tokenizer.json"), os.path.join(tmp_dir, "tokenizer.json"))
cfg = Config(vocab_size=EXT_VOCAB_SIZE, d_model=64, n_layers=2, n_heads=4, d_ff=192, max_seq_len=1024)
torch.manual_seed(0)
model = Transformer(cfg)
torch.save({"model": model.state_dict(), "config": cfg.__dict__, "compact_exec": True}, os.path.join(tmp_dir, "fc.pt"))

class ScriptedController:
    def __init__(self, tokens):
        self.tokens = list(tokens)
    def bind(self, engine, seed):
        pass
    def next_token(self, logits, new_ids, mask):
        assert self.tokens, "controller ran out of scripted tokens"
        t = self.tokens.pop(0)
        assert mask is not None and bool(mask[t]), f"engine grammar mask blocked scripted token {t}"
        return t

eng_tokens = sieve_model_tokens + [tok.special_id]
eng = TinyEngine(tmp_dir)
r = eng.generate("compute primes =>", ScriptedController(eng_tokens), max_new=4000, constrained=True)
assert r.error is None and r.success, (r.error, r.truncated, r.text[-100:])
assert r.output[-2:] == [len(expected_primes), expected_even_xor], r.output
# Context compaction must have reclaimed far more tokens than remain active despite >1400 emitted tokens
assert r.context_pos < 400 and r.compacted_tokens > 800, (r.context_pos, r.compacted_tokens)
assert eng.interp.ram[:LIMIT] == expected_flags, "engine RAM lost across compacted blocks"
print(f"5. TinyEngine (1055 vocab) constrained decode + per-block compaction: {len(sieve_model_tokens)} emitted -> context {r.context_pos} pos (-{r.compacted_tokens} evicted), RAM intact  OK")


# ------------------------------------------------------------------ 6: Python <-> JS exact interpreter parity
JS_RUNNER = r"""
import fs from "node:fs";
import { BPETokenizer, Interpreter, EXT_VOCAB_SIZE } from "./docs/tinyserve.js";
const tokens = JSON.parse(fs.readFileSync(0, "utf8"));
const tokData = JSON.parse(fs.readFileSync("./weights/tokenizer.json", "utf8"));
const tok = new BPETokenizer(tokData.merges, tokData.vocab_size);
const it = new Interpreter(tok, null, false, EXT_VOCAB_SIZE);
for (const tid of tokens) {
  const valid = new Set(it.validIds());
  if (!valid.has(tid)) { console.error("JS invalid token", tid); process.exit(2); }
  it.feed(tid);
  if (it.error !== null) { console.error("JS error", it.error); process.exit(3); }
}
process.stdout.write(JSON.stringify({
  ram: it.ram, stack: it.stack, locals: it.locals, out: it.out,
  trace: it.trace, observations: it.observations, inExec: it.inExec, error: it.error, steps: it.steps,
}));
"""
node = shutil.which("node")
proc = subprocess.run(
    [node, "--input-type=module", "-e", JS_RUNNER],
    input=json.dumps(sieve_model_tokens), text=True, capture_output=True, cwd=ROOT, check=True,
)
js = json.loads(proc.stdout)
assert js["ram"] == it_sieve.ram and js["out"] == it_sieve.out and js["locals"] == it_sieve.locals
assert js["stack"] == it_sieve.stack and js["trace"] == it_sieve.trace and js["observations"] == it_sieve.observations
assert js["steps"] == it_sieve.steps and js["inExec"] is False
print(f"6. Python <-> JS exact VM parity on multi-block Sieve (RAM, locals, stack, out, trace, observations): EXACT MATCH  OK")
