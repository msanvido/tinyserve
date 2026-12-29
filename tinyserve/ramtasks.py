"""Single-block RAM and bitwise task generator for the 1055-vocab VM on 256-context 1M models.

Each example is ONE <exec> block: store operands into RAM, compute (optionally writing derived
arrays/results into RAM), emit ONE <print> of the scalar answer, close <end> and emit short
closing text. Matches the 1M model's dominant single-block <print><end> pattern and fits in
256 KV tokens before the final <end> compaction. Evaluation checks `output == [target]` and,
where present, exact VM RAM contents via `expect_ram = (start_addr, expected_values)`.

Families (kind 0..7):
  0 ramsum      array stored in RAM -> sum via <load> chain
  1 ramrev      array stored in RAM -> reversed copy in RAM -> weighted checksum print
  2 ramprefix   values in RAM -> prefix sums written to RAM (running local accumulator) -> sum print
  3 ramhist     bin counters in RAM incremented per item -> base-16 packed bins print
  4 ramsieve    prime flags written into RAM (multiples marked 0 via <store>) -> prime count print
  5 ramset      bitwise union/and/xor/popcnt stored in RAM -> XOR fold print
  6 ramrotate   array stored in RAM -> rotated copy in RAM -> weighted checksum print
  7 ramdot      two vectors stored in RAM -> dot product via <load>*<load> stack chain
"""
from __future__ import annotations

import random

from .algos import _AlgoBuilder, _digits
from .isa import ALL_ACTION_ID as A


def _push(v: int) -> list[int]:
    return [A["<i32.const>"]] + _digits(v)


def _st(addr: int, val: int) -> list[int]:
    return _push(addr) + _push(val) + [A["<store>"]]


def _load(addr: int) -> list[int]:
    return _push(addr) + [A["<load>"]]


def _weighted_sum_loads(base_addr: int, n: int) -> list[int]:
    out = _load(base_addr) + _push(1) + [A["<i32.mul>"]]
    for i in range(1, n):
        out += _load(base_addr + i) + _push(i + 1) + [A["<i32.mul>"], A["<i32.add>"]]
    return out


def _prompt_text(rng: random.Random, split: str, train_pair: tuple[str, str], test_str: str) -> str:
    if split == "train":
        return train_pair[0] if rng.random() < 0.5 else train_pair[1]
    return test_str


def make_ram_task(tok, rng: random.Random, split: str = "train", expand_fn=None, fam: int | None = None) -> dict:
    if fam is None:
        fam = rng.randrange(8)
    expect_ram = None
    lead = rng.choice([" ", " Compute "])

    if fam == 0:  # ramsum
        n = rng.randint(6, 15)
        vals = [rng.randint(1, 40) for _ in range(n)]
        prompt = _prompt_text(rng, split,
                              (f"ramsum: {' '.join(map(str, vals))} =>", f"sum ram {' '.join(map(str, vals))} =>"),
                              f"ram total {' '.join(map(str, vals))} =>")
        ops = []
        for i, v in enumerate(vals):
            ops += _st(i, v)
        ops += _load(0)
        for i in range(1, n):
            ops += _load(i) + [A["<i32.add>"]]
        ops.append(A["<print>"])
        ans = sum(vals)
        closing = f" Sum is {ans}."
        target = [ans]; expect_text = f"Sum is {ans}."; expect_ram = (0, vals)

    elif fam == 1:  # ramrev
        n = rng.randint(5, 9)
        vals = [rng.randint(1, 30) for _ in range(n)]
        rev = list(reversed(vals))
        prompt = _prompt_text(rng, split,
                              (f"ramrev: {' '.join(map(str, vals))} =>", f"reverse ram {' '.join(map(str, vals))} =>"),
                              f"ram flip {' '.join(map(str, vals))} =>")
        ops = []
        for i, v in enumerate(vals):
            ops += _st(i, v)
        for i in range(n):
            ops += _push(32 + i) + _load(n - 1 - i) + [A["<store>"]]
        ops += _weighted_sum_loads(32, n) + [A["<print>"]]
        ans = sum((i + 1) * v for i, v in enumerate(rev))
        closing = f" Checksum is {ans}."
        target = [ans]; expect_text = f"Checksum is {ans}."; expect_ram = (32, rev)

    elif fam == 2:  # ramprefix
        n = rng.randint(4, 7)
        vals = [rng.randint(1, 20) for _ in range(n)]
        prompt = _prompt_text(rng, split,
                              (f"ramprefix: {' '.join(map(str, vals))} =>", f"prefix ram {' '.join(map(str, vals))} =>"),
                              f"ram running sum {' '.join(map(str, vals))} =>")
        ops = []
        for i, v in enumerate(vals):
            ops += _st(i, v)
        ops += _push(0) + [A["<local.set>"], ord("0")]
        for i in range(n):
            ops += [A["<local.get>"], ord("0")] + _load(i) + [A["<i32.add>"], A["<local.set>"], ord("0")]
            ops += _push(32 + i) + [A["<local.get>"], ord("0"), A["<store>"]]
        ops += _load(32)
        for i in range(1, n):
            ops += _load(32 + i) + [A["<i32.add>"]]
        ops.append(A["<print>"])
        pref = []
        s = 0
        for v in vals:
            s += v
            pref.append(s)
        ans = sum(pref)
        closing = f" Sum is {ans}."
        target = [ans]; expect_text = f"Sum is {ans}."; expect_ram = (32, pref)

    elif fam == 3:  # ramhist
        n = rng.randint(6, 9)
        vals = [rng.randint(0, 4) for _ in range(n)]
        prompt = _prompt_text(rng, split,
                              (f"ramhist: {' '.join(map(str, vals))} =>", f"histogram ram {' '.join(map(str, vals))} =>"),
                              f"ram tally {' '.join(map(str, vals))} =>")
        ops = []
        for b_idx in range(5):
            ops += _st(16 + b_idx, 0)
        for v in vals:
            addr = 16 + v
            ops += _push(addr) + _load(addr) + _push(1) + [A["<i32.add>"], A["<store>"]]
        weights = [1, 16, 256, 4096, 65536]
        ops += _load(16) + _push(1) + [A["<i32.mul>"]]
        for b_idx in range(1, 5):
            ops += _load(16 + b_idx) + _push(weights[b_idx]) + [A["<i32.mul>"], A["<i32.add>"]]
        ops.append(A["<print>"])
        counts = [vals.count(b) for b in range(5)]
        ans = sum(c * w for c, w in zip(counts, weights))
        closing = f" Packed is {ans}."
        target = [ans]; expect_text = f"Packed is {ans}."; expect_ram = (16, counts)

    elif fam == 4:  # ramsieve
        limit = rng.randint(10, 15)
        prompt = _prompt_text(rng, split,
                              (f"ramsieve: {limit} =>", f"sieve ram {limit} =>"),
                              f"ram primes under {limit} =>")
        ops = []
        for i in range(limit):
            ops += _st(i, 1 if i >= 2 else 0)
        for q in (2, 3):  # primes <= sqrt(15) -> covers all composites <= 14 (limit max 15)
            for m in range(2 * q, limit, q):
                ops += _st(m, 0)
        ops += _load(2)
        for i in range(3, limit):
            ops += _load(i) + [A["<i32.add>"]]
        ops.append(A["<print>"])
        ans = sum(1 for x in range(2, limit) if all(x % d != 0 for d in range(2, int(x**0.5) + 1)))
        closing = f" Primes count is {ans}."
        target = [ans]; expect_text = f"Primes count is {ans}."
        expect_ram = (0, [1 if i >= 2 and all(i % d != 0 for d in range(2, int(i**0.5) + 1)) else 0 for i in range(limit)])

    elif fam == 5:  # ramset
        a = rng.randint(8, 255)
        b = rng.randint(8, 255)
        prompt = _prompt_text(rng, split,
                              (f"ramset: {a} {b} =>", f"bitmasks ram {a} {b} =>"),
                              f"ram mask ops {a} {b} =>")
        ops = _st(0, a) + _st(1, b)
        for dest, op in ((2, "<i32.or>"), (3, "<i32.and>"), (4, "<i32.xor>")):
            ops += _push(dest) + _load(0) + _load(1) + [A[op], A["<store>"]]
        ops += _push(5) + _load(2) + [A["<i32.popcnt>"], A["<store>"]]
        ops += _load(2)
        for addr in (3, 4, 5):
            ops += _load(addr) + [A["<i32.xor>"]]
        ops.append(A["<print>"])
        uni, inter, xr = a | b, a & b, a ^ b
        pc = bin(uni).count("1")
        ans = uni ^ inter ^ xr ^ pc
        closing = f" Fold is {ans}."
        target = [ans]; expect_text = f"Fold is {ans}."; expect_ram = (2, [uni, inter, xr, pc])

    elif fam == 6:  # ramrotate
        n = rng.randint(5, 8)
        k = rng.randint(1, n - 1)
        vals = [rng.randint(1, 30) for _ in range(n)]
        rot = vals[k:] + vals[:k]
        prompt = _prompt_text(rng, split,
                              (f"ramrotate {k}: {' '.join(map(str, vals))} =>", f"rotate ram {k} {' '.join(map(str, vals))} =>"),
                              f"ram turn {k} {' '.join(map(str, vals))} =>")
        ops = []
        for i, v in enumerate(vals):
            ops += _st(i, v)
        for i in range(n):
            ops += _push(32 + i) + _load((i + k) % n) + [A["<store>"]]
        ops += _weighted_sum_loads(32, n) + [A["<print>"]]
        ans = sum((i + 1) * v for i, v in enumerate(rot))
        closing = f" Checksum is {ans}."
        target = [ans]; expect_text = f"Checksum is {ans}."; expect_ram = (32, rot)

    else:  # fam == 7: ramdot
        n = rng.randint(5, 9)
        va = [rng.randint(1, 9) for _ in range(n)]
        vb = [rng.randint(1, 9) for _ in range(n)]
        prompt = _prompt_text(rng, split,
                              (f"ramdot: {' '.join(map(str, va))} | {' '.join(map(str, vb))} =>",
                               f"dot ram {' '.join(map(str, va))} ; {' '.join(map(str, vb))} =>"),
                              f"ram dot sum {' '.join(map(str, va))} / {' '.join(map(str, vb))} =>")
        ops = []
        for i, v in enumerate(va):
            ops += _st(i, v)
        for i, v in enumerate(vb):
            ops += _st(16 + i, v)
        ops += _load(0) + _load(16) + [A["<i32.mul>"]]
        for i in range(1, n):
            ops += _load(i) + _load(16 + i) + [A["<i32.mul>"], A["<i32.add>"]]
        ops.append(A["<print>"])
        ans = sum(x * y for x, y in zip(va, vb))
        closing = f" Dot is {ans}."
        target = [ans]; expect_text = f"Dot is {ans}."

    # <print> is a model token; its injected observation `=<ans>;` has loss_mask=0 via .obs(), then <end>.
    assert ops[-1] == A["<print>"]
    body_no_print = ops[:-1]
    b2 = _AlgoBuilder(tok)
    b2.prompt(prompt).emit_text(lead).emit([A["<exec>"]] + body_no_print).emit([A["<print>"]]).obs(f"={target[0]};").emit([A["<end>"]]).emit_text(closing)
    ids, mask = b2.finish()

    ex = dict(
        fam="ram_vm", kind=int(fam), prompt=prompt, target=target, faults=[], tools=None,
        expect_text=expect_text, expect_obs=[f"={target[0]};"], expect_ram=expect_ram,
        prompt_ids=tok.encode(prompt), ids=ids, loss_mask=mask,
    )
    # Guarantee whole un-compacted trace also fits within 236 tokens so 256-ctx single block NEVER truncates
    # before the first <end> compaction (prompt + block + obs + lead).
    if len(ids) > 232:
        return make_ram_task(tok, rng, split=split, expand_fn=expand_fn, fam=fam)
    return ex
