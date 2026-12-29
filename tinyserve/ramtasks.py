"""RAM and bitwise task generator for the extended 1055-vocab VM (fine-tuning curriculum).

Designed for the 256-token context of the 1M model AND its <print><end> block prior:
  - Programs use a small number of deterministic, prompt-determined semantic stages (never cut by
    token-count thresholds): init/prep stages end with `<ref>7` on local7=0 (injects kept `=0;` and
    triggers `<end>` KV compaction without touching `out` or the stack); the final stage ends in a
    SINGLE `<print>` + `<end>` so `output == [target_scalar]` cleanly.
  - Evaluation can verify exact VM memory contents directly via `expect_ram = (start_addr, values)`.

Families (8, `kind` 0..7):
  0 ramsum      array sum from RAM
  1 ramrev      reversed copy in RAM + index-weighted checksum print
  2 ramprefix   prefix sums stored in RAM + sum print
  3 ramhist     histogram bins in RAM + base-16 packed bins print (unique encoding for counts < 16)
  4 ramsieve    prime flags in RAM across deterministic prime-multiple stages + count print
  5 ramset      bitwise union/and/xor/popcnt results in RAM + XOR-fold print
  6 ramrotate   rotated copy in RAM + index-weighted checksum print
  7 ramdot      dot product from two RAM vectors + scalar print
"""
from __future__ import annotations

import random

from .algos import _AlgoBuilder, _digits
from .isa import ALL_ACTION_ID as A

_COMPACT_TAIL = [A["<ref>"], ord("7")]  # <ref>7 on local7=0 -> kept obs =0;, no stack/out effect


def _push(v: int) -> list[int]:
    return [A["<i32.const>"]] + _digits(v)


def _st(addr: int, val: int) -> list[int]:
    return _push(addr) + _push(val) + [A["<store>"]]


def _load(addr: int) -> list[int]:
    return _push(addr) + [A["<load>"]]


def _weighted_sum_loads(base_addr: int, n: int) -> list[int]:
    """Stack-chain sum_{i=0..n-1} (i+1) * ram[base_addr + i] -> pushes one scalar on stack."""
    out = _load(base_addr) + _push(1) + [A["<i32.mul>"]]
    for i in range(1, n):
        out += _load(base_addr + i) + _push(i + 1) + [A["<i32.mul>"], A["<i32.add>"]]
    return out


class _StageProgram:
    def __init__(self, tok, prompt: str):
        self.b = _AlgoBuilder(tok)
        self.b.prompt(prompt)

    def nonfinal(self, body_ops: list[int]):
        self.b.emit([A["<exec>"]] + body_ops + _COMPACT_TAIL).obs("=0;").emit([A["<end>"]])

    def final(self, final_ops_and_print: list[int], closing_text: str):
        self.b.emit([A["<exec>"]] + final_ops_and_print + [A["<end>"]]).emit_text(closing_text)
        ids, mask = self.b.finish()
        return ids, mask


def _prompt_text(rng: random.Random, split: str, train_pair: tuple[str, str], test_str: str) -> str:
    if split == "train":
        return train_pair[0] if rng.random() < 0.5 else train_pair[1]
    return test_str


def make_ram_task(tok, rng: random.Random, split: str = "train", expand_fn=None, fam: int | None = None) -> dict:
    if fam is None:
        fam = rng.randrange(8)
    expect_ram = None

    if fam == 0:  # ramsum
        n = rng.randint(6, 18)
        vals = [rng.randint(1, 40) for _ in range(n)]
        prompt = _prompt_text(rng, split,
                              (f"ramsum: {' '.join(map(str, vals))} =>", f"sum ram {' '.join(map(str, vals))} =>"),
                              f"ram add all {' '.join(map(str, vals))} =>")
        p = _StageProgram(tok, prompt)
        body = []
        for i, v in enumerate(vals):
            body += _st(i, v)
        p.nonfinal(body)
        fops = _load(0)
        for i in range(1, n):
            fops += _load(i) + [A["<i32.add>"]]
        fops.append(A["<print>"])
        ans = sum(vals)
        ids, mask = p.final(fops, f" Sum is {ans}.")
        target = [ans]
        expect_text = f"Sum is {ans}."
        expect_ram = (0, vals)

    elif fam == 1:  # ramrev
        n = rng.randint(5, 11)
        vals = [rng.randint(1, 30) for _ in range(n)]
        rev = list(reversed(vals))
        prompt = _prompt_text(rng, split,
                              (f"ramrev: {' '.join(map(str, vals))} =>", f"reverse ram {' '.join(map(str, vals))} =>"),
                              f"ram flip order {' '.join(map(str, vals))} =>")
        p = _StageProgram(tok, prompt)
        body = []
        for i, v in enumerate(vals):
            body += _st(i, v)
        for i, v in enumerate(rev):
            body += _push(32 + i) + _load(n - 1 - i) + [A["<store>"]]
        p.nonfinal(body)
        fops = _weighted_sum_loads(32, n) + [A["<print>"]]
        ans = sum((i + 1) * v for i, v in enumerate(rev))
        ids, mask = p.final(fops, f" Checksum is {ans}.")
        target = [ans]
        expect_text = f"Checksum is {ans}."
        expect_ram = (32, rev)

    elif fam == 2:  # ramprefix
        n = rng.randint(5, 8)
        vals = [rng.randint(1, 20) for _ in range(n)]
        prompt = _prompt_text(rng, split,
                              (f"ramprefix: {' '.join(map(str, vals))} =>", f"prefix ram {' '.join(map(str, vals))} =>"),
                              f"ram running totals {' '.join(map(str, vals))} =>")
        p = _StageProgram(tok, prompt)
        body1 = []
        for i, v in enumerate(vals):
            body1 += _st(i, v)
        p.nonfinal(body1)
        body2 = _push(0) + [A["<local.set>"], ord("0")]
        for i in range(n):
            body2 += [A["<local.get>"], ord("0")] + _load(i) + [A["<i32.add>"], A["<local.set>"], ord("0")]
            body2 += _push(32 + i) + [A["<local.get>"], ord("0"), A["<store>"]]
        p.nonfinal(body2)
        fops = _load(32)
        for i in range(1, n):
            fops += _load(32 + i) + [A["<i32.add>"]]
        fops.append(A["<print>"])
        pref = []
        s = 0
        for v in vals:
            s += v
            pref.append(s)
        ans = sum(pref)
        ids, mask = p.final(fops, f" Sum is {ans}.")
        target = [ans]
        expect_text = f"Sum is {ans}."
        expect_ram = (32, pref)

    elif fam == 3:  # ramhist
        n = rng.randint(8, 11)
        vals = [rng.randint(0, 4) for _ in range(n)]
        prompt = _prompt_text(rng, split,
                              (f"ramhist: {' '.join(map(str, vals))} =>", f"histogram ram {' '.join(map(str, vals))} =>"),
                              f"ram bin tally {' '.join(map(str, vals))} =>")
        p = _StageProgram(tok, prompt)
        body = []
        for b_idx in range(5):
            body += _st(16 + b_idx, 0)
        p.nonfinal(body)
        body2 = []
        for v in vals:
            addr = 16 + v
            body2 += _push(addr) + _load(addr) + _push(1) + [A["<i32.add>"], A["<store>"]]
        p.nonfinal(body2)
        # Final: base-16 packed value of ram[16..20] -> single print
        weights = [1, 16, 256, 4096, 65536]
        fops = _load(16) + _push(1) + [A["<i32.mul>"]]
        for b_idx in range(1, 5):
            fops += _load(16 + b_idx) + _push(weights[b_idx]) + [A["<i32.mul>"], A["<i32.add>"]]
        fops.append(A["<print>"])
        counts = [vals.count(b) for b in range(5)]
        ans = sum(c * w for c, w in zip(counts, weights))
        ids, mask = p.final(fops, f" Packed is {ans}.")
        target = [ans]
        expect_text = f"Packed is {ans}."
        expect_ram = (16, counts)

    elif fam == 4:  # ramsieve (deterministic stages: init -> one stage per small prime p -> count)
        limit = rng.randint(14, 26)
        prompt = _prompt_text(rng, split,
                              (f"ramsieve: {limit} =>", f"sieve ram {limit} =>"),
                              f"ram prime count {limit} =>")
        p = _StageProgram(tok, prompt)
        init = []
        for i in range(limit):
            init += _st(i, 1 if i >= 2 else 0)
        p.nonfinal(init)
        primes_small = [q for q in (2, 3, 5) if q * q <= limit]
        for q in primes_small:
            mark = []
            for m in range(2 * q, limit, q):
                mark += _st(m, 0)
            p.nonfinal(mark)
        fops = _load(2)
        for i in range(3, limit):
            fops += _load(i) + [A["<i32.add>"]]
        fops.append(A["<print>"])
        ans = sum(1 for x in range(2, limit) if all(x % d != 0 for d in range(2, int(x**0.5) + 1)))
        ids, mask = p.final(fops, f" Primes count is {ans}.")
        target = [ans]
        expect_text = f"Primes count is {ans}."
        flags = [1 if i >= 2 and all(i % d != 0 for d in range(2, int(i**0.5) + 1)) else 0 for i in range(limit)]
        expect_ram = (0, flags)

    elif fam == 5:  # ramset
        a = rng.randint(8, 511)
        b = rng.randint(8, 511)
        prompt = _prompt_text(rng, split,
                              (f"ramset: {a} {b} =>", f"bitmasks ram {a} {b} =>"),
                              f"ram bitwise masks {a} {b} =>")
        p = _StageProgram(tok, prompt)
        body = _st(0, a) + _st(1, b)
        for dest, op in ((2, "<i32.or>"), (3, "<i32.and>"), (4, "<i32.xor>")):
            body += _push(dest) + _load(0) + _load(1) + [A[op], A["<store>"]]
        body += _push(5) + _load(2) + [A["<i32.popcnt>"], A["<store>"]]
        p.nonfinal(body)
        fops = _load(2)
        for addr in (3, 4, 5):
            fops += _load(addr) + [A["<i32.xor>"]]
        fops.append(A["<print>"])
        uni, inter, xr = a | b, a & b, a ^ b
        pc = bin(uni).count("1")
        ans = uni ^ inter ^ xr ^ pc
        ids, mask = p.final(fops, f" Fold is {ans}.")
        target = [ans]
        expect_text = f"Fold is {ans}."
        expect_ram = (2, [uni, inter, xr, pc])

    elif fam == 6:  # ramrotate
        n = rng.randint(5, 11)
        k = rng.randint(1, n - 1)
        vals = [rng.randint(1, 30) for _ in range(n)]
        rot = vals[k:] + vals[:k]
        prompt = _prompt_text(rng, split,
                              (f"ramrotate {k}: {' '.join(map(str, vals))} =>", f"rotate ram {k} {' '.join(map(str, vals))} =>"),
                              f"ram left shift {k} {' '.join(map(str, vals))} =>")
        p = _StageProgram(tok, prompt)
        body = []
        for i, v in enumerate(vals):
            body += _st(i, v)
        for i, v in enumerate(rot):
            body += _push(32 + i) + _load((i + k) % n) + [A["<store>"]]
        p.nonfinal(body)
        fops = _weighted_sum_loads(32, n) + [A["<print>"]]
        ans = sum((i + 1) * v for i, v in enumerate(rot))
        ids, mask = p.final(fops, f" Checksum is {ans}.")
        target = [ans]
        expect_text = f"Checksum is {ans}."
        expect_ram = (32, rot)

    else:  # fam == 7: ramdot
        n = rng.randint(5, 10)
        va = [rng.randint(1, 9) for _ in range(n)]
        vb = [rng.randint(1, 9) for _ in range(n)]
        prompt = _prompt_text(rng, split,
                              (f"ramdot: {' '.join(map(str, va))} | {' '.join(map(str, vb))} =>",
                               f"dot ram {' '.join(map(str, va))} ; {' '.join(map(str, vb))} =>"),
                              f"ram product sum {' '.join(map(str, va))} / {' '.join(map(str, vb))} =>")
        p = _StageProgram(tok, prompt)
        body = []
        for i, v in enumerate(va):
            body += _st(i, v)
        for i, v in enumerate(vb):
            body += _st(16 + i, v)
        p.nonfinal(body)
        fops = _load(0) + _load(16) + [A["<i32.mul>"]]
        for i in range(1, n):
            fops += _load(i) + _load(16 + i) + [A["<i32.mul>"], A["<i32.add>"]]
        fops.append(A["<print>"])
        ans = sum(x * y for x, y in zip(va, vb))
        ids, mask = p.final(fops, f" Dot is {ans}.")
        target = [ans]
        expect_text = f"Dot is {ans}."
        expect_ram = None  # scalar dot is already fully verified by target

    ex = dict(
        fam="ram_vm", kind=int(fam), prompt=prompt, target=target, faults=[], tools=None,
        expect_text=expect_text, expect_obs=None, expect_ram=expect_ram,
        prompt_ids=tok.encode(prompt), ids=ids, loss_mask=mask,
    )
    if expand_fn is not None:
        segs = expand_fn([ex])
        if not segs or max(len(s["ids"]) for s in segs) > 240:
            return make_ram_task(tok, rng, split=split, expand_fn=expand_fn, fam=fam)
    return ex
