"""Single-block RAM and bitwise task generator for the 1055-vocab VM (v4 curriculum).

Design informed by v1–v3 measurements on the 1M model:
  - ONE <exec> block per program ending in ONE <print><end> (matches core <print><end> prior and
    avoids extra-block drift after mid-program compaction).
  - Uniform per-item local-accumulator / RAM <store> patterns (no long serial <load>*w checksum chains).
  - Final <print> is simple (loads one result cell); FULL memory correctness is verified at evaluation
    via `expect_ram = (addr, expected_values)` checked against `eng.interp.ram`.
  - Rich phrasing banks (16 phrasings per family; 2/3 used in `split="train"`, last 1/3 held out
    exclusively for `split="test"`) so prompt-format generalization can be measured honestly.

Families (kind 0..7): ramsum, ramrev, ramprefix, ramhist, ramsieve, ramset, ramrotate, ramdot.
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


def _templates_for(fam: int, data_str: str, extra: str = "") -> tuple[list[str], list[str]]:
    banks = [
        # 0 ramsum
        [f"ramsum: {data_str} =>", f"sum ram {data_str} =>", f"ram sum: {data_str} =>",
         f"sum in ram: {data_str} =>", f"add ram cells {data_str} =>", f"ram add: {data_str} =>",
         f"ram total: {data_str} =>", f"store and sum ram {data_str} =>", f"ram sum values {data_str} =>",
         f"sum of ram list {data_str} =>", f"ram addition: {data_str} =>",
         # held out (last 5)
         f"ram fold sum {data_str} =>", f"compute ram sum {data_str} =>", f"RAM sum list: {data_str} =>",
         f"add all in ram {data_str} =>", f"ram: sum {data_str} =>"],
        # 1 ramrev
        [f"ramrev: {data_str} =>", f"reverse ram {data_str} =>", f"ram reverse: {data_str} =>",
         f"flip ram {data_str} =>", f"ram flip: {data_str} =>", f"reverse in ram: {data_str} =>",
         f"ram back-to-front {data_str} =>", f"ram inverted {data_str} =>", f"flip ram order {data_str} =>",
         f"ram backward: {data_str} =>", f"ram store reversed {data_str} =>",
         f"ram mirror list {data_str} =>", f"invert ram array {data_str} =>", f"RAM reverse: {data_str} =>",
         f"reverse stored ram {data_str} =>"],
        # 2 ramprefix
        [f"ramprefix: {data_str} =>", f"prefix ram {data_str} =>", f"ram prefix: {data_str} =>",
         f"running sums ram {data_str} =>", f"ram running totals {data_str} =>", f"ram cumulative sum {data_str} =>",
         f"prefix sums ram: {data_str} =>", f"ram partial sums {data_str} =>", f"cumulative ram {data_str} =>",
         f"ram scan sum: {data_str} =>", f"running sum in ram {data_str} =>",
         f"ram cumulative totals {data_str} =>", f"ram step sums {data_str} =>", f"RAM prefix: {data_str} =>",
         f"ram acc sums {data_str} =>"],
        # 3 ramhist
        [f"ramhist: {data_str} =>", f"histogram ram {data_str} =>", f"ram hist: {data_str} =>",
         f"bin counts ram {data_str} =>", f"ram tally {data_str} =>", f"count bins ram {data_str} =>",
         f"ram frequency {data_str} =>", f"ram bin counts: {data_str} =>", f"tally ram values {data_str} =>",
         f"histogram in ram: {data_str} =>", f"ram bucket count {data_str} =>",
         f"ram bin histogram {data_str} =>", f"count into ram bins {data_str} =>", f"RAM histogram: {data_str} =>",
         f"ram freq bins {data_str} =>"],
        # 4 ramsieve
        [f"ramsieve: {data_str} =>", f"sieve ram {data_str} =>", f"ram sieve: {data_str} =>",
         f"primes in ram up to {data_str} =>", f"ram prime flags {data_str} =>", f"sieve limit ram {data_str} =>",
         f"ram eratosthenes {data_str} =>", f"prime flags ram: {data_str} =>", f"ram sieve to {data_str} =>",
         f"mark primes ram {data_str} =>", f"ram sieve flags {data_str} =>",
         f"sieve in ram limit {data_str} =>", f"ram primality table {data_str} =>", f"RAM sieve: {data_str} =>",
         f"ram sieve n={data_str} =>"],
        # 5 ramset
        [f"ramset: {data_str} =>", f"bitmasks ram {data_str} =>", f"ram bitwise: {data_str} =>",
         f"ram masks {data_str} =>", f"bitmask ops ram {data_str} =>", f"ram bit ops: {data_str} =>",
         f"set masks ram {data_str} =>", f"ram bit masks: {data_str} =>", f"ram union mask {data_str} =>",
         f"ram bitwise pair {data_str} =>", f"mask pair ram {data_str} =>",
         f"ram logic masks {data_str} =>", f"compute ram masks {data_str} =>", f"RAM bitwise: {data_str} =>",
         f"ram mask pair: {data_str} =>"],
        # 6 ramrotate
        [f"ramrotate {extra}: {data_str} =>", f"rotate ram {extra} {data_str} =>",
         f"ram rotate {extra}: {data_str} =>", f"ram shift {extra} {data_str} =>",
         f"rotate in ram by {extra}: {data_str} =>", f"ram rot {extra}: {data_str} =>",
         f"turn ram {extra} {data_str} =>", f"ram left rot {extra} {data_str} =>",
         f"cyclic ram {extra} {data_str} =>", f"ram cycle {extra}: {data_str} =>",
         f"rotate stored ram {extra} {data_str} =>",
         f"ram circular shift {extra} {data_str} =>", f"shift ram left {extra}: {data_str} =>",
         f"RAM rotate {extra}: {data_str} =>", f"ram wheel {extra} {data_str} =>"],
        # 7 ramdot
        [f"ramdot: {data_str} =>", f"dot ram {data_str} =>", f"ram dot: {data_str} =>",
         f"ram dot product {data_str} =>", f"dot product ram: {data_str} =>", f"ram inner product {data_str} =>",
         f"inner ram vectors {data_str} =>", f"ram vectors dot {data_str} =>", f"vector dot ram: {data_str} =>",
         f"dot in ram: {data_str} =>", f"ram multiply sum vectors {data_str} =>",
         f"ram pair dot {data_str} =>", f"dot product in ram {data_str} =>", f"RAM dot: {data_str} =>",
         f"ram vector product sum {data_str} =>"],
    ]
    b = banks[fam]
    n_tr = (len(b) * 2) // 3
    return b[:n_tr], b[n_tr:]


def make_ram_task(tok, rng: random.Random, split: str = "train", expand_fn=None, fam: int | None = None) -> dict:
    if fam is None:
        fam = rng.randrange(8)
    lead = rng.choice([" ", " Compute "])
    expect_ram = None

    if fam == 0:  # ramsum -> accumulate sum in local0 per item, store into ram[64], print ram[64]
        n = rng.randint(6, 14)
        vals = [rng.randint(1, 30) for _ in range(n)]
        tr, te = _templates_for(fam, " ".join(map(str, vals)))
        pool = tr if split == "train" else te
        prompt = rng.choice(pool)
        ops = []
        for i, v in enumerate(vals):
            ops += _st(i, v)
        ops += _push(0) + [A["<local.set>"], ord("0")]
        for i in range(n):
            ops += [A["<local.get>"], ord("0")] + _load(i) + [A["<i32.add>"], A["<local.set>"], ord("0")]
        ops += _push(64) + [A["<local.get>"], ord("0"), A["<store>"]] + _load(64) + [A["<print>"]]
        ans = sum(vals)
        target = [ans]; expect_text = None; expect_ram = (64, [ans])

    elif fam == 1:  # ramrev -> reversed copy in RAM ram[32..]; print first item of reversed copy; expect_ram checks all
        n = rng.randint(6, 12)
        vals = [rng.randint(1, 30) for _ in range(n)]
        rev = list(reversed(vals))
        tr, te = _templates_for(fam, " ".join(map(str, vals)))
        pool = tr if split == "train" else te
        prompt = rng.choice(pool)
        ops = []
        for i, v in enumerate(vals):
            ops += _st(i, v)
        for i in range(n):
            ops += _push(32 + i) + _load(n - 1 - i) + [A["<store>"]]
        ops += _load(32) + [A["<print>"]]
        target = [rev[0]]; expect_text = None; expect_ram = (32, rev)

    elif fam == 2:  # ramprefix -> prefix sums into ram[32..] using local0 acc; print ram[32]; expect_ram checks all
        n = rng.randint(5, 9)
        vals = [rng.randint(1, 20) for _ in range(n)]
        tr, te = _templates_for(fam, " ".join(map(str, vals)))
        pool = tr if split == "train" else te
        prompt = rng.choice(pool)
        ops = []
        for i, v in enumerate(vals):
            ops += _st(i, v)
        ops += _push(0) + [A["<local.set>"], ord("0")]
        for i in range(n):
            ops += [A["<local.get>"], ord("0")] + _load(i) + [A["<i32.add>"], A["<local.set>"], ord("0")]
            ops += _push(32 + i) + [A["<local.get>"], ord("0"), A["<store>"]]
        ops += _load(32) + [A["<print>"]]
        pref = []
        s = 0
        for v in vals:
            s += v
            pref.append(s)
        target = [pref[0]]; expect_text = None; expect_ram = (32, pref)

    elif fam == 3:  # ramhist -> bins directly at ram[value] (ram[0..4]) so model never computes 16+v mentally;
                    # inputs stored separately at ram[64..]; print bin 0 (ram[0]); expect_ram checks all 5 bins
        n = rng.randint(8, 12)
        vals = [rng.randint(0, 4) for _ in range(n)]
        tr, te = _templates_for(fam, " ".join(map(str, vals)))
        pool = tr if split == "train" else te
        prompt = rng.choice(pool)
        ops = []
        for b in range(5):
            ops += _st(b, 0)
        for i, v in enumerate(vals):
            ops += _st(64 + i, v)  # store raw item at ram[64+i] (sequential addresses easy)
        for v in vals:
            addr = v
            ops += _push(addr) + _load(addr) + _push(1) + [A["<i32.add>"], A["<store>"]]
        ops += _load(0) + [A["<print>"]]
        counts = [vals.count(b) for b in range(5)]
        target = [counts[0]]; expect_text = None; expect_ram = (0, counts)

    elif fam == 4:  # ramsieve -> prime flags in ram[0..limit-1]; print prime count in ram[64]; expect_ram checks flags
        limit = rng.randint(10, 16)
        tr, te = _templates_for(fam, str(limit))
        pool = tr if split == "train" else te
        prompt = rng.choice(pool)
        ops = []
        for i in range(limit):
            ops += _st(i, 1 if i >= 2 else 0)
        for q in (2, 3):
            for m in range(2 * q, limit, q):
                ops += _st(m, 0)
        # count into local0 per flag -> ram[64]
        ops += _push(0) + [A["<local.set>"], ord("0")]
        for i in range(2, limit):
            ops += [A["<local.get>"], ord("0")] + _load(i) + [A["<i32.add>"], A["<local.set>"], ord("0")]
        ops += _push(64) + [A["<local.get>"], ord("0"), A["<store>"]] + _load(64) + [A["<print>"]]
        flags = [1 if i >= 2 and all(i % d != 0 for d in range(2, int(i**0.5) + 1)) else 0 for i in range(limit)]
        ans = sum(flags)
        target = [ans]; expect_text = None; expect_ram = (0, flags)

    elif fam == 5:  # ramset -> or/and/xor/popcnt results in ram[2..5]; print union ram[2]; expect_ram checks all 4
        a = rng.randint(8, 255); b = rng.randint(8, 255)
        tr, te = _templates_for(fam, f"{a} {b}")
        pool = tr if split == "train" else te
        prompt = rng.choice(pool)
        ops = _st(0, a) + _st(1, b)
        for dest, op in ((2, "<i32.or>"), (3, "<i32.and>"), (4, "<i32.xor>")):
            ops += _push(dest) + _load(0) + _load(1) + [A[op], A["<store>"]]
        ops += _push(5) + _load(2) + [A["<i32.popcnt>"], A["<store>"]]
        ops += _load(2) + [A["<print>"]]
        uni, inter, xr = a | b, a & b, a ^ b
        target = [uni]; expect_text = None; expect_ram = (2, [uni, inter, xr, bin(uni).count("1")])

    elif fam == 6:  # ramrotate -> rotated copy into ram[32..]; print ram[32]; expect_ram checks rotated array
        n = rng.randint(6, 10)
        k = rng.randint(1, n - 1)
        vals = [rng.randint(1, 30) for _ in range(n)]
        rot = vals[k:] + vals[:k]
        tr, te = _templates_for(fam, " ".join(map(str, vals)), extra=str(k))
        pool = tr if split == "train" else te
        prompt = rng.choice(pool)
        ops = []
        for i, v in enumerate(vals):
            ops += _st(i, v)
        for i in range(n):
            ops += _push(32 + i) + _load((i + k) % n) + [A["<store>"]]
        ops += _load(32) + [A["<print>"]]
        target = [rot[0]]; expect_text = None; expect_ram = (32, rot)

    else:  # fam == 7: ramdot -> accumulate dot in local0 per term (uniform local acc); store into ram[64]; print ram[64]
        n = rng.randint(5, 9)
        va = [rng.randint(1, 9) for _ in range(n)]
        vb = [rng.randint(1, 9) for _ in range(n)]
        ds = " ".join(map(str, va)) + " | " + " ".join(map(str, vb))
        tr, te = _templates_for(fam, ds)
        pool = tr if split == "train" else te
        prompt = rng.choice(pool)
        ops = []
        for i, v in enumerate(va):
            ops += _st(i, v)
        for i, v in enumerate(vb):
            ops += _st(16 + i, v)
        ops += _push(0) + [A["<local.set>"], ord("0")]
        for i in range(n):
            ops += [A["<local.get>"], ord("0")] + _load(i) + _load(16 + i) + [A["<i32.mul>"], A["<i32.add>"], A["<local.set>"], ord("0")]
        ops += _push(64) + [A["<local.get>"], ord("0"), A["<store>"]] + _load(64) + [A["<print>"]]
        ans = sum(x * y for x, y in zip(va, vb))
        target = [ans]; expect_text = None; expect_ram = (64, [ans])

    b = _AlgoBuilder(tok)
    assert ops[-1] == A["<print>"]
    b.prompt(prompt).emit_text(lead).emit([A["<exec>"]] + ops[:-1]).emit([A["<print>"]]).obs(f"={target[0]};").emit([A["<end>"]]).emit_text(" Done.")
    ids, mask = b.finish()
    ex = dict(
        fam="ram_vm", kind=int(fam), prompt=prompt, target=target, faults=[], tools=None,
        expect_text="Done.", expect_obs=[f"={target[0]};"], expect_ram=expect_ram,
        prompt_ids=tok.encode(prompt), ids=ids, loss_mask=mask,
    )
    if len(ids) > 234:
        return make_ram_task(tok, rng, split=split, expand_fn=expand_fn, fam=fam)
    return ex
