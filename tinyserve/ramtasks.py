"""RAM and bitwise task generator for the extended 1055-vocab VM (fine-tuning curriculum).

Designed for the 256-token context of the 1M model (`max_seq_len = 256`):
  - Programs are split into short `<exec>` stages so <end> compaction reclaims transient bytecode
    while VM RAM (256 persistent i32 words) and locals persist across stages.
  - Non-final stages end with `<ref>7` (local 7 is kept at 0 and never used for data) followed by
    injected observation `=0;` and `<end>`. `<ref>` has keep=True and adds NOTHING to user `out`
    and touches no stack items, yet it triggers `<end>` compaction cleanly (model-visible tokens:
    just `<ref>7`, i.e. 2 tokens, plus 3 injected `=0;` tokens). Final stages use `<print>` normally
    so `output` contains only the requested answers (`output == target`).
  - Every generated example is gated by `expand_fn` (expand_compacted_examples) so EVERY post-compaction
    training segment fits within <= 242 tokens (< 256 context) and has supervised loss tokens.

Families (8): ramsum, ramrev, ramprefix, ramhist, ramsieve, ramset, ramrotate, ramdot.
`split="test"` uses a held-out prompt phrasing variant never emitted during `split="train"`.
"""
from __future__ import annotations

import random

from .algos import _AlgoBuilder, _digits
from .isa import ALL_ACTION_ID as A

MARKER = [A["<ref>"], ord("7")]  # <ref>7 on local7=0 -> kept obs =0;, no stack or out effect


def _push(v: int) -> list[int]:
    return [A["<i32.const>"]] + _digits(v)


def _st(addr: int, val: int) -> list[int]:
    return _push(addr) + _push(val) + [A["<store>"]]


def _load(addr: int) -> list[int]:
    return _push(addr) + [A["<load>"]]


class _StageProgram:
    """Accumulates <exec> stages; intermediate stages close with <ref>7 (=0;) + <end> to compact."""

    def __init__(self, tok, prompt: str):
        self.tok = tok
        self.b = _AlgoBuilder(tok)
        self.b.prompt(prompt)
        self.ids = []
        self.mask = []
        self.pending_body: list[int] = []
        self.pending_len = 0
        self.stage_no = 0

    def add_ops(self, ops: list[int], approx_tokens: int, force_close: bool = False):
        if self.pending_body and self.pending_len + approx_tokens > 105 and force_close:
            self._close_nonfinal()
        self.pending_body.extend(ops)
        self.pending_len += approx_tokens
        if self.pending_len >= 105:
            self._close_nonfinal()

    def _close_nonfinal(self):
        if not self.pending_body:
            return
        self.stage_no += 1
        self.b.emit([A["<exec>"]] + self.pending_body + MARKER).obs("=0;").emit([A["<end>"]])
        self.pending_body = []
        self.pending_len = 0

    def finish(self, final_ops: list[int], closing_text: str):
        self._close_nonfinal()
        # Final stage prints all target answers then closes with <end>
        self.b.emit([A["<exec>"]] + final_ops + [A["<end>"]]).emit_text(closing_text)
        ids, mask = self.b.finish()
        return ids, mask


def _fit_check(ex, expand_fn=None) -> bool:
    if expand_fn is not None:
        segs = expand_fn([ex])
        return len(segs) > 0 and max(len(s["ids"]) for s in segs) <= 242
    # Fallback strict token-budget simulation without expander: unexpanded length bounded
    return len(ex["ids"]) <= 600 and sum(ex["loss_mask"]) > 0


def make_ram_task(tok, rng: random.Random, split: str = "train", expand_fn=None, fam: int | None = None) -> dict:
    if fam is None:
        fam = rng.randrange(8)
    ps = _prompt_style(rng, split)
    target = None

    if fam == 0:  # ramsum: sum values stored in RAM
        n = rng.randint(6, 20)
        vals = [rng.randint(1, 40) for _ in range(n)]
        prompt = _prompt_for(ps, [
            f"ramsum: {' '.join(map(str, vals))} =>",
            f"sum ram {' '.join(map(str, vals))} =>",
        ], [
            f"ram sum values {' '.join(map(str, vals))} =>",
        ])
        prog = _StageProgram(tok, prompt)
        for i, v in enumerate(vals):
            prog.add_ops(_st(i, v), 6)
        # Final sum on stack from RAM loads (stack stays depth 1)
        fops = _load(0)
        for i in range(1, n):
            fops += _load(i) + [A["<i32.add>"]]
        fops.append(A["<print>"])
        ans = sum(vals)
        ids, mask = prog.finish(fops, f" Sum is {ans}.")
        target = [ans]
        expect_text = f"Sum is {ans}."

    elif fam == 1:  # ramrev: store array in RAM, copy reversed to ram[32..], print reversed items
        n = rng.randint(6, 14)
        vals = [rng.randint(1, 60) for _ in range(n)]
        prompt = _prompt_for(ps, [
            f"ramrev: {' '.join(map(str, vals))} =>",
            f"reverse in ram {' '.join(map(str, vals))} =>",
        ], [
            f"ram reverse values {' '.join(map(str, vals))} =>",
        ])
        prog = _StageProgram(tok, prompt)
        for i, v in enumerate(vals):
            prog.add_ops(_st(i, v), 6)
        # Copy reversed into ram[32..] then print from ram[32..]
        for i in range(n):
            prog.add_ops(_push(32 + i) + _load(n - 1 - i) + [A["<store>"]], 7)
        fops = []
        for i in range(n):
            fops += _load(32 + i) + [A["<print>"]]
        ans_list = list(reversed(vals))
        ids, mask = prog.finish(fops, " Reversed.")
        target = ans_list
        expect_text = "Reversed."

    elif fam == 2:  # ramprefix: prefix sums stored in RAM, printed from RAM
        n = rng.randint(6, 14)
        vals = [rng.randint(1, 20) for _ in range(n)]
        prompt = _prompt_for(ps, [
            f"ramprefix: {' '.join(map(str, vals))} =>",
            f"prefix ram {' '.join(map(str, vals))} =>",
        ], [
            f"ram running sums {' '.join(map(str, vals))} =>",
        ])
        prog = _StageProgram(tok, prompt)
        for i, v in enumerate(vals):
            prog.add_ops(_st(i, v), 6)
        # local0 accumulator -> ram[32+i] via store
        prog.add_ops(_push(0) + [A["<local.set>"], ord("0")], 4)
        acc = 0
        for i, v in enumerate(vals):
            acc += v
            # Update local0 accumulator first, then push dest and local.get0 and <store>
            ops = [A["<local.get>"], ord("0")] + _load(i) + [A["<i32.add>"], A["<local.set>"], ord("0")]
            ops += _push(32 + i) + [A["<local.get>"], ord("0"), A["<store>"]]
            prog.add_ops(ops, 11)
        fops = []
        for i in range(n):
            fops += _load(32 + i) + [A["<print>"]]
        ids, mask = prog.finish(fops, " Prefix sums done.")
        target = []
        s = 0
        for v in vals:
            s += v
            target.append(s)
        expect_text = "Prefix sums done."

    elif fam == 3:  # ramhist: histogram of values in 0..4 into RAM bins ram[16..20]
        n = rng.randint(10, 18)
        vals = [rng.randint(0, 4) for _ in range(n)]
        prompt = _prompt_for(ps, [
            f"ramhist: {' '.join(map(str, vals))} =>",
            f"histogram ram {' '.join(map(str, vals))} =>",
        ], [
            f"ram count bins {' '.join(map(str, vals))} =>",
        ])
        prog = _StageProgram(tok, prompt)
        init = []
        for b_idx in range(5):
            init += _st(16 + b_idx, 0)
        prog.add_ops(init, 30)
        for i, v in enumerate(vals):
            # bin address = 16 + v; increment bin in RAM: push bin, push bin, load, 1, add, <store>
            bin_addr = 16 + v
            ops = _push(bin_addr) + _load(bin_addr) + _push(1) + [A["<i32.add>"], A["<store>"]]
            prog.add_ops(ops, 10)
        fops = []
        for b_idx in range(5):
            fops += _load(16 + b_idx) + [A["<print>"]]
        target = [vals.count(b_idx) for b_idx in range(5)]
        ids, mask = prog.finish(fops, " Histogram done.")
        expect_text = "Histogram done."

    elif fam == 4:  # ramsieve: prime flags in RAM via <store>, count primes via <load> sums
        limit = rng.randint(20, 34)
        prompt = _prompt_for(ps, [
            f"ramsieve: {limit} =>",
            f"sieve ram {limit} =>",
        ], [
            f"count primes in ram to {limit} =>",
        ])
        prog = _StageProgram(tok, prompt)
        for i in range(limit):
            prog.add_ops(_st(i, 1 if i >= 2 else 0), 5)
        for p in range(2, int(limit ** 0.5) + 1):
            for m in range(2 * p, limit, p):
                prog.add_ops(_st(m, 0), 5)
        fops = _load(2)
        for i in range(3, limit):
            fops += _load(i) + [A["<i32.add>"]]
        fops.append(A["<print>"])
        ans = sum(1 for x in range(2, limit) if all(x % d != 0 for d in range(2, int(x**0.5) + 1)))
        ids, mask = prog.finish(fops, f" Primes count is {ans}.")
        target = [ans]
        expect_text = f"Primes count is {ans}."

    elif fam == 5:  # ramset: bitwise union / intersection / xor + popcnt in RAM
        a = rng.randint(8, 511)
        b = rng.randint(8, 511)
        prompt = _prompt_for(ps, [
            f"ramset: {a} {b} =>",
            f"bitmasks in ram {a} {b} =>",
        ], [
            f"ram bitwise ops {a} {b} =>",
        ])
        prog = _StageProgram(tok, prompt)
        prog.add_ops(_st(0, a) + _st(1, b), 14)
        # ram[2] = a|b, ram[3] = a&b, ram[4] = a^b, ram[5] = popcnt(ram[2])
        for dest, op in ((2, "<i32.or>"), (3, "<i32.and>"), (4, "<i32.xor>")):
            ops = _push(dest) + _load(0) + _load(1) + [A[op], A["<store>"]]
            prog.add_ops(ops, 11)
        prog.add_ops(_push(5) + _load(2) + [A["<i32.popcnt>"], A["<store>"]], 8)
        fops = _load(2) + [A["<print>"]] + _load(3) + [A["<print>"]] + _load(4) + [A["<print>"]] + _load(5) + [A["<print>"]]
        uni, inter, xr = a | b, a & b, a ^ b
        target = [uni, inter, xr, bin(uni).count("1")]
        ids, mask = prog.finish(fops, " Set ops done.")
        expect_text = "Set ops done."

    elif fam == 6:  # ramrotate: rotate array left by k via RAM -> print rotated items
        n = rng.randint(6, 12)
        k = rng.randint(1, n - 1)
        vals = [rng.randint(1, 50) for _ in range(n)]
        prompt = _prompt_for(ps, [
            f"ramrotate {k}: {' '.join(map(str, vals))} =>",
            f"rotate ram {k} {' '.join(map(str, vals))} =>",
        ], [
            f"ram shift left {k} {' '.join(map(str, vals))} =>",
        ])
        prog = _StageProgram(tok, prompt)
        for i, v in enumerate(vals):
            prog.add_ops(_st(i, v), 6)
        for i in range(n):
            prog.add_ops(_push(32 + i) + _load((i + k) % n) + [A["<store>"]], 8)
        fops = []
        for i in range(n):
            fops += _load(32 + i) + [A["<print>"]]
        target = vals[k:] + vals[:k]
        ids, mask = prog.finish(fops, " Rotated.")
        expect_text = "Rotated."

    else:  # fam == 7: ramdot — dot product of two vectors stored in RAM
        n = rng.randint(5, 10)
        va = [rng.randint(1, 9) for _ in range(n)]
        vb = [rng.randint(1, 9) for _ in range(n)]
        prompt = _prompt_for(ps, [
            f"ramdot: {' '.join(map(str, va))} | {' '.join(map(str, vb))} =>",
            f"dot in ram {' '.join(map(str, va))} ; {' '.join(map(str, vb))} =>",
        ], [
            f"ram vector dot {' '.join(map(str, va))} / {' '.join(map(str, vb))} =>",
        ])
        prog = _StageProgram(tok, prompt)
        for i, v in enumerate(va):
            prog.add_ops(_st(i, v), 6)
        for i, v in enumerate(vb):
            prog.add_ops(_st(16 + i, v), 6)
        # Accumulate dot product in local 0 across stages (non-final stages close via <ref>7!)
        prog.add_ops(_push(0) + [A["<local.set>"], ord("0")], 4)
        for i in range(n):
            ops = [A["<local.get>"], ord("0")] + _load(i) + _load(16 + i) + [A["<i32.mul>"], A["<i32.add>"], A["<local.set>"], ord("0")]
            prog.add_ops(ops, 11)
        fops = [A["<local.get>"], ord("0"), A["<print>"]]
        ids, mask = prog.finish(fops, f" Dot is {sum(x*y for x, y in zip(va, vb))}.")
        target = [sum(x * y for x, y in zip(va, vb))]
        expect_text = f"Dot is {target[0]}."

    prompt_ids = tok.encode(prompt)
    b_ids = ids
    ex = dict(
        fam="ram_vm", prompt=prompt, target=target, faults=[], tools=None,
        expect_text=expect_text, expect_obs=None,
        prompt_ids=prompt_ids, ids=b_ids, loss_mask=mask,
    )
    # Retry with different random seed if segments exceed budget on 256-ctx (rare)
    if not _fit_check(ex, expand_fn):
        return make_ram_task(tok, rng, split=split, expand_fn=expand_fn, fam=fam)
    return ex


def _prompt_style(rng: random.Random, split: str) -> str:
    # 'a'/'b' trained styles (plus subvariants via index), 'c' held-out style for split='test'
    if split == "train":
        return rng.choice(["a", "b"])
    return "c"


def _prompt_for(ps: str, train_pair: list[str], test_list: list[str]) -> str:
    if ps == "a":
        return train_pair[0]
    if ps == "b":
        return train_pair[1]
    return test_list[0]
